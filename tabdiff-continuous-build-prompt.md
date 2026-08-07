# Build prompt: TabDiff-Continuous, full end-to-end implementation

Implement a redesigned variant of TabDiff, a diffusion model for mixed-type tabular
data generation. This document is self-contained — everything you need is below.
Follow the build order in Section 4 exactly; later modules depend on earlier ones'
interfaces being fixed first.

---

## 1. What you are building, and why it differs from vanilla TabDiff

Original TabDiff diffuses numerical columns with Gaussian noise and categorical
columns with an absorbing-mask (discrete-token) process. This redesign makes three
changes that, combined, collapse that two-family hybrid into a **single continuous
diffusion framework**:

1. Ordinal categorical columns are re-encoded as a single continuous scalar via a
   cumulative-probit link (an underlying continuous latent, discretized into ordered
   categories by learned cut-points) instead of one-hot vectors — this makes them
   diffuse like numerical columns and gives the model a real notion of category
   *distance* (mild is closer to moderate than to severe), which one-hot cannot
   express.
2. Nominal (unordered) categorical columns are re-encoded as learned dense embeddings
   (FT-Transformer-style) instead of one-hot vectors — this diffuses them continuously
   too, and scales to high-cardinality columns without a one-hot blowup.
3. Numerical columns keep their existing quantile-transform preprocessing, but the
   forward noise kernel becomes a per-column choice between plain Gaussian and a
   Gaussian/Student-t mixture, so heavy-tailed columns (skewed counts, monetary
   values) get a noise process that actually matches their shape instead of forcing
   a Gaussian fit onto a heavy-tailed marginal.

The consequence: **no column in this design ever needs the absorbing-mask kernel**,
because every column type now has a continuous representation before diffusion ever
touches it. Do not implement the absorbing-mask forward/reverse kernel. If a future
requirement reintroduces a genuinely-unordered high-cardinality path that must stay
token-discrete, that is an explicit scope change, not a variant of anything below.

Using learned, jointly-trained embeddings for nominal columns introduces two risks
that this spec resolves architecturally, not as an afterthought — implement both
resolutions as first-class parts of the relevant modules, not optional extras:

- **Risk A — moving target.** The embedding table defines what "clean data" means for
  diffusion, but it's also being trained by the same process. If the forward process
  and the loss both read the live, shifting table, the model is chasing a target that
  moves as fast as it does. Resolved via an EMA-smoothed copy of the table (`E_target`)
  that everything outside the network reads, while only the network's own training
  step writes to and reads from the live table (`E_live`).
- **Risk B — codeword collapse.** Nothing in a plain regression loss stops two
  different categories' embeddings from drifting close together, which makes
  nearest-codeword decoding ambiguous. Resolved via a deterministic well-separated
  initialization plus a repulsion loss term that keeps codewords margin-separated
  throughout training, not just at initialization.

Both resolutions are specified precisely in Sections 6 and 7 below. Do not defer them
to "later tuning" — an implementation without them is expected to fail in exactly the
way described, not just underperform.

---

## 2. Environment

```
python >= 3.10
torch >= 2.1
scikit-learn        # QuantileTransformer
scipy                # scipy.stats.norm for the probit link
numpy, pandas
pyyaml                # config files
wandb or mlflow        # per-column loss curves are required, not optional — see Section 8
pytest                  # Section 9
```

No VAE, latent-compression, or generative-adversarial library is needed anywhere in
this system — do not add one. There is no discrete-token embedding library needed
either (no VQ-VAE codebook library) — the nominal embedding table here is a plain
`nn.Embedding`-style parameter, not a vector-quantized codebook; do not conflate the
two.

---

## 3. Repository structure

Create exactly this structure. Do not flatten it — the module boundaries below are
load-bearing for the build order in Section 4 and the invariants in Section 7.

```
tabdiff_continuous/
├── data/
│   ├── registry.py
│   ├── missingness.py
│   └── encoders/
│       ├── numerical.py
│       ├── ordinal.py
│       └── nominal.py
├── diffusion/
│   ├── kernels.py
│   └── schedules.py
├── model/
│   ├── denoiser.py
│   └── embedding_table.py
├── losses.py
├── sampler.py
├── guidance/
│   ├── harpoon.py
│   ├── anchoring.py
│   └── cfg.py
├── train.py
├── sample.py
├── config.yaml
└── tests/
    ├── test_registry.py
    ├── test_kernels.py
    ├── test_schedules.py
    ├── test_embedding_table.py
    ├── test_losses.py
    ├── test_sampler.py
    └── test_end_to_end.py
```

---

## 4. Build order

Build strictly in this order. Each stage's tests (Section 9) must pass before moving
to the next — later modules assume earlier interfaces are stable and correct, and
debugging a downstream failure caused by an unvalidated upstream module wastes far
more time than the ordering discipline costs.

1. `data/registry.py`, `data/missingness.py` — no dependencies, pure data logic.
2. `data/encoders/{numerical,ordinal,nominal}.py` — depends on (1).
3. `diffusion/schedules.py` — depends on (1) for the heavy-tailed flag.
4. `diffusion/kernels.py` — depends on (3).
5. `model/embedding_table.py` — no dependency on the above except conceptually; can be
   built in parallel with (3)/(4) if useful, but must be finished before (6).
6. `model/denoiser.py` — depends on (1), (5).
7. `losses.py` — depends on (5), (6).
8. `train.py` Phase 0 (embedding warm-start) — depends on (5).
9. `train.py` Phase 1 (joint diffusion training) — depends on (2), (4), (6), (7), (8).
10. `sampler.py` — depends on (4), (6).
11. `guidance/{anchoring,harpoon,cfg}.py` — depends on (6), (10).
12. `sample.py` — depends on (2), (10), (11).
13. `tests/test_end_to_end.py` — depends on everything; write last, run first when
    validating any future change to this codebase.

---

## 5. Global data contracts

Establish these exactly as specified before writing any stage-specific logic — every
module below assumes these shapes and this dispatch pattern without re-deriving them.

```python
# data/registry.py
from enum import Enum
from dataclasses import dataclass

class ColumnType(Enum):
    NUMERICAL = "numerical"
    ORDINAL = "ordinal"
    NOMINAL = "nominal"

@dataclass
class ColumnSpec:
    name: str
    type: ColumnType
    cardinality: int | None = None       # required for ORDINAL, NOMINAL
    heavy_tailed: bool = False           # only meaningful for NUMERICAL
    embedding_dim: int | None = None     # required for NOMINAL

ColumnRegistry = dict[str, ColumnSpec]
```

A batch is a **dict of tensors keyed by column name**, not a single dense tensor —
this is required, not a style choice, because numerical/ordinal columns are scalar
per cell and nominal columns are `embedding_dim`-vector per cell, and every stage's
type dispatch depends on being able to look up `registry[col].type` per key.

```python
Batch = dict[str, torch.Tensor]   # x[col]: shape (B,) for NUMERICAL/ORDINAL, (B, E) for NOMINAL
Mask = dict[str, torch.Tensor]    # mask[col]: shape (B,) bool, True = structurally missing
```

**Missingness is two-state, not three.** Only `observed` and `structurally_missing`
are persisted (as `Mask` above). The third conceptual state — "diffusion-corrupted" —
is never stored; it is assigned at runtime, per training/sampling step, to whichever
*observed* cells the forward process happens to noise that step. Do not add a third
enum value to any persisted mask; if you find yourself wanting one, you are solving
the wrong layer of the problem — the corruption state belongs inside
`diffusion/kernels.py`, not in the dataset.

---

## 6. Module-by-module specification

### 6.1 `data/registry.py`

```python
def classify_columns(df: pd.DataFrame, ordinal_columns: set[str],
                      tail_threshold: float) -> ColumnRegistry:
    """
    For every column in df:
    - numeric dtype AND not in ordinal_columns -> NUMERICAL.
      Set heavy_tailed = (excess kurtosis of the non-null values > tail_threshold).
    - in ordinal_columns -> ORDINAL. Set cardinality = number of unique non-null values.
    - everything else -> NOMINAL. Set cardinality = number of unique non-null values,
      embedding_dim = a reasonable default as a function of cardinality
      (e.g. min(50, round(cardinality ** 0.25 * 8)) — expose the exact formula as a
      config-overridable function, not a hardcoded constant, since it is a genuine
      per-dataset tuning knob).
    Persist the resulting registry as part of the model checkpoint — every later
    stage (kernel choice, network head choice, loss form, decode) deserializes and
    reads this same object. Do not recompute column typing anywhere else.
    """
```

### 6.2 `data/missingness.py`

```python
def extract_missingness(df: pd.DataFrame) -> Mask:
    """
    Run before any encoder or imputation touches the data. Returns one boolean
    tensor per column, True where the raw cell is null. This must run on raw data —
    if you run it after any fit/transform step, the value that was there before
    imputation is already lost and you cannot recover which cells were structurally
    missing versus genuinely equal to whatever placeholder was used.
    """
```

### 6.3 `data/encoders/numerical.py`

Wrap `sklearn.preprocessing.QuantileTransformer`, one instance per NUMERICAL column,
fit once on the non-null values, with `.transform` / `.inverse_transform` methods.
Unchanged in spirit from standard TabDiff preprocessing — no novel logic here.

### 6.4 `data/encoders/ordinal.py`

```python
def fit_ordinal_cutpoints(col: pd.Series) -> torch.Tensor:
    """
    1. Get the sorted unique categories, respecting their declared order (this must
       come from the caller — a plain pandas dtype does not carry ordinal order
       information unless you use pd.Categorical with ordered=True; require that
       upstream, do not infer order from value_counts or alphabetical sort).
    2. Compute cumulative empirical frequency per category: cum_freq[c] = P(category <= c).
    3. theta[c] = scipy.stats.norm.ppf(cum_freq[c]) for c in categories[:-1]
       (C categories produce C-1 thresholds).
    Return theta as a persisted tensor per ordinal column, fit once before training.
    """

def encode_ordinal(col: pd.Series, theta: torch.Tensor) -> torch.Tensor:
    """
    Map each observed category to a continuous scalar latent z such that the
    ordering of z matches category order and the within-bin placement is a proper
    injective mapping (place each cell at a quantile-consistent position within its
    (theta[c-1], theta[c]) interval, e.g. via a within-category rank transform pushed
    through the same inverse-normal-CDF construction as the thresholds themselves —
    do not just emit the bin midpoint for every cell in that bin, or every cell of
    the same category becomes numerically identical and the diffusion model has
    nothing to denoise within that category).
    """
```

### 6.5 `data/encoders/nominal.py`

```python
def build_index(col: pd.Series) -> dict[str, int]:
    """
    A plain category -> integer index mapping. This is all preprocessing does for
    nominal columns — the actual embedding table is a trained model parameter, built
    in model/embedding_table.py, not here. Do not fit anything embedding-related in
    this file.
    """
```

### 6.6 `diffusion/schedules.py`

```python
class ColumnSchedule(nn.Module):
    """
    One instance per column, registered as a submodule of the top-level model so its
    parameters appear in the optimizer's parameter list automatically.

    Always present:
      self.rho: nn.Parameter, power-mean exponent, init 7.0.
      sigma(t) = (a + t*(b-a)) ** rho, where a = sigma_min**(1/rho), b = sigma_max**(1/rho).

    Present only if the column is NUMERICAL and registry[col].heavy_tailed is True:
      self.pi_logit: nn.Parameter, init 2.0 (sigmoid(2.0) ~= 0.88, so training starts
        close to pure Gaussian and the mixture weight has to earn its way toward
        Student-t rather than starting there).
      self.nu: either nn.Parameter (init 5.0) if learning it directly, or a fixed
        value chosen from a small grid {3, 5, 10} — implement both as a config
        switch, default to the fixed-grid version, since gradient-learning nu is the
        noisier of the two options (see Section 8's config table).
      property pi = sigmoid(self.pi_logit).

    Do not implement any masking-probability / log-linear schedule variant anywhere
    in this file. No column type in this design consumes one.
    """
```

### 6.7 `diffusion/kernels.py`

```python
def forward_kernel(x0: torch.Tensor, sigma_t: torch.Tensor,
                    pi: float, nu: float | None) -> torch.Tensor:
    """
    z = randn_like(x0)
    if nu is None (i.e. this column is not heavy-tailed): return x0 + sigma_t * z   # pure Gaussian
    else:
      gaussian_branch = (rand_like(x0[..., :1]) < pi)   # Bernoulli(pi), broadcasts over feature dim
      w = Chi2(nu).sample(x0.shape)
      s = where(gaussian_branch, ones_like(w), sqrt(nu / w))   # Gaussian scale-mixture representation of Student-t
      return x0 + sigma_t * s * z
    """

def forward_process(batch: Batch, mask: Mask, t: torch.Tensor,
                     registry: ColumnRegistry, schedules: dict[str, ColumnSchedule]) -> Batch:
    """
    For each column: look up its schedule, call forward_kernel with pi/nu from the
    schedule if heavy_tailed else pi=1.0/nu=None, then overwrite any cell where
    mask[col] is True with a fixed placeholder value (do not corrupt structurally
    missing cells — they should never receive a diffusion-noised value, since there
    is no real x0 to noise).

    CRITICAL INVARIANT: this exact function must be the one called from both
    train.py's training loop and sampler.py's churn step. Do not write a second,
    "equivalent" implementation in sampler.py — import and call this one directly.
    A kernel mismatch between training and sampling breaks the diffusion model's
    correctness, not just its sample quality, and it is silent — nothing will error,
    it will just produce systematically wrong samples for every heavy-tailed column.
    Add the assertion described in Section 9.6 to make this impossible to violate
    by accident in a future refactor.
    """
```

### 6.8 `model/embedding_table.py`

```python
class NominalEmbedding(nn.Module):
    def __init__(self, cardinality: int, dim: int, ema_decay: float = 0.999):
        """
        self.E_live: nn.Parameter, initialized via a deterministic well-separated
          scheme — orthogonal initialization if dim >= cardinality, otherwise a
          simplex-ETF-style construction. Do not initialize from a plain
          N(0, I) draw; an unstructured random init starts the repulsion loss
          (Section 6.10) fighting from a worse position than necessary.
        self.E_target: registered via register_buffer, NOT nn.Parameter — it must
          never receive a gradient and must never appear in the optimizer's
          parameter list. Initialize as a clone of E_live.
        self.ema_decay: stored, exposed via config (Section 8).
        """

    @torch.no_grad()
    def update_target(self):
        """
        E_target = ema_decay * E_target + (1 - ema_decay) * E_live.
        Call this exactly once per optimizer step, after optimizer.step(), for every
        NominalEmbedding instance in the model. Missing this call for even one
        column silently reintroduces Risk A for that column only — write the test in
        Section 9.4 specifically to catch a column being skipped, not just a global
        "does update_target exist" check.
        """
```

### 6.9 `model/denoiser.py`

```python
class Denoiser(nn.Module):
    def __init__(self, registry: ColumnRegistry, embed_dim: int, hidden_dim: int, ...):
        """
        For every column in registry:
          if type in {NUMERICAL, ORDINAL}:
            in_proj[col]  = nn.Linear(1, embed_dim)
            out_head[col] = nn.Linear(hidden_dim, 1)          # scalar regression head
          if type == NOMINAL:
            nominal_tables[col] = NominalEmbedding(spec.cardinality, spec.embedding_dim)
            in_proj[col]  = nn.Linear(spec.embedding_dim, embed_dim)
            out_head[col] = nn.Linear(hidden_dim, spec.embedding_dim)   # embedding-dim regression head

        self.transformer = <the existing TabDiff transformer body: per-column
          embedding, positional encoding, any-to-any attention across columns,
          time-conditioned MLP, unchanged in architecture from standard TabDiff>.

        No column, under any registry configuration, should end up with a
        softmax-over-categories output head anywhere in this network. If your
        implementation has one, a column is still being treated as discrete
        somewhere upstream — trace it back to Section 6.1's classification.
        """

    def forward(self, xt: Batch, t: torch.Tensor) -> Batch:
        """
        Project each column through in_proj (unsqueezing scalar columns to (B, 1)
        first), run the shared transformer body conditioned on t, then project each
        column's output through its own out_head. Returns x0_hat, one entry per
        input column, same shape as that column's xt entry.
        """
```

### 6.10 `losses.py`

```python
def masked_l2(x0_hat, x0, mask) -> torch.Tensor:
    """Standard EDM L2, but averaged only over ~mask (excludes structurally-missing cells)."""

def mixture_nll(x0_hat, x0, mask, schedule) -> torch.Tensor:
    """
    Closed-form NLL of the two-component Gaussian/Student-t mixture defined by
    schedule.pi, schedule.nu, at the current sigma(t). Do NOT use plain L2 for any
    column with heavy_tailed=True — L2 is the wrong training target for a mixture
    forward kernel; it is only correct for a single Gaussian kernel.
    log_p = logsumexp([
        Normal(x0_hat, sigma_t).log_prob(x0) + log(pi),
        StudentT(nu, x0_hat, sigma_t).log_prob(x0) + log(1 - pi),
    ])
    Return -log_p, masked and averaged as in masked_l2.
    """

def rounding_loss(x0_hat, true_category_idx, E_target) -> torch.Tensor:
    """
    Resolves Risk A at the loss level. dist = cdist(x0_hat, E_target); return
    cross_entropy(-dist, true_category_idx). MUST be evaluated against E_target, not
    E_live — evaluating against E_live lets the table chase the denoiser's current
    errors instead of giving it a stable thing to aim at, which reintroduces exactly
    the non-stationarity problem E_target exists to prevent. Get this backwards and
    the mechanism silently stops doing anything.
    """

def repulsion_loss(E_live, margin: float) -> torch.Tensor:
    """
    Resolves Risk B. pairwise = cdist(E_live, E_live) with the diagonal excluded
    (add a large constant to it before the clamp, or mask it out). Return
    mean(clamp(margin - pairwise, min=0) ** 2). MUST be evaluated against E_live, not
    E_target — it has to act on the table that is actually receiving gradients, or it
    cannot prevent live collapse; a repulsion term on a frozen EMA buffer does nothing.
    """

def total_loss(x0_hat, x0, mask, true_category_idx, registry, schedules, model, lambda_repel, margin) -> torch.Tensor:
    """
    Sum across all columns:
      NOMINAL:                rounding_loss(...) + lambda_repel * repulsion_loss(model.nominal_tables[col].E_live, margin)
      NUMERICAL, heavy_tailed: mixture_nll(...)
      everything else:         masked_l2(...)
    """
```

### 6.11 `train.py`

Implement exactly two phases, in this order, not interleaved:

**Phase 0 — embedding warm-start** (nominal columns only, runs once before Phase 1
starts):
```
for each NOMINAL column:
  attach a small throwaway linear classifier head on top of E_live
  for WARM_START_STEPS steps:
    sample a batch of true category indices from the training data
    embed = E_live[indices]; logits = classifier_head(embed)
    loss = cross_entropy(logits, indices); backprop; step; zero_grad
  assert min_pairwise_distance(E_live) > MIN_SEPARATION   # hard gate, not a warning
  E_target.copy_(E_live)
  discard the throwaway classifier head — it is not part of the shipped model
```
Do not skip the assertion. If it fails, increase `WARM_START_STEPS` or adjust the
initialization in 6.8 before proceeding — do not proceed to Phase 1 with a table that
failed this check.

**Phase 1 — joint diffusion training:**
```
for each training step:
  sample x0 (a batch), mask (missingness for that batch)
  sample t ~ Uniform(0, 1) per example
  xt = forward_process(x0, mask, t, registry, schedules)      # 6.7
  x0_hat = model(xt, t)                                        # 6.9
  loss = total_loss(x0_hat, x0, mask, true_category_idx, registry, schedules, model, ...)  # 6.10
  loss.backward(); optimizer.step(); optimizer.zero_grad()
  for each NOMINAL column: model.nominal_tables[col].update_target()   # every step, no exceptions
  every VAL_INTERVAL steps:
    compute Shape and Trend fidelity metrics on a held-out split
    save the checkpoint only if it improves on the best-so-far validation metric —
    NEVER select a checkpoint by training loss. This must be enforced in code (the
    checkpoint manager should not even have a training-loss-based code path), not
    left as a convention someone might forget.
```

The optimizer's parameter list must include the transformer body, all `in_proj`/
`out_head` modules, all `ColumnSchedule` parameters (`rho`, and `pi_logit`/`nu` where
present), and every `NominalEmbedding.E_live` — and must explicitly exclude every
`E_target` buffer (this should be automatic if you used `register_buffer` correctly
in 6.8; verify it with the test in 9.4 rather than assuming).

### 6.12 `sampler.py`

```python
def sample_step(xt: Batch, t, t_next, model, registry, schedules,
                 observed: Batch, observed_mask: Mask,
                 constraint_fns: list[Callable], guidance_scale_fn: Callable) -> Batch:
    """
    Execute in exactly this order — do not reorder without rerunning the ablation
    described in Section 9.7, since reordering changes the sampler's behavior, not
    just its implementation:

    1. Anchor observed cells (DiffPuter-style). For every column, compute what that
       column's observed value would look like noised to the current t (via the same
       forward_kernel from 6.7), and overwrite xt[col] with that anchored value
       wherever observed_mask[col] is True. This is now the same mechanism for every
       column type, since nothing is discrete/masked anymore — do not special-case
       nominal columns here.

    2. HARPOON tangential-gradient correction. Run the model to get x0_hat. For each
       active constraint function, compute its scalar loss on x0_hat, backprop to get
       gradients with respect to xt, and subtract guidance_scale_fn(t) times that
       gradient from xt — but only at cells where observed_mask is False. Never let a
       constraint gradient override an anchored cell; zero out the correction there.

    3. Denoise. For each column, apply a churn/renoise step using the SAME
       forward_kernel as training (heavy-tailed columns get the mixture kernel, not
       plain Gaussian renoising — this is not optional, see 6.7's invariant), then
       re-run the model on the churned xt to get a fresh x0_hat, then apply the
       existing Heun/EDM second-order integrator step to advance from t to t_next.

    Return the updated xt.
    """
```

### 6.13 `guidance/anchoring.py`, `guidance/harpoon.py`, `guidance/cfg.py`

- `anchoring.py`: the anchor-value computation used in `sample_step` step 1. Owns
  imputation. Nothing else in the codebase should implement imputation logic.
- `harpoon.py`: constraint-loss functions, each taking `x0_hat: Batch` and returning
  a scalar. Implement at minimum:
  - `range_constraint(x0_hat, col, lower, upper)`: smooth hinge penalty for a bound.
  - `conjunctive_constraint(x0_hat, nominal_col, target_category_embedding, numeric_col, threshold)`:
    weight a numeric hinge penalty by the soft categorical probability (from
    embedding distance, via softmax over `-cdist(x0_hat[nominal_col], all_category_embeddings)`)
    that the categorical condition holds. This is how a mixed-type constraint (e.g.
    "if status = retired then age >= 60") gets a single differentiable scalar loss
    spanning both a categorical and a numerical column.
- `cfg.py`: standard classifier-free guidance (`uncond + w * (cond - uncond)`), called
  **only** from `sample.py`, and only for conditional-generation requests that have no
  per-cell observed value to anchor to. It must never be called from inside
  `sampler.py` — if you find yourself calling it there, imputation and
  general-conditional-generation are being conflated; separate them.

### 6.14 `sample.py`

```
load model, registry, schedules, checkpoint (the validation-selected one)
initialize xt as pure noise per column (correct shape per type)
loop over the noise schedule, calling sample_step each iteration (6.12)
decode:
  NUMERICAL: numerical_encoder.inverse_transform(xt[col])
  ORDINAL:   decode via theta — searchsorted(theta, xt[col]) for the MAP category
  NOMINAL:   nearest-codeword lookup against E_target (not E_live) —
             dist = cdist(x0_hat[col], E_target); category = dist.argmin(-1);
             also return confidence = (second-nearest dist - nearest dist) per
             cell, and log/store it — this is a genuinely useful free diagnostic
             from the repulsion-loss design, not optional bookkeeping.
```

---

## 7. Cross-cutting invariants — verify all five before considering this complete

1. `diffusion/kernels.py::forward_process` is called from exactly one place in
   `train.py` and one place in `sampler.py`, and both call sites import the same
   function — no column-noising logic is duplicated anywhere else.
2. Every read of a nominal embedding table from *outside* `model/denoiser.py`'s
   forward pass (i.e. from `forward_process`, from `sample_step`'s anchoring step,
   from `sample.py`'s decode step) reads `E_target`. Every write happens only via
   ordinary backprop into `E_live` plus the explicit `update_target()` EMA step —
   nothing else writes to `E_target` directly.
3. No `ColumnType` other than `NUMERICAL`, `ORDINAL`, `NOMINAL` exists anywhere in the
   codebase, and no output head in `model/denoiser.py` is a softmax-over-categories.
4. Checkpoint selection code has no path that reads training loss as its selection
   criterion — only the held-out Shape/Trend validation metric.
5. `sample_step`'s three sub-steps run in the fixed order: anchor, then guide, then
   denoise. This should be enforced by the function's literal control flow, not by a
   comment saying not to reorder it.

---

## 8. Config — every value below must be exposed in `config.yaml`, not hardcoded

| Key | Default | Set in / consumed by |
|---|---|---|
| `tail_threshold` | dataset-dependent, start at 3.0 (excess kurtosis) | `data/registry.py` |
| `sigma_min`, `sigma_max` | dataset-dependent, same as standard TabDiff | `diffusion/schedules.py` |
| `pi_logit_init` | 2.0 | `diffusion/schedules.py` |
| `nu_mode` | `"fixed_grid"` (alternative: `"learned"`) | `diffusion/schedules.py` |
| `nu_grid` | `[3, 5, 10]` | `diffusion/schedules.py`, used only if `nu_mode="fixed_grid"` |
| `ema_decay` | 0.999 | `model/embedding_table.py` — needs a sweep, see Section 9.4 |
| `margin` | dataset/embedding-dim dependent, start at `0.5 * sqrt(embedding_dim)` | `losses.py::repulsion_loss` — needs a sweep |
| `lambda_repel` | 0.05 | `losses.py::total_loss` |
| `warm_start_steps` | 2000 | `train.py` Phase 0 |
| `min_separation` | same scale as `margin` | `train.py` Phase 0 gate |
| `guidance_scale_max` | dataset-dependent | `sample.py`, fed into `guidance_scale_fn(t) = guidance_scale_max * (1 - t)` |
| `val_interval` | 500 steps | `train.py` Phase 1 |
| `embedding_dim_fn` | `min(50, round(cardinality**0.25 * 8))` | `data/registry.py`, override per-dataset if needed |

---

## 9. Required tests

Write these as real, runnable `pytest` tests, not manual checks — they are the
executable version of the invariants and risk mitigations above, and should run in
CI on every change to this codebase.

**9.1 `test_registry.py`** — a synthetic DataFrame with one clearly-heavy-tailed
numerical column, one ordinal column with declared order, one nominal column;
assert `classify_columns` assigns the correct `ColumnType` and correct
`heavy_tailed`/`cardinality` values for each.

**9.2 `test_kernels.py`** — assert `forward_kernel` with `nu=None` reduces exactly to
`x0 + sigma_t * randn`; assert the mixture variant, sampled many times, has empirical
kurtosis significantly higher than the pure-Gaussian variant at matched `sigma_t`;
assert `forward_process` never modifies a cell flagged `True` in `mask` into anything
other than the placeholder value.

**9.3 `test_schedules.py`** — assert `sigma(t)` is monotonically increasing in `t` for
a range of `rho` values; assert `pi` stays in `(0, 1)` under gradient updates (i.e.
the sigmoid parameterization is actually being used, not a raw unconstrained weight).

**9.4 `test_embedding_table.py`** — the most important test file in this suite:
- After `Phase 0`, assert `min_pairwise_distance(E_live) > MIN_SEPARATION` (confirm
  the gate in 6.11 actually fires on a deliberately-undertrained warm-start, i.e. run
  it once with `warm_start_steps=0` and assert the gate *fails*, before trusting that
  it passes on a real run).
- Run several `update_target()` calls after perturbing `E_live`; assert `E_target`
  moves toward `E_live` at a rate consistent with `ema_decay`, and assert `E_target`
  never appears in `list(model.parameters())`.
- Explicitly construct a scenario where one column's `update_target()` is skipped for
  several steps while others are called; assert the skipped column's `E_target`/`E_live`
  gap grows relative to the others — this is the test that catches the "missed one
  column" failure mode called out in 6.8, which a global "does the method exist" test
  would not catch.

**9.5 `test_losses.py`** — assert `rounding_loss` gradients flow into `x0_hat` but not
into `E_target` (it's a buffer, this should be automatic — test it anyway); assert
`repulsion_loss` gradients flow into `E_live` and decrease pairwise distance
violations over a few optimizer steps on a deliberately-collapsed synthetic table.

**9.6 `test_sampler.py`** — the kernel-consistency assertion described in Section 6.7:
assert that `sampler.py`'s churn call and `train.py`'s forward-process call resolve
to the identical function object (e.g. `assert train_module.forward_process is
sampler_module.forward_process` after import, or equivalent for however you've
structured the import) — this should fail loudly if a future refactor duplicates the
logic instead of importing it.

**9.7 `test_sampler.py` (ordering ablation)** — run `sample_step` on a small toy
setup once with the documented order (anchor → guide → denoise) and once with steps 1
and 2 swapped; assert the documented order produces lower constraint-violation and
lower anchor-mismatch on the resulting samples. This turns the sequencing decision
from asserted-but-untested into an actual verified property of the implementation.

**9.8 `test_end_to_end.py`** — construct a small synthetic tabular dataset (a few
thousand rows) with genuine, known ground-truth structure rather than an
oversimplified toy: draw the heavy-tailed numerical column from an explicit Gaussian
mixture with a known number of well-separated modes (e.g. K=3), draw the nominal
column (cardinality > 20) with a known multi-cluster category-cooccurrence structure
tied to those same numerical modes (so the *joint* distribution has real structure to
preserve, not just each marginal), and draw the ordinal column from a known ordered
category-frequency distribution. Inject missingness on top of this (both MCAR and a
structured pattern). Using a known generating distribution rather than a real dataset
here is deliberate — it's what makes "exactly like a real dataset" checkable: you can
compare generated output directly against the true modes instead of against an
unknown reference.

Run Phase 0, then Phase 1 for a small number of steps, then run `sample.py` end to
end. Assert:
- training loss decreases; no NaNs anywhere in `x0_hat` at any step;
- the final generated table's columns round-trip through decode into valid values
  (ordinal categories within the declared category set, nominal categories within the
  known category set, numerical values in a plausible range relative to the training
  data);
- **no mode collapse**: fit a K-component Gaussian mixture (or k-means) to the
  known-mode numerical column on the generated samples, and confirm every one of the
  real generating distribution's K modes has at least one generated cluster near it
  within a set tolerance — a mode with no nearby generated cluster means the model is
  reproducing only part of the true distribution, not the whole thing;
- **no mode invention**: fit a density estimate (KDE or the same GMM) to the *real*
  training data, score the generated samples under it, and compare that score
  distribution against the score distribution of a held-out set of real samples under
  the same density estimate (e.g. via a KS test) — a generated set scoring
  systematically lower/heavier-tailed than the real held-out set indicates the model
  is placing probability mass in regions the true distribution doesn't support,
  rather than interpolating within it.

This is the smoke test that should catch any interface mismatch between modules
before you run a real dataset through the full pipeline — the mode-collapse and
mode-invention checks specifically are what catch a model that trains without error
but has quietly collapsed onto part of the true distribution or drifted outside it, a
failure "no NaNs" and "valid decoded values" alone would not surface.

---

## 10. Definition of done

- [ ] All modules in Section 3 implemented per Section 6's specifications.
- [ ] All five invariants in Section 7 hold, verified by the tests in Section 9, not
      just by inspection.
- [ ] All config values in Section 8 are read from `config.yaml`, none hardcoded.
- [ ] All tests in Section 9 pass, including 9.4, 9.6, and 9.7 specifically — these
      three are the ones that actually exercise the risk mitigations and the
      structural guarantees this design depends on, not just basic functionality.
- [ ] `test_end_to_end.py` completes a full train-then-sample cycle on the synthetic
      dataset with no NaNs and valid decoded output.
- [ ] No `ColumnType.ABSORBING_MASK` (or equivalent) exists anywhere in the codebase.
- [ ] No softmax-over-categories output head exists anywhere in `model/denoiser.py`.

Once this checklist is complete, the implementation is ready to be run against a real
dataset and compared to a standard-TabDiff baseline on Shape/Trend fidelity metrics —
that comparison is the next milestone, not part of this build task.
