# tabdiff_continuous

Continuous-diffusion redesign of TabDiff for mixed-type tabular data.

## Running tests

From this directory:

```bash
python -m pytest tabdiff_continuous/tests -v
```

## Training

Load config, prepare encoders and tensors, then call:

```python
from tabdiff_continuous.train import phase_0_embedding_warm_start, phase_1_joint_training
phase_0_embedding_warm_start(model, registry, category_indices, ...)
phase_1_joint_training(model, schedules, registry, dataset, category_indices, masks, config)
```

## Sampling

```python
from tabdiff_continuous.sample import sample_table
synthetic, diagnostics = sample_table(
    model, registry, schedules, n=1000, num_steps=50,
    numerical_encoders=num_encoders,
    ordinal_cutpoints=ord_thetas,
    nominal_index_maps=index_maps,
)
```

No `wandb` is used; metrics are printed and checkpoints are saved to `config["training"]["checkpoint_dir"]`.
