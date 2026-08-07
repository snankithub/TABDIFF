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

## Running on Kaggle (Step-by-Step)

Follow these steps to run the pipeline on Kaggle:

### 1. Create and Configure a Kaggle Notebook
* **Start a New Notebook:** Log in to Kaggle, navigate to the "Code" section, and click on "New Notebook".
* **Enable Internet Access:** In the notebook settings panel on the right, toggle the "Internet on" switch to the active position.
* **Select an Accelerator:** In the same settings panel, set the Accelerator to "GPU T4 x2" or "GPU P100".

### 2. Import the Repository and Notebook
You can load the code into your Kaggle session using one of two methods:
* **Method A (Direct Notebook Upload):**
  1. Download the `TabDiff_Continuous.ipynb` file from this repository to your local machine.
  2. In Kaggle, select "File" -> "Upload notebook" and select the downloaded file.
* **Method B (Git Cloning inside Kaggle):**
  1. Create a blank Kaggle notebook.
  2. In the first code cell, execute:
     ```python
     !git clone https://github.com/snankithub/TABDIFF.git
     ```

### 3. Install Dependencies and Configure Python Import Paths
* **Install Python Packages:** In a code cell, run:
  ```python
  import subprocess, sys
  subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch", "numpy", "pandas", "scikit-learn", "scipy", "pyyaml", "pytest", "nbformat"])
  ```
* **Register the Module Path:** If you cloned the repository:
  ```python
  import sys
  import os
  sys.path.append(os.path.abspath("TABDIFF"))
  ```

### 4. Run Verification Tests
* **Execute PyTest:** Confirm everything works in the Kaggle container by running:
  ```python
  !python -m pytest TABDIFF/tabdiff_continuous/tests -v
  ```

### 5. Run the Pipeline and Save Outputs
* **Execute cells sequentially:** Run the notebook cells to generate synthetic analog datasets, run the embedding warm-start (Phase 0), and perform joint training (Phase 1).
* **Sample and Export:** Run the sampling cells to produce synthetic tabular data. The output CSV files are written to Kaggle's writable output directory (`/kaggle/working`), where they can be downloaded directly.
