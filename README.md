# TABDIFF
Reimplementation of TABDIFF

## Running on Kaggle (Step-by-Step)

Follow these steps to run the **tabdiff_continuous** continuous-diffusion pipeline on Kaggle:

### 1. Create and Configure a Kaggle Notebook
* **Start a New Notebook:** Log in to Kaggle, navigate to the "Code" section, and click on "New Notebook".
* **Enable Internet Access:** In the notebook settings panel on the right, toggle the "Internet on" switch to the active position. This is required to download package dependencies and clone repositories.
* **Select an Accelerator:** In the same settings panel, set the Accelerator to "GPU T4 x2" or "GPU P100". Training neural networks for tabular diffusion is significantly faster with GPU acceleration.

### 2. Import the Repository and Notebook
You can load the code into your Kaggle session using one of two methods:
* **Method A (Direct Notebook Upload):**
  1. Download the `TabDiff_Continuous.ipynb` file from this repository to your local machine.
  2. In Kaggle, select "File" -> "Upload notebook" and select the downloaded file. This loads the entire single-notebook pipeline into your editor.
* **Method B (Git Cloning inside Kaggle):**
  1. Create a blank Kaggle notebook.
  2. In the first code cell, execute a standard Git command to clone the `snankithub/TABDIFF` repository into the Kaggle workspace:
     ```python
     !git clone https://github.com/snankithub/TABDIFF.git
     ```

### 3. Install Dependencies and Configure Python Import Paths
* **Install Python Packages:** Check and install the required library dependencies, including PyTorch, NumPy, Pandas, Scikit-Learn, SciPy, PyYAML, PyTest, and Nbformat, using the package manager within your notebook environment. In a code cell, run:
  ```python
  import subprocess, sys
  subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch", "numpy", "pandas", "scikit-learn", "scipy", "pyyaml", "pytest", "nbformat"])
  ```
* **Register the Module Path:** If you used the Git cloning method, add the root directory of the cloned repository to Python's system path list (`sys.path`) at the beginning of your session. This ensures that the notebook can locate and import the `tabdiff_continuous` custom module and its subpackages:
  ```python
  import sys
  import os
  sys.path.append(os.path.abspath("TABDIFF"))
  ```

### 4. Run Verification Tests
* **Execute PyTest:** Run the unit test suite located in the `tabdiff_continuous/tests` folder. This confirms that all of the diffusion kernels, custom losses, schedulers, and embedding tables are fully functional within the Kaggle container environment before you start training:
  ```python
  !python -m pytest TABDIFF/tabdiff_continuous/tests -v
  ```

### 5. Run the Pipeline and Save Outputs
* **Configure Training Settings:** Review the hyperparameter configurations in the notebook. If you are using a GPU accelerator, you can optionally scale up training steps and batch sizes to improve the synthetic data quality.
* **Execute cells sequentially:** Run the cells to synthesize the analog datasets, perform embedding warm-start (Phase 0), and complete joint training (Phase 1).
* **Sample and Export Synthetic Data:** Run the sampling functions to generate synthetic tabular data. The outputs and summaries will automatically write to Kaggle's writable output directory (`/kaggle/working`), from which you can download the generated CSV files directly.
