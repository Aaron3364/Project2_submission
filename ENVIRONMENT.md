# Environment Setup

This project was last verified with:

- Python 3.10.20
- PyTorch 2.5.1 + CUDA 12.1
- NumPy 2.2.6
- pandas 2.3.3
- scikit-learn 1.7.2
- SciPy 1.15.3
- matplotlib 3.10.8

## Option 1: pip

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` uses the PyTorch CUDA 12.1 wheel index. If the machine does
not have a compatible NVIDIA CUDA setup, install the CPU build instead:

```powershell
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn scipy matplotlib PyYAML tensorboard Pillow tqdm
```

## Option 2: conda

```powershell
conda env create -f environment.yml
conda activate imu-gait-reconstruction
```

## Verify Installation

```powershell
python - <<'PY'
import torch
import numpy
import pandas
import sklearn
import matplotlib

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
print("numpy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("sklearn:", sklearn.__version__)
print("matplotlib:", matplotlib.__version__)
PY
```

PowerShell does not support Bash-style heredocs on all systems. If the command
above fails, use:

```powershell
python -c "import torch, numpy, pandas, sklearn, matplotlib; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(numpy.__version__); print(pandas.__version__); print(sklearn.__version__); print(matplotlib.__version__)"
```

## Run Project2 Submission Scripts

From the project root:

```powershell
python Project2_Submission/scripts/train_mixed.py --dry_run
python Project2_Submission/scripts/train_real_only.py --dry_run
python Project2_Submission/scripts/evaluate_stage1234.py --help
python Project2_Submission/scripts/plot_joint_angle_curves.py --help
```

From `Project2_Submission/`:

```powershell
python scripts/train_mixed.py --dry_run
python scripts/train_real_only.py --dry_run
python scripts/evaluate_stage1234.py --help
python scripts/plot_joint_angle_curves.py --help
```

The packaged `data/` directory contains the compact processed IMU data and
labels required for the reproduced training pipelines. Raw upstream IMU/Mocap
files are not needed for the included Stage 1--4 training runs.

## Notebook Reproduction and Smoke Test

Install JupyterLab through `requirements.txt` or `environment.yml`, then run
the notebook suite from `Project2_Submission/reproduction/`. Start with
`00_pretrain_patient_holdout/pretrain_patient_holdout.ipynb`: it regenerates
mixed, real-only, or direct IMU-to-Rot6D subject-holdout checkpoints from the
packaged data. Downstream A/B/C notebooks load those local checkpoints.

For a short end-to-end check without Jupyter:

```powershell
python reproduction/smoke_test.py
```

The smoke test uses one epoch per stage and writes disposable artifacts below
`outputs/smoke_test/`; that directory is ignored by Git.

## Verified CUDA Environment

The following Python interpreter was verified for CUDA training on this machine:

```powershell
E:\MyProjects\IMU_Gait_Model\env\python.exe
```

Detected configuration:

```text
torch 2.5.1+cu121
torch.version.cuda 12.1
cuda_available True
GPU NVIDIA GeForce RTX 4060 Laptop GPU
```

Full trial-level mixed training command:

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\MyProjects\IMU_Gait_Model\env\python.exe" Project2_Submission\scripts\train_mixed.py --run_training --real_split_unit trial --output_dir training_outputs\mixed_trialsplit_cuda_lr3e4_ep240
```
