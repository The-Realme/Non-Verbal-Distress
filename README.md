# Non-Verbal-Distress-Predictor — audio classifier scaffold

Educational, isolated audio-model branch for classifying VIVAE vocalisation categories: `achievement`, `anger`, `fear`, `pain`, `pleasure`, and `surprise`. This is not a medical diagnostic system or a reliable detector of clinical state.

## Data

Use only `data/raw/VIVAE/VIVAE-1/VIVAE/full_set` (1,085 WAVs). The 480 recordings in `core_set` duplicate recordings in `full_set`; never combine them. The supplied ZIP is copied to `data/raw/VIVAE/VIVAE-1.zip`; source archive and WAVs are unmodified. The audit discovers the sole `full_set` below the configured raw folder and refuses ambiguous matches.

## Windows setup (PowerShell)

From `silentcare-ai`:

```powershell
py -0p
py --version
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scaffold machine provides Python 3.13.7 as `python`; `py -0p` reports no registered interpreters. `.venv` was created from this interpreter. Use the full path to another suitable Python executable if your machine lists one.

Install PyTorch separately. For a CPU-first setup when GPU support is unknown, run:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU, inspect the device/driver and use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose the matching Windows/Pip/CUDA command; do not guess a CUDA build. This project does not need torchvision or torchaudio.

Register the notebook kernel:

```powershell
python -m ipykernel install --user --name silentcare-ai --display-name "Python (SilentCare AI)"
```

The standard registration command above installs a user-level kernel. If Windows policy prevents writing to the user Jupyter directory, register it inside the project instead with `python -m ipykernel install --prefix .venv --name silentcare-ai --display-name "Python (SilentCare AI)"`.

Install the Microsoft **Python** and **Jupyter** VS Code extensions (Pylance optional but recommended), open the project with `code .`, then use the notebook kernel picker at the top right to select **Python (SilentCare AI)**. Run notebooks in order: 01 audit, 02 preprocessing, 03 CNN training, 04 evaluation.

## Pipeline

- Mono audio resampled to 16 kHz; zero-pad to 2 seconds or deterministically centre-crop longer clips with a warning.
- 64 Mel bins, `n_fft=1024`, `hop_length=256`, `fmin=50`, `fmax=8000`; fixed shape `[1, 64, 126]`.
- Convert power to dB with fixed reference 1.0, never per-recording peak normalization. No augmentation in the baseline.
- `.npy` cache includes a JSON settings manifest. Normalisation is fitted only on training speakers.
- Compact 1→32→64→128 CNN returns logits; softmax is used only for inference/reporting.
- Stratified grouped folds keep speakers disjoint. With only 11 speakers, class coverage and generalisation estimates can be limited; splits report speakers and class counts.

## Audit and checks

```powershell
$env:PYTHONPATH = "src"
python -m silentcare_audio.metadata
pytest
```

Audit writes `data/processed/metadata.csv`. Small unit/smoke checks are appropriate. Review audit and split coverage before any training; no training or accuracy claim is part of this scaffold.

## Layout

`src/silentcare_audio/` holds reusable modules; `notebooks/` contains the four instructional notebooks; `tests/` has dataset-independent tests. Raw data, feature caches, model checkpoints, and notebook checkpoints are gitignored.

## Training and final evaluation

The root-level scripts reuse the modules in `src/silentcare_audio/`. First inspect and persist deterministic speaker assignments (this does not train):

```powershell
python train_model.py --prepare-splits-only --seed 42
```

This creates `data/processed/split_assignments.csv` and `data/processed/split_manifest.json`. It exhaustively chooses disjoint two-speaker validation and test groups and uses the other seven speakers for training. All six classes occur for each of the 11 speakers in the supplied metadata, so this 7/2/2 group allocation retains class coverage. Class counts and every pair of speaker boundaries are printed and checked. Repeating the command with the same metadata and seed reproduces the assignments.

Before training, verify the environment using the synthetic paths:

```powershell
python train_model.py --smoke-test
python test_model.py --smoke-test
```

The training smoke mode makes one synthetic Adam update and checks a checkpoint round-trip. Both smoke modes use temporary checkpoints and do not read VIVAE recordings. Start actual training only after both pass:

```powershell
python train_model.py --epochs 40 --batch-size 16 --learning-rate 0.0003 --seed 42
python test_model.py
```

Training uses `CrossEntropyLoss`, Adam, training-only feature statistics, and validation macro F1 for checkpoint selection. It caches only train and validation features and does not load test recordings during training. The selected checkpoint is `models/best_model.pth`; epoch history is `reports/training_history.csv`. `test_model.py` reads the saved held-out assignments after training and writes `reports/evaluation_metrics.json`, `reports/classification_report.csv`, `reports/confusion_matrix.csv`, and `reports/misclassified_examples.csv`. Test speakers are checked against the checkpoint's train/validation speaker lists.

## Windows Application Control and Linux environment

On the scaffold machine, the installed CPU PyTorch wheel is present but `import torch` fails with Windows error 4551: Application Control blocks loading `torch_python.dll` or a dependency. Scikit-learn 1.10.0 similarly fails loading its compiled `_isfinite` extension. Do not disable or bypass the policy; ask the device administrator to inspect the Code Integrity/Application Control events and approve a policy change if appropriate, or use an approved Linux machine. The event log query was denied to this process, so the specific policy/rule ID could not be determined. WSL was not installed when this project was prepared.

To run this same checkout from an approved Ubuntu/WSL environment, open the project through VS Code Remote - WSL and use a Linux virtual environment outside the Windows `.venv`:

```bash
PROJECT="/mnt/c/Users/Lenovo/OneDrive/Documents/ChatGPT/Non-verbal machine learning model using CNN/silentcare-ai"
cd "$PROJECT"
sudo apt update
sudo apt install -y python3-venv python3-pip libsndfile1
python3 -m venv "$HOME/.venvs/silentcare-ai"
source "$HOME/.venvs/silentcare-ai/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$PROJECT/requirements.txt"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name silentcare-ai-linux --display-name "Python (SilentCare AI, Linux)"
python "$PROJECT/train_model.py" --prepare-splits-only --seed 42
python "$PROJECT/train_model.py" --smoke-test
python "$PROJECT/test_model.py" --smoke-test
```

Select **Python (SilentCare AI, Linux)** in the VS Code notebook kernel picker. The Windows `.venv`, source code, and dataset remain in place; Linux creates its environment under `$HOME/.venvs`.
