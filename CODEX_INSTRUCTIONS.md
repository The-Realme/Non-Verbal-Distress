# Codex Project Instructions — SilentCare AI Audio Emotion Classifier

## 1. Your role and immediate objective

Act as the implementation engineer for the **audio-classification branch** of the SilentCare AI prototype.

The user has decided to implement a **2D CNN using log-Mel spectrograms**. They have previous CNN image-classification experience but are new to audio ML. Keep the implementation understandable, modular, and suitable for learning.

**Immediate task:** inspect the project folder and the supplied VIVAE ZIP, create the project structure, create a Windows-friendly Python virtual-environment/setup guide, and implement the initial dataset-audit, preprocessing, CNN, training, and evaluation code plus VS Code Jupyter notebooks.

**Do not start a full model-training run yet.** The user will review the scaffold and run the training notebook later. You may run small, quick smoke tests (for example, parse filenames, load a few WAV files, generate a few spectrograms, and run one forward pass with synthetic or one-sample input). Do not run all epochs or claim any model accuracy.

Do not build the webcam pipeline, web dashboard, API, or multimodal fusion in this phase. This is an isolated audio-model branch that can be integrated into SilentCare AI later.

## 2. Dataset facts verified from the supplied `VIVAE-1.zip`

The supplied archive has this internal structure:

```text
VIVAE-1/
└── VIVAE/
    ├── core_set/
    └── full_set/
```

Verified contents:

- `core_set`: 480 WAV files, speakers S01–S10.
- `full_set`: 1,085 WAV files, speakers S01–S11.
- All 480 recordings in `core_set` are exact file-content duplicates of recordings also present in `full_set` (SHA-256 comparison).
- Therefore, use **only `full_set`** for the initial experiments. Do not combine `core_set` and `full_set`, as that would double-count the core recordings.
- `full_set` contains six categories:
  - `achievement`: 161
  - `anger`: 174
  - `fear`: 176
  - `pain`: 185
  - `pleasure`: 202
  - `surprise`: 187
- The filename also encodes four intensity labels: `low`, `moderate`, `strong`, `peak`.
- `full_set` intensity counts: low 262, moderate 269, strong 282, peak 272.
- All inspected `full_set` WAV files are mono, 44,100 Hz, 16-bit PCM.
- Duration range in `full_set`: approximately 0.40–2.00 seconds; mean approximately 0.90 seconds; total duration approximately 16.3 minutes.

Filename pattern:

```text
S01_anger_low_02.wav
```

Interpretation:

- `S01`: speaker ID
- `anger`: emotion/category
- `low`: intensity
- `02`: recording/item index

Do not assume the dataset contains sadness, happiness, neutral speech, or general clinical distress labels. It contains only the six categories listed above. Preserve the dataset's original class names, especially `achievement` and `pleasure`; do not casually rename them to generic happiness.

The initial supervised task is **six-class audio-vocalisation category classification**. This model must not be described as a medical diagnostic model or as a reliable detector of a patient's clinical state.

## 3. Expected local dataset location

The preferred archive location is:

```text
silentcare-ai/
└── data/
    └── raw/
        └── VIVAE/
            └── VIVAE-1.zip
```

The user may initially place `VIVAE-1.zip` in the project root instead. If so, create `data/raw/VIVAE/` and **copy** the archive there; leave the original root copy untouched. Never delete, rename, modify, or overwrite the original archive. If the ZIP is not present anywhere in the workspace, stop and tell the user to download/copy it into the project.

When extracted there, the nested archive paths should resolve to:

```text
silentcare-ai/data/raw/VIVAE/VIVAE-1/VIVAE/core_set/
silentcare-ai/data/raw/VIVAE/VIVAE-1/VIVAE/full_set/
```

Implement dataset-path discovery so it can locate `full_set` under the configured VIVAE raw-data directory, but do not silently choose an arbitrary folder if multiple candidates exist. Print the resolved path clearly. If the ZIP or `full_set` is missing, explain what the user needs to place and where; do not fabricate data or silently download a replacement.

Never modify, rename, delete, or overwrite the original WAV recordings or ZIP archive.

## 4. Required project structure

Create a clean, modular structure similar to this (minor improvements are allowed, but explain them):

```text
silentcare-ai/
├── CODEX_INSTRUCTIONS.md
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── VIVAE/
│   │       └── VIVAE-1.zip
│   └── processed/
│       ├── metadata.csv
│       └── logmel/
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_audio_preprocessing.ipynb
│   ├── 03_cnn_training.ipynb
│   └── 04_model_evaluation.ipynb
├── src/
│   └── silentcare_audio/
│       ├── __init__.py
│       ├── config.py
│       ├── metadata.py
│       ├── audio.py
│       ├── features.py
│       ├── dataset.py
│       ├── model.py
│       ├── splits.py
│       ├── training.py
│       ├── evaluation.py
│       └── inference.py
├── models/
├── reports/
│   └── figures/
└── tests/
    ├── test_metadata.py
    └── test_features.py
```

Create directories as needed. Generated data, extracted raw data, model checkpoints, caches, and notebook checkpoints should be excluded from Git where appropriate. Do not add the large dataset archive or WAV recordings to Git.

## 5. Technology choices

Use:

- Python
- PyTorch for the CNN and training loop
- Librosa + SoundFile for audio loading and log-Mel feature extraction
- NumPy and Pandas for arrays and metadata
- Scikit-learn for speaker-grouped splitting and evaluation metrics
- Matplotlib and Seaborn for plots
- Jupyter / IPykernel for notebooks inside VS Code
- Pytest for small unit tests
- TQDM for visible progress during feature extraction/training

Avoid TensorFlow/Keras in this implementation. Do not install both major deep-learning frameworks.

Do not install `torchvision` or `torchaudio` unless a real implementation need arises. They are not required for this Librosa + PyTorch CNN pipeline.

For Windows, use a project-local virtual environment (`.venv`). Never install project dependencies into the global Python environment. First inspect available Python versions (`py -0p`) and GPU information (`nvidia-smi` if available). Prefer a Python version currently supported by the selected PyTorch Windows build. Do not assume the user has an NVIDIA GPU. If GPU support is unclear, create the setup instructions for a CPU PyTorch installation first and document how to switch to the official CUDA-specific PyTorch command later. Do not guess CUDA versions.

Create `requirements.txt` for the non-PyTorch packages and give a separate, clearly labelled PyTorch installation command in README. If you decide to include PyTorch in `requirements.txt`, explain how the user should select the correct CPU/CUDA wheel. Do not hard-code an obsolete CUDA build.

## 6. Audio preprocessing and feature representation

Implement a reproducible preprocessing pipeline with configurable settings in one central config module:

- Sample rate: 16,000 Hz.
- Mono audio.
- Fixed waveform duration: 2.0 seconds.
- Pad short recordings with zeros.
- Crop any longer recording deterministically (prefer centre crop); log a warning when cropping occurs.
- `n_fft = 1024`.
- `hop_length = 256`.
- `n_mels = 64`.
- `fmin = 50` Hz.
- `fmax = 8000` Hz (Nyquist at 16 kHz).
- Produce a single-channel log-Mel spectrogram for each WAV file.
- Ensure the resulting time dimension is consistent across all examples. If the STFT implementation produces a one-frame difference, pad/crop the feature map explicitly and test its final shape.

Important signal-processing safeguards:

1. Do not apply per-recording peak normalisation by default. It can erase loudness differences that may carry vocal-intensity information.
2. Do not use `ref=np.max` independently for every recording when converting to dB, because that normalises every clip against its own maximum and can remove absolute-level information. Use a consistent reference and document the choice.
3. Compute feature standardisation statistics from the **training split only**, then apply those same statistics to validation and test data. Never calculate normalisation statistics using the entire dataset before splitting.
4. Keep preprocessing deterministic for validation and test.
5. Do not apply pitch shifting or time stretching in the first baseline; such transformations can alter emotion-related vocal cues. Start with no augmentation. Optional mild SpecAugment may be added behind a disabled-by-default config option and applied to training data only, after the baseline works.
6. Keep the original intensity value in metadata for analysis, even though the first CNN predicts only the six emotion/category labels.

Prefer a transparent feature-cache format such as `.npy` plus a metadata CSV, or another simple format that can be regenerated. Do not make feature caching obscure or difficult to invalidate when preprocessing settings change. Store the feature configuration with the cache or include it in a manifest so a stale cache is not silently reused.

## 7. Metadata and data-audit requirements

Create metadata from `full_set` filenames using a strict, case-insensitive regular expression. Expected fields:

- `file_path`
- `filename`
- `speaker_id`
- `label`
- `intensity`
- `recording_index`
- `duration_seconds`
- `sample_rate`
- `channels`

Validate labels against exactly:

```python
["achievement", "anger", "fear", "pain", "pleasure", "surprise"]
```

Validate intensity against exactly:

```python
["low", "moderate", "strong", "peak"]
```

`01_dataset_audit.ipynb` must:

1. Resolve and display the `full_set` path.
2. Count WAV files and compare the count with the expected 1,085 (warn if it differs; do not fail blindly if the user's archive differs).
3. Parse filenames and produce a Pandas DataFrame.
4. Check invalid filenames, duplicate paths, missing files, corrupt/unreadable audio, unexpected labels, and unexpected intensity values.
5. Show category counts and intensity counts.
6. Show category-by-intensity and category-by-speaker distributions.
7. Calculate duration statistics.
8. Display waveform and log-Mel examples for several different classes.
9. Save the audited metadata to `data/processed/metadata.csv`.
10. End with a plain-language audit summary and warnings.

Use `core_set` only to verify the known overlap or for a later balanced experiment. Do not train on both folders.

## 8. Train/validation/test strategy — critical

The full set has only 11 speakers. **Do not use a random recording-level train/test split.** That would allow the same person's voice to occur in training and test data and could inflate results.

Implement deterministic, speaker-independent splits. Use `speaker_id` as the grouping variable. A grouped stratification method such as scikit-learn `StratifiedGroupKFold` may be used to create folds, with one group-disjoint fold for validation, one for test, and remaining folds for training. Because there are only 11 speakers, inspect and report the actual speaker IDs and per-class coverage of every split.

Requirements:

- No `speaker_id` may appear in more than one of train, validation, and test.
- Print the speaker IDs in each split.
- Print per-class counts for each split.
- Warn clearly if a split is missing one or more classes.
- Do not silently fall back to random row-level splitting.
- Make random seed and split method configurable.
- Do not tune hyperparameters or thresholds on the test set.

If a suitable 7/2/2 speaker split cannot preserve class representation, explain the limitation and use group-aware cross-validation for development rather than weakening the no-speaker-leakage rule. Document that an 11-speaker dataset cannot provide a highly precise estimate of generalisation to all unseen speakers.

## 9. CNN architecture

Implement a compact 2D CNN suitable for a small dataset. It should accept input shaped:

```text
[batch_size, 1, n_mels, time_frames]
```

Recommended starting architecture:

- Conv2d: 1 → 32 channels, kernel 3×3, padding 1
- BatchNorm2d + ReLU + MaxPool2d
- Conv2d: 32 → 64 channels, kernel 3×3, padding 1
- BatchNorm2d + ReLU + MaxPool2d
- Conv2d: 64 → 128 channels, kernel 3×3, padding 1
- BatchNorm2d + ReLU
- Adaptive average pooling to 1×1
- Flatten
- Dropout around 0.3
- Linear layer to 6 output logits

Make the class count derive from the label mapping/config, not a magic number repeated throughout the code. Use a stable, saved label-to-index mapping.

The model returns logits. Apply softmax only for inference/reporting, not before `CrossEntropyLoss`.

Keep the model small and readable. Do not add LSTM, Transformer, pretrained models, or multi-task intensity classification in this first CNN baseline.

## 10. Training implementation (write code, but do not train yet)

Implement a clear training module and notebook cell sequence. Suggested starting settings:

- Optimizer: AdamW
- Learning rate: 3e-4
- Weight decay: 1e-4
- Batch size: 16 or 32, configurable
- Maximum epochs: 40 (configurable)
- Early stopping patience: 8
- Loss: CrossEntropyLoss; calculate optional class weights from the training split only if the imbalance warrants it.
- Select the best checkpoint using validation macro F1 (or document a clearly justified alternative).
- Save per-epoch training and validation loss/metrics to CSV.
- Save the best checkpoint with model state, label mapping, feature configuration, and normalisation statistics.
- Fix random seeds and document limits to reproducibility across devices.
- Detect CPU/CUDA availability safely and print the selected device.
- Show progress with TQDM.
- Handle a final batch of size one safely (avoid BatchNorm failure where relevant; if needed, use `drop_last=True` only for training or adjust the architecture).

Do not print a fabricated accuracy or make performance claims. The first training run will be performed by the user after reviewing the audit and split design.

## 11. Evaluation and inference

`04_model_evaluation.ipynb` and the evaluation module should support:

- Test accuracy.
- Balanced accuracy.
- Macro precision, macro recall, macro F1.
- Weighted F1.
- Per-class precision/recall/F1 and support.
- Confusion matrix with readable class labels.
- Optional normalised confusion matrix.
- A short list of misclassified examples with true label, predicted label, and speaker ID.
- Breakdown by intensity to see whether performance changes across intensity levels.

The test set is evaluated only after model selection is complete. Clearly distinguish validation results from final test results.

Implement a simple inference function that accepts a WAV path, applies exactly the saved preprocessing and normalisation, loads the checkpoint, and returns class probabilities plus the predicted dataset category. It must not silently change sample rate, feature settings, class order, or preprocessing between training and inference.

## 12. Notebook requirements

Use real `.ipynb` notebooks that open and execute in VS Code with the project's `.venv` kernel. Notebooks should be instructional and clean, with Markdown explanations before major code cells.

- `01_dataset_audit.ipynb`: metadata, integrity checks, distributions, waveform/log-Mel examples.
- `02_audio_preprocessing.ipynb`: explain resampling, padding, Mel spectrograms, feature shape, and cache generation. Include plots.
- `03_cnn_training.ipynb`: instantiate datasets/loaders/model and provide training cells. Do not execute a full training run as part of scaffolding.
- `04_model_evaluation.ipynb`: load the best checkpoint and evaluate the held-out test set.

Avoid giant notebook cells. Keep reusable logic in `src/silentcare_audio/` and import it from notebooks.

## 13. Windows developer experience

README must give exact PowerShell commands for:

1. Checking Python (`py -0p` and `py --version`).
2. Creating `.venv` with the chosen Python executable.
3. Activating `.venv`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
4. Installing dependencies.
5. Installing the appropriate PyTorch wheel using the official PyTorch installation selector (do not guess CUDA build).
6. Registering the notebook kernel:
   ```powershell
   python -m ipykernel install --user --name silentcare-ai --display-name "Python (SilentCare AI)"
   ```
7. Opening the folder in VS Code and selecting the `Python (SilentCare AI)` kernel.
8. Running the notebooks in order.

Mention that VS Code needs the Microsoft **Python** and **Jupyter** extensions. Pylance is optional but recommended.

Do not put Linux activation commands in the main Windows setup path. They may appear in an optional note only.

## 14. Code quality, tests, and safety

- Use type hints for public functions where practical.
- Add useful docstrings and comments explaining audio-specific decisions.
- Use `pathlib.Path`, not brittle hard-coded absolute paths.
- Avoid machine-specific absolute paths in committed code.
- Validate shapes, labels, and file existence with helpful error messages.
- Write small tests for filename parsing and fixed-shape log-Mel generation. Tests must not require the full dataset.
- Run the tests and quick smoke checks only; do not launch full training.
- Create `.gitignore` for `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, generated caches, extracted raw dataset, model checkpoints, and large generated artifacts.
- Never claim this model diagnoses pain, fear, or any medical condition. It classifies labels represented in a research dataset.
- Do not add facial, webcam, or clinical risk inference in this audio branch.

## 15. Required completion report from Codex

When the scaffold is ready, report:

1. Files and folders created.
2. Dataset path detected and number of WAV recordings found in `full_set`.
3. Which Python interpreter and virtual environment are configured.
4. Whether PyTorch is CPU or CUDA-enabled (if installed), and how that was determined.
5. Which smoke tests were run and their results.
6. Exact command to launch VS Code / open the project.
7. Which notebook the user should open first.
8. Any unresolved issue that needs the user's attention.

Stop after scaffolding, audit support, and smoke tests. Do not start full CNN training until the user explicitly asks to train.
