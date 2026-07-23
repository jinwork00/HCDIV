# HCDIV

HCDIV is a PyTorch project for classifying potentially harmful or age-sensitive video content from combined visual and audio embeddings. It includes:

- a training and evaluation pipeline for pre-extracted NumPy feature batches;
- MLP classifiers with several loss functions;
- a Transformer classifier for sequential features;
- experimental entry points intended for Tent-based test-time adaptation; and
- a Flask REST API that extracts features from uploaded videos and returns a binary sensitivity result.

The repository is research-oriented. Several paths and runtime assumptions are specific to the original development environment and must be configured before the project can be run.

## Classification scheme

In the active multi-class configuration (`--featuresTo M`), the dataset loader maps each row's `parentdir` value to one of five ratings:

| Index | Rating | Example source categories |
| ---: | --- | --- |
| 0 | `ALL` | breastfeeding, modeling, swimming, yoga, gymnastics |
| 1 | `12+` | YouTube and animation videos |
| 2 | `15+` | ecchi, MMA, boxing, and UFC videos |
| 3 | `porn` | pornographic content |
| 4 | `gore` | gore content |

The authoritative mapping is implemented in `Dataset_SC.__init_labels__()` in `data_provider/data_loader.py`.

## Feature pipeline

The intended feature pipeline is:

1. Extract a 1,024-dimensional visual embedding with the bundled YouTube-8M/Inception-based extractor.
2. Extract a 128-dimensional audio embedding with VGGish.
3. Concatenate the embeddings into a 1,152-dimensional feature for each sampled segment.
4. Aggregate the segment sequence into a fixed-size 5,760-dimensional representation for non-sequential classification.
5. Pass the representation to an MLP or Transformer classifier.

The dataset documentation describes two feature variants:

- **Sequential:** one video is represented by a variable-length `N × 1152` array.
- **Non-sequential:** one video is aggregated into a `1 × 5760` array.

The current training scripts primarily target the non-sequential, five-class setup.

## Repository layout

```text
.
├── run.py                         # Main training and evaluation entry point
├── run_tent.py                    # Tent experiment entry point
├── data_provider/
│   ├── data_factory.py            # Dataset splitting and DataLoader creation
│   └── data_loader.py             # NPZ loading, label mapping, and scaling
├── dataset/
│   ├── dataset_index.csv          # Video metadata and source category labels
│   ├── dataset.py                 # Dataset-related implementation
│   └── README.md                  # Upstream dataset description
├── models/
│   ├── MLP.py                     # BCE-based MLP
│   ├── MLPCE.py                   # Cross-entropy MLP
│   ├── MLPFL.py                   # Focal-loss MLP
│   ├── MLPGFL.py                  # Generalized focal-loss MLP
│   ├── MLPTent.py                 # MLP variant used by Tent experiments
│   └── Transformer.py             # Transformer classifier
├── loss/FocalLoss.py              # Focal-loss implementations
├── exp/
│   ├── exp_basic.py               # Base experiment and device selection
│   ├── exp_main.py                # Main training, validation, and test loops
│   └── exp_tent.py                # Tent experiment logic
├── feature_extractor/
│   ├── feature_extractor/         # Image and audio extraction implementation
│   └── parameter/                 # VGGish checkpoint and PCA parameters
├── HCVClassifier/Classifier.py    # End-to-end video inference wrapper
├── flaskNamespace.py              # REST resource and upload handling
├── flask_server.py                # Flask server entry point
├── scripts/                       # Experiment shell scripts
├── environment.yml                # Primary Conda environment
└── envHCDIV.yaml                  # Alternative environment snapshot
```

The repository also contains bundled or copied third-party resources under `yt8m/` and parts of `feature_extractor/`. Review their respective license and README files before redistribution.

## Requirements

The primary environment file specifies:

- Python 3.11.8
- PyTorch 2.2.2
- Torchvision 0.17.2
- Torchaudio 2.2.2
- CUDA 11.8
- NumPy 1.26.4
- FFmpeg
- Flask 3.0.2
- Flask-RESTX 1.3.0
- MoviePy 1.0.3
- OpenCV 4.9

A CUDA-capable GPU is optional for the main training entry point because `run.py` currently defaults to CPU. Feature extraction and the API have additional GPU and TensorFlow-era compatibility assumptions; see [Known limitations](#known-limitations).

## Installation

Create the primary Conda environment:

```bash
conda env create -f environment.yml
conda activate tmptf3
```

The environment file includes CUDA 11.8 packages. For a CPU-only installation, create a separate environment definition or replace the CUDA-enabled PyTorch packages with CPU builds appropriate for the target platform.

`envHCDIV.yaml` is an alternative environment snapshot named `tmptf`. It includes Windows-specific packages and should not be treated as a portable replacement for `environment.yml`.

## Dataset preparation

Training feature batches are not present in this working tree. A typical local layout is:

```text
dataset/
├── dataset_index.csv
└── Sensitive Content Dataset/
    ├── train_val_batches/
    │   ├── batch_0.npz
    │   ├── batch_1.npz
    │   └── ...
    └── non_sequential_train_val_batches/
        ├── batch_0.npz
        ├── batch_1.npz
        └── ...
```

### NPZ format

Each `.npz` file contains multiple video samples:

- **Key:** `<binary_label>_<video_id>`, such as `proper_MqnZqzAxQTk` or `improper_gore122`.
- **Value:** a NumPy feature array for that video.

For multi-class loading, the binary prefix is not used as the final label. The loader removes the first underscore-separated component, looks up the remaining video ID in `dataset_index.csv`, and maps its `parentdir` value to one of the five ratings.

Video IDs may contain underscores. The loader preserves them by joining every key component after the first one.

### Required CSV columns

`dataset/dataset_index.csv` must contain at least:

| Column | Purpose |
| --- | --- |
| `filename` | Matches the video ID derived from each NPZ key |
| `parentdir` | Source category used to derive the five-class label |

Rows whose filename is missing or whose `parentdir` is not present in the hard-coded mapping are excluded and reported during loading.

### Loading and splitting behavior

The active loader:

1. expands `<root_path>/<data_path>/*`;
2. sorts matching entries by modification time;
3. loads every matching NPZ file into memory;
4. one-hot encodes labels;
5. fits `StandardScaler` on the complete loaded feature set;
6. creates contiguous 80% training, 10% validation, and 10% test slices; and
7. creates DataLoaders with `drop_last=True` for every split.

Important consequences:

- The complete feature dataset must fit in memory.
- The split is not randomized before slicing.
- Scaling is fitted before the train/validation/test split, which leaks validation and test distribution information into preprocessing.
- Small validation or test splits may produce zero batches when their size is below `--batch_size`.
- The glob matches all entries in the data directory; keep unrelated or non-NPZ files out of it.

These behaviors document the current implementation, not recommended production practice.

## Training

The following example matches the main five-class, non-sequential MLP configuration:

```bash
python run.py \
  --is_training 1 \
  --model MLPCE \
  --data Sensitive \
  --root_path ./dataset/ \
  --data_path "Sensitive Content Dataset/non_sequential_train_val_batches" \
  --featuresTo M \
  --enc_in 5760 \
  --dec_in 5760 \
  --c_out 5 \
  --d_linear1 3072 \
  --d_linear2 3072 \
  --batch_size 512 \
  --train_epochs 100 \
  --patience 20 \
  --learning_rate 0.0005 \
  --num_workers 4 \
  --output_folder_name SensitiveContentInVideo
```

The arguments `--is_training`, `--model`, and `--data` are marked as required even though defaults are declared in the argument parser.

### Available models

| Model argument | Architecture and training loss |
| --- | --- |
| `MLP` | Two hidden linear layers with Mish activations; binary cross-entropy on sigmoid outputs |
| `MLPCE` | Same MLP architecture; cross-entropy loss |
| `MLPFL` | Same MLP architecture; focal loss |
| `MLPGFL` | Same MLP architecture; generalized focal loss |
| `Transformer` | Encoder-decoder Transformer with embedded sequence inputs |

`MLPCE`, `MLPFL`, and `MLPGFL` are the variants used by `scripts/train.sh`.

### Checkpoints

Early stopping stores the best model under:

```text
<checkpoints>/<output_folder_name>/<generated_experiment_name>/checkpoint.pth
```

The generated experiment name includes the model, a substring derived from `data_path`, feature mode, batch size, sequence lengths, model dimensions, embedding mode, and iteration number. As a result:

- changing any of those arguments changes the expected checkpoint path;
- unusual `data_path` values can produce unintuitive nested directories; and
- evaluation must use settings that resolve to the same generated path as training.

The default checkpoint root is `./checkpoints/`.

### Batch experiment script

```bash
bash scripts/train.sh
```

Before using this script, replace its hard-coded absolute `--data_path` with a valid path on the target system. The script performs a broad hyperparameter sweep and redirects output into `logs/MLP_rank/`.

The project also contains:

- `scripts/trainBi.sh` for an older binary-classification experiment; and
- `scripts/trainTent.sh` for Tent experiments.

Both scripts should be treated as experimental configurations rather than verified quick-start commands.

The local `tent` package imported by `exp/exp_tent.py` is not present in this repository. Consequently, `run_tent.py` and `scripts/trainTent.sh` are not runnable without separately restoring or replacing that dependency.

## Evaluation

Set `--is_training 0` and pass the same path- and architecture-related arguments used during training:

```bash
python run.py \
  --is_training 0 \
  --model MLPCE \
  --data Sensitive \
  --root_path ./dataset/ \
  --data_path "Sensitive Content Dataset/non_sequential_train_val_batches" \
  --featuresTo M \
  --enc_in 5760 \
  --dec_in 5760 \
  --c_out 5 \
  --d_linear1 3072 \
  --d_linear2 3072 \
  --batch_size 512 \
  --num_workers 4 \
  --output_folder_name SensitiveContentInVideo
```

Evaluation still loads and splits the full dataset through the same global dataset loader. It is not a standalone single-file inference command.

## REST API

The API accepts a video upload, extracts image and audio features, loads a fixed MLPCE checkpoint, and returns an `is_sensitive` Boolean.

### Required assets and configuration

Before starting the server:

1. Ensure these VGGish assets exist:

   ```text
   feature_extractor/parameter/vggish_model.ckpt
   feature_extractor/parameter/vggish_pca_params.npz
   ```

2. Provide a trained `checkpoint.pth`.
3. Update the hard-coded checkpoint path in `HCVClassifier/Classifier.py`.
4. Ensure the `temp/` directory exists and is writable.
5. Ensure FFmpeg is available to MoviePy.
6. Verify that the image and audio feature extractors are compatible with the installed TensorFlow/CUDA stack.

The classifier is instantiated while `flaskNamespace.py` is imported, so a missing checkpoint or extractor dependency prevents the server from starting.

### Start the server

```bash
python flask_server.py
```

The development server listens on all interfaces at port `9090`:

```text
http://localhost:9090/
```

Flask-RESTX exposes its API documentation at the root URL.

### Classify a video

```bash
curl -X POST \
  -F "video=@./temp/demo.mp4" \
  http://localhost:9090/process_video/sensitive_classify
```

Example response:

```json
{
  "is_sensitive": true
}
```

A request without a multipart field named `video` returns HTTP 400:

```json
{
  "fail": "no video in requests"
}
```

### API result semantics

The underlying model has five outputs, but the API currently reduces the prediction to a Boolean:

- predicted index `0` (`ALL`) → `false`;
- any other predicted index (`12+`, `15+`, `porn`, or `gore`) → `true`.

The API therefore treats age-restricted but non-explicit classes as sensitive and does not return the predicted rating or confidence.

## Main command-line options

| Option | Default | Notes |
| --- | --- | --- |
| `--is_training` | `1` | Required; `1` trains then tests, `0` loads a checkpoint and tests |
| `--model` | `Affine` | Required; the default is not a registered model |
| `--data` | `Sensitive Content Dataset` | Required; the only registered loader key is `Sensitive` |
| `--root_path` | `./dataset/` | Dataset root |
| `--data_path` | `Sensitive Content Dataset` | Path relative to `root_path`, although absolute paths override it through `os.path.join` behavior |
| `--featuresTo` | `M` | `M` activates the five-class mapping |
| `--enc_in` | `5760` | Input dimension |
| `--c_out` | `2` | Must normally be set to `5` for multi-class training |
| `--d_linear1` | `2048` | First MLP hidden dimension |
| `--d_linear2` | `3096` | Second MLP hidden dimension; note the unusual default |
| `--batch_size` | `16` | DataLoader batch size |
| `--train_epochs` | `15` | Maximum epoch count |
| `--patience` | `10` | Early-stopping patience |
| `--learning_rate` | `0.001` | Optimizer learning rate |
| `--num_workers` | `10` | DataLoader worker count |
| `--checkpoints` | `./checkpoints/` | Checkpoint root |
| `--use_amp` | disabled | Enables CUDA automatic mixed precision |
| `--use_gpu` | `False` | Declared with `type=bool`; see limitations below |

See the parser in `run.py` for the complete option list.

## Known limitations

The following issues were identified by static inspection of the current source:

### Configuration and portability

- `run.py` defaults to CPU, and its automatic CUDA detection and multi-GPU initialization block is commented out.
- `run_tent.py` retains CUDA detection, but its imported local `tent` package is absent from this repository.
- `--use_gpu` uses `argparse` with `type=bool`. Values such as the string `"False"` may still evaluate as true; this is not a reliable Boolean CLI interface.
- The declared default model (`Affine`) is not present in the model registry.
- The declared default data value (`Sensitive Content Dataset`) is not present in the data registry. Explicitly pass `--data Sensitive`.
- `scripts/train.sh` contains a machine-specific absolute dataset path.
- The environment definitions contain platform- and accelerator-specific packages and are not fully portable.

### Dataset and preprocessing

- The dataset is loaded fully into RAM.
- `StandardScaler` is fitted on the complete dataset before splitting, causing preprocessing leakage.
- Splits are contiguous and based on file/sample order rather than randomized or stratified.
- Every split uses `drop_last=True`.
- A module-level `dataset_instance` is cached and reused across train, validation, and test calls.
- The binary path (`featuresTo` other than `M`) produces string labels but later passes the label list directly to `torch.tensor`; this path is inconsistent with the active one-hot encoding logic.
- `Dataset_Pred` contains float slice sizes and references `features_list_list`, which is not initialized. It is not used by the active `data_provider()` path.

### Model and loss behavior

- Models expect different target representations. The current loader emits one-hot floating-point targets, and not every PyTorch loss or metric path handles those targets identically.
- `MLPFL` constructs its focal-loss helper with `device='cpu'`, which may conflict with GPU-resident predictions.
- Several squeeze operations can remove the batch dimension when the batch size is one.
- Some parsed arguments are inherited from forecasting code and are unused by the MLP models.

### Checkpoint and evaluation behavior

- The generated checkpoint directory depends on a fixed substring operation on `data_path` (`data_path[14:]` in `run.py`), making paths sensitive to the exact input string.
- API inference uses a hard-coded checkpoint path and fixed architecture dimensions.
- No API checkpoint is included in the current working tree.
- Evaluation relies on reconstructing the exact generated experiment path rather than accepting a direct checkpoint file argument.

### API and inference

- `flask_server.py` clears `CUDA_VISIBLE_DEVICES`, while the feature extractors are initialized with `which_gpu=0`; the intended device behavior is ambiguous.
- The classifier does not explicitly call `model.eval()` or wrap prediction in `torch.no_grad()`.
- The same `temp/audio.wav` filename is shared across requests, so concurrent requests can overwrite one another.
- Uploaded temporary videos are not deleted because cleanup is commented out.
- The upload limit is 1 GiB, which can produce substantial temporary storage use.
- The classifier logs predictions and uses a Boolean response that discards the five-class rating.
- The API uses Flask's development server and is not configured as a production WSGI deployment.

## Reproducibility

`run.py` seeds Python's `random` module, NumPy, and PyTorch with `1024`. It does not configure deterministic CUDA algorithms or seed DataLoader workers explicitly, so complete reproducibility across devices and runs is not guaranteed.

## Data, safety, and licensing

The dataset described by this project includes pornography, gore, violence, and other potentially distressing material. Apply appropriate access controls, review procedures, and legal or institutional requirements when handling the source videos or derived metadata.

The root repository does not declare a single project-wide license in the current working tree. Bundled components such as YouTube-8M include their own licensing information under `yt8m/LICENSE`. Confirm the licensing status of the project code, dataset, model checkpoints, and third-party assets before reuse or distribution.

For the upstream dataset description, see `dataset/README.md`.
