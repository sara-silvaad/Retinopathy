# Diabetic Retinopathy Detection

Transfer-learning pipeline for grading diabetic retinopathy from fundus images using **InceptionV3**, **Xception**, and **ResNet50** backbones.

## Project Structure

```
diabetic_retinopathy/
├── configs/                 # Experiment configuration (YAML)
│   └── experiment.yaml
├── data/                    # ← created by prepare_data (git-ignored)
│   ├── train/               # raw JPEG images
│   ├── trainLabels.csv      # ground truth
│   └── tfrecords/           # TFRecord shards consumed by the pipeline
├── src/
│   ├── data/
│   │   ├── dataset.py       # TFRecord parsing & tf.data pipeline
│   │   └── preprocessing.py # Per-backbone image preprocessing
│   ├── models/
│   │   └── factory.py       # All model builders (sparse, DA, regularized, MSE, kappa-loss)
│   ├── training/
│   │   ├── callbacks.py     # Custom Keras callbacks (kappa tracking, early stopping)
│   │   └── trainer.py       # Training loop orchestration
│   ├── evaluation/
│   │   └── evaluate.py      # Inference, confusion matrix, threshold tuning
│   └── logging/
│       └── comet_logger.py  # Comet ML experiment logging
├── scripts/
│   ├── prepare_data.py      # Download from Kaggle + convert to TFRecords
│   ├── train.py             # CLI: train a model
│   └── evaluate.py          # CLI: run inference & evaluation
├── requirements.txt
└── README.md
```

---

## Data

### Source

The data comes from the **[Kaggle Diabetic Retinopathy Detection](https://www.kaggle.com/competitions/diabetic-retinopathy-detection)** competition.

It contains **~35,000 high-resolution retinal fundus photographs** taken under a variety of imaging conditions. Each image is labelled with a retinopathy grade from 0 to 4:

| Grade | Meaning                      |
|-------|------------------------------|
| 0     | No DR                        |
| 1     | Mild                         |
| 2     | Moderate                     |
| 3     | Severe                       |
| 4     | Proliferative DR             |

The raw competition data consists of:
- **`train/`** – folder of JPEG fundus images (e.g. `10_left.jpeg`, `10_right.jpeg`)
- **`trainLabels.csv`** – two columns: `image` (filename stem) and `level` (0–4)
- **`test/`** – unlabelled test images (not used in this pipeline)

### TFRecords

The training pipeline does **not** read raw JPEGs at training time. Instead, the images and labels are packed into **TFRecord** shards for efficient streaming. Each shard contains up to **1536 samples** with the following fields:

| Field        | Type         | Description                                    |
|--------------|--------------|------------------------------------------------|
| `image`      | `bytes`      | Raw JPEG bytes of the fundus image             |
| `image_name` | `bytes`      | Filename stem (e.g. `10_left`)                 |
| `eye`        | `int64`      | `0` = left eye, `1` = right eye               |
| `level_cat`  | `int64`      | Retinopathy grade (0–4)                        |

### How to get the data

#### Option A – Automatic download + conversion

```bash
# 1. Install the Kaggle CLI and place your API token
pip install kaggle
# Put kaggle.json in ~/.kaggle/kaggle.json
# Accept competition rules at:
#   https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules

# 2. Download raw data and convert to TFRecords in one step:
python -m scripts.prepare_data --download --convert --output-dir data/
```

#### Option B – If you already have TFRecords

If someone already converted the data to TFRecords (e.g. the files that were
on Google Drive at `Colab Notebooks/data/`), simply place them in a folder and
point the config at it:

```yaml
data:
  tfrecord_dir: "data/tfrecords"
```

#### Option C – Manual download

1. Go to https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data
2. Download `train.zip` and `trainLabels.csv.zip`
3. Extract into `data/train/` and `data/trainLabels.csv`
4. Run the conversion:
   ```bash
   python -m scripts.prepare_data --convert \
       --images-dir data/train \
       --labels-csv data/trainLabels.csv \
       --tfrecords-dir data/tfrecords
   ```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

See the [Data](#data) section above.

### 3. Configure experiment

Edit `configs/experiment.yaml`:

```yaml
data:
  tfrecord_dir: "data/tfrecords"
model:
  backbone: "xception"        # inception | xception | resnet
  variant: "sparse_da"        # sparse | sparse_da | sparse_regularized | mse | mse_da | kappa_loss
  trainable: true
  num_trainable_layers: 311
training:
  epochs: 10
  learning_rate: 0.01
```

### 4. Train

```bash
python -m scripts.train --config configs/experiment.yaml
```

### 5. Evaluate

```bash
python -m scripts.evaluate \
    --config configs/experiment.yaml \
    --checkpoint checkpoints/best_model.h5
```

---

## Supported Experiments

| Backbone    | Loss                              | Data Augmentation | Fine-tuning              |
|-------------|-----------------------------------|-------------------|--------------------------|
| InceptionV3 | Sparse categorical cross-entropy  | None / DA1 / DA2  | Frozen / Partial / Full  |
| Xception    | Sparse categorical cross-entropy  | None / DA1 / DA2  | Frozen / Partial / Full  |
| ResNet50    | MSE (regression)                  | None / DA1 / DA2  | Frozen / Partial / Full  |
| InceptionV3 | MSE (regression)                  | None / DA1 / DA2  | Frozen / Partial / Full  |
| Xception    | MSE (regression)                  | None / DA1 / DA2  | Frozen / Partial / Full  |
| InceptionV3 | Weighted Kappa Loss               | DA1               | Partial                  |
| Xception    | Weighted Kappa Loss               | DA1               | Partial                  |

### Data Augmentation Presets

- **DA1**: Random horizontal flip + rotation + zoom
- **DA2**: Random zoom + contrast + brightness

---

## Key Metrics

- **Quadratic Weighted Cohen's Kappa** – primary metric for ordinal classification
- **Accuracy**
- **Normalized Confusion Matrix**

## Experiment Logging

[Comet ML](https://www.comet.ml) integration is built in. Enable it in the config:

```yaml
logging:
  comet_enabled: true
  comet_api_key: "YOUR_KEY"
  comet_project: "retinopathology_640"
```
