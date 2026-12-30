# Image Detection with Noise Entropy

Train and evaluate real vs. AI-generated image classifiers with local noise entropy, noise residuals, or RGB pixels.

## Installation

Use Python 3.10 or 3.11. For GPU training, install a matching pair of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) builds for your CUDA environment first.

```bash
python -m pip install -r requirements.txt
```

## Data

Pass the directory containing both classes to each of `--train`, `--val`, and `--data`. Each split can live in a different location.

```text
dataset/
├── 0_real/
│   └── image.png
└── 1_fake/
    └── image.jpg
```

The loader searches both class folders recursively and ignores other top-level folders. It converts images to RGB. The positive class is `1_fake`.

## Models and features

Choose a backbone with `--model xception`, `--model resnet50`, or `--model efficientformerv2_s0`.

| `--features` | Input | Classifier representation |
| --- | --- | --- |
| `entropy` | Original images | Local entropy of the non-local means residual |
| `noise` | Original images | Normalized non-local means residual |
| `rgb` | Original images or precomputed maps | Pixels as loaded |

The residual uses unsigned 8-bit subtraction before conversion to float and min–max scaling. For JPEG sources, each generated feature map passes through JPEG encoding and decoding to match file-based preprocessing.

Entropy extraction resizes the residual to 1024 × 1024 with bicubic interpolation. Each channel uses ten equal-width bins over its own intensity range. Non-overlapping 2 × 2 windows yield a 512 × 512 entropy map per channel. The three channels share a final min–max scaling step.

All models use 224 × 224 inputs and ImageNet normalization. Training applies random resized cropping and horizontal flipping after resizing.

## Training

```bash
python train.py --train datasets/train --val datasets/val --model xception --features entropy --epochs 15 --lr 0.001 --batch-size 16 --output runs/entropy
```

Training uses Adam and cross-entropy. Set `--class-weights REAL FAKE` to weight the classes in label order. Omit the flag for equal weights. Use `--init weights/model.pth` to start from existing weights with a fresh optimizer.

The output directory contains `best.pth` (highest validation accuracy), `last.pth`, and `metrics.jsonl`. Add `--save-each` for per-epoch weights. Use a separate output directory for each run.

## Evaluation

```bash
python test.py --data datasets/test --model xception --features entropy --weights runs/entropy/best.pth --output runs/entropy/test.jsonl
```

Select the backbone and feature representation used for training. The loader accepts a plain PyTorch state dictionary or one stored under `state_dict`, `model_state_dict`, or `model`. It handles the `module.` prefix and checks all parameter names and shapes.

Results include sample count, loss, accuracy, precision, recall, F1, ROC AUC, and average precision. Ranking metrics use the softmax probability of `1_fake`. Each evaluation prints one JSON record and optionally appends it to `--output`.

Both commands accept `--device`, `--batch-size`, `--workers`, and `--seed`. The default device is CUDA when available and CPU otherwise.

## Robustness

Use the original images as input. Each condition is applied independently before feature extraction. Pass one or more space-separated values per option. All perturbation strengths are supplied by the caller.

| Option | Parameter |
| --- | --- |
| `--gaussian-noise` | Standard deviation in pixel intensity units |
| `--gaussian-blur` | Gaussian radius in pixels |
| `--jpeg` | Integer JPEG quality |

```bash
python test.py --data datasets/test --model xception --features entropy --weights runs/entropy/best.pth --gaussian-noise "$STD" --gaussian-blur "$RADIUS" --jpeg "$QUALITY" --include-clean --output runs/entropy/robustness.jsonl
```

Set the shell variables to the desired strengths or replace them with your values. Omit any unused option. With no perturbation options, evaluation runs on clean images. Add `--include-clean` to include that result alongside the requested conditions.

## Precomputed maps

For repeated training, export `noise` or `entropy` maps once per split to a new directory.

```bash
python preprocess.py --data datasets/train --features entropy --output datasets/maps/train
python preprocess.py --data datasets/val --features entropy --output datasets/maps/val
python train.py --train datasets/maps/train --val datasets/maps/val --model xception --features rgb --epochs 15 --lr 0.001 --batch-size 16 --output runs/maps
```

Maps retain the class directory structure and use a lossless PNG container. Choose `--features rgb` to read existing maps directly. When evaluating the same model on original images, choose the feature type used to create the maps.
