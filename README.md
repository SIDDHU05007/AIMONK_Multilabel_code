# AIMONK_Multilabel_code

# Multi-Label Image Classification using PyTorch

This project implements a Deep Learning based Multi-Label Image Classification system using PyTorch and Transfer Learning with MobileNetV2 pretrained on ImageNet.

The objective is to predict multiple attributes present in an image where:
- Each image can contain multiple labels simultaneously
- Some labels may be unavailable (`NA`)
- Dataset may be imbalanced/skewed

The project includes:
- Training pipeline
- Handling missing labels
- Imbalance handling
- Fine-tuning pretrained CNN
- Loss curve plotting
- Inference pipeline
- Modular implementation

---

# Problem Statement

Given:
- A folder containing images
- A `labels.txt` file containing annotations

Each image has 4 attributes:

| Attribute | Meaning |
|---|---|
| Attr1 | Binary attribute |
| Attr2 | Binary attribute |
| Attr3 | Binary attribute |
| Attr4 | Binary attribute |

Possible values:

| Value | Meaning |
|---|---|
| 1 | Attribute present |
| 0 | Attribute absent |
| NA | Label unavailable |

Example:

```text
Image Name,Attr1,Attr2,Attr3,Attr4
image_0.jpg,1,NA,0,1
image_1.jpg,NA,0,0,0
image_2.jpg,1,1,0,0
```

---

# Project Structure

```text
project/
│
├── images/
│   ├── image_0.jpg
│   ├── image_1.jpg
│   └── ...
│
├── labels.txt
├── train.py
├── inference.py
├── best_model.pth
├── loss_curve.png
└── README.md
```

---

# Approach

## Transfer Learning

Instead of training from scratch, the project uses MobileNetV2 pretrained on ImageNet.

Advantages:
- Faster convergence
- Better feature extraction
- Requires less data
- Lower computational cost

The final classification layer is replaced with:

```python
nn.Linear(model.last_channel, 4)
```

for predicting 4 attributes.

---

# Multi-Label Classification

This is a multi-label classification problem because:
- One image can contain multiple attributes simultaneously
- Labels are independent of each other

Hence:
- Sigmoid activation is used instead of Softmax
- Binary Cross Entropy loss is used

---

# Handling Missing Labels (NA)

## Problem

Some labels are unavailable:

```text
1, NA, 0, 1
```

Discarding such images would waste useful training data.

## Solution Used

`NA` values are replaced with `-1`.

Example:

```python
df = df.replace("NA", -1)
```

During loss calculation, only valid labels contribute to loss.

### Masked BCE Loss

```python
mask = (targets != -1).float()

loss = criterion(outputs, targets)

loss = loss * mask

final_loss = loss.sum() / mask.sum()
```

## Advantages

- Uses all available images
- Ignores only unavailable annotations
- Prevents noisy gradients
- Improves dataset utilization

---

# Handling Class Imbalance

## Problem

The dataset may be skewed:

| Attribute | Positive Samples |
|---|---|
| Attr1 | 5000 |
| Attr4 | 100 |

This causes the model to favor majority classes.

## Solution Used

### WeightedRandomSampler

Minority-positive samples are sampled more frequently during training.

Benefits:
- Better minority representation
- Improved recall
- More balanced mini-batches

---

# Data Augmentation

The following augmentations are used:

| Augmentation | Purpose |
|---|---|
| Resize | Standardize image size |
| Horizontal Flip | Improve generalization |
| Rotation | Robustness to orientation |
| Color Jitter | Handle lighting variations |
| Normalization | Match ImageNet statistics |

Implementation:

```python
transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(),
    transforms.ToTensor(),
    transforms.Normalize()
])
```

---

# Loss Function

The project uses:

```python
BCEWithLogitsLoss
```

Why?
- Suitable for independent labels
- Numerically stable
- Combines Sigmoid + BCE internally

---

# Training Pipeline

Training Steps:
1. Read labels
2. Replace `NA` with `-1`
3. Create train-validation split
4. Apply augmentations
5. Load pretrained MobileNetV2
6. Replace classifier layer
7. Train using masked BCE loss
8. Save best model
9. Plot training loss curve

---

# Loss Curve

The training script generates:

```text
loss_curve.png
```

Plot specifications:

| Property | Value |
|---|---|
| X-axis | iteration_number |
| Y-axis | training_loss |
| Title | Aimonk_multilabel_problem |

---

# Inference Pipeline

The inference script:
1. Loads trained model
2. Preprocesses input image
3. Runs forward pass
4. Applies sigmoid activation
5. Uses threshold = 0.5
6. Prints predicted attributes

Example output:

```text
Attributes Present:
['Attr1', 'Attr4']
```

---

# Installation

Install dependencies:

```bash
pip install torch torchvision pandas pillow matplotlib scikit-learn
```

---

# Training

Run:

```bash
python train.py
```

Outputs:
- `best_model.pth`
- `loss_curve.png`

---

# Inference

Run:

```bash
python inference.py
```

---

# Future Improvements

## Better Imbalance Handling
- Focal Loss
- Class-Balanced Loss
- Per-label weighting

## Better Architectures
- EfficientNet
- ConvNeXt
- Swin Transformer
- ResNet50

## Better Augmentations
- MixUp
- CutMix
- RandAugment
- AutoAugment

## Better Threshold Optimization

Current threshold:

```python
0.5
```

Could optimize per-class thresholds using validation data.

## Advanced Metrics
- F1-score
- mAP (Mean Average Precision)
- Precision
- Recall
- ROC-AUC

## Semi-Supervised Learning

Missing labels can be better utilized using:
- Pseudo labeling
- Self-supervised learning
- Contrastive learning

---

# Assumptions

- Labels file is properly formatted
- Images are RGB images
- All images exist in `images/` folder

---

# Dependencies

| Library | Purpose |
|---|---|
| PyTorch | Deep learning |
| Torchvision | Pretrained models & transforms |
| Pandas | Data handling |
| PIL | Image loading |
| Matplotlib | Loss curve plotting |
| Scikit-learn | Train-validation split |

---

# Author

Implemented as part of a Multi-Label Classification assignment using Transfer Learning and PyTorch.
