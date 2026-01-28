# Part 3: Exercise 3 - Application to Recognition and Detection

## Overview
This exercise explores three fundamental computer vision tasks: image classification/recognition, image segmentation, and object detection. Each task builds upon CNNs but differs in its output and objectives.

---

## Task 1: Recognition/Classification (Completed)

### Summary
- **Objective:** Predict the class/category of an entire image
- **Output:** Single class label (or probability distribution over classes)
- **Implementation:** Exercise 1 - Basic CNN achieving 70.19% accuracy on CIFAR-10
- **Example:** Input image → CNN → Output: "Dog" or [0.1, 0.8, 0.05, 0.05] (probabilities)

---

## Task 2: Image Segmentation

### What is Image Segmentation?

Image segmentation is the task of **classifying each pixel** in an image, assigning it to a semantic class. Unlike classification (one label per image), segmentation produces a pixel-wise prediction map.

#### Classification vs. Segmentation

```
INPUT IMAGE (32×32):
┌──────────────────────┐
│   CAT IMAGE          │
│                      │
│   [actual pixels]    │
└──────────────────────┘
         ↓
    ┌────┴────┐
    │          │
    ▼          ▼

CLASSIFICATION:       SEGMENTATION:
Output: "Cat"         Output: Mask (pixel-wise labels)
(Single label)        ┌──────────────────────┐
                      │ 1 1 1 1 1 1 1 1 1 1  │
                      │ 1 0 0 0 0 0 0 0 0 1  │  Legend:
                      │ 1 0 2 2 2 0 0 0 0 1  │  1 = Background
                      │ 1 0 2 2 2 0 0 0 0 1  │  2 = Cat (foreground)
                      │ 1 1 1 1 1 1 1 1 1 1  │  0 = Other
                      └──────────────────────┘
```

### Output of a Segmentation Model

**Classification Output:**
```
Input: 32×32×3 image → Model → Output: 10-dimensional vector (probabilities for 10 classes)
```

**Segmentation Output:**
```
Input: 32×32×3 image → Model → Output: 32×32×C tensor
                                        (where C = number of semantic classes)
                                        Each pixel has a class prediction
```

**Example with 3 semantic classes:**
- Class 0: Background
- Class 1: Object
- Class 2: Text

For each of the 32×32 = 1,024 pixels, the model outputs probabilities for all 3 classes:
```
Output shape: (32, 32, 3)
Output[i, j] = [prob_background, prob_object, prob_text]
```

### The U-Net Architecture

U-Net is a popular convolutional network designed specifically for **semantic segmentation**. It's particularly effective for medical image segmentation and other segmentation tasks.

#### Architecture Overview

```
                    ENCODER (Downsampling)          DECODER (Upsampling)
                           
Input (572×572×1)
       ↓
Conv 64 → ReLU
Conv 64 → ReLU
       ↓ MaxPool 2×2
    (286×286)
       ↓
Conv 128 → ReLU
Conv 128 → ReLU
       ↓ MaxPool 2×2
    (143×143)
       ↓
Conv 256 → ReLU
Conv 256 → ReLU
       ↓ MaxPool 2×2
    (71×71)
       ↓
Conv 512 → ReLU
Conv 512 → ReLU        ← Bottleneck (deepest layer)
       ↓
   UpSample 2×2
    (142×142)
       ↓
Concatenate with skip connection
Conv 256 → ReLU
Conv 256 → ReLU
       ↓
   UpSample 2×2
    (284×284)
       ↓
Concatenate with skip connection
Conv 128 → ReLU
Conv 128 → ReLU
       ↓
   UpSample 2×2
    (568×568)
       ↓
Concatenate with skip connection
Conv 64 → ReLU
Conv 64 → ReLU
       ↓
Output: 1×1 Conv → (572×572×num_classes)
```

#### Key Components

1. **Encoder (Left Side - Downsampling)**
   - Convolutional layers with ReLU activation
   - Max pooling layers to reduce spatial dimensions
   - Extracts high-level features
   - Reduces spatial resolution but increases feature channels

2. **Decoder (Right Side - Upsampling)**
   - Transposed convolutions (upsampling) to increase spatial dimensions
   - Gradually recovers spatial information
   - Concatenates with skip connections from encoder

3. **Skip Connections**
   - Connect encoder layers directly to corresponding decoder layers
   - Preserve spatial details from high-resolution encoder features
   - Help the decoder recover fine-grained information

### Role of Upsampling Steps in U-Net

#### Why Upsampling is Crucial

**Problem:** 
The encoder progressively downsamples the image:
- 572×572 → 286×286 → 143×143 → 71×71

This reduces spatial resolution, losing positional information about where features are located.

**Solution - Upsampling:**
The decoder must restore the original spatial dimensions while utilizing learned features.

#### How Upsampling Works

**Transposed Convolution (Deconvolution):**
```
Input: 71×71 feature map
       ↓
Transposed Conv with stride=2
(learnable upsampling)
       ↓
Output: 142×142 feature map
```

#### Progressive Upsampling Process

```
Step 1: 71×71 → UpSample(×2) → 142×142
        (+ skip connection from encoder 142×142 layer)
        ↓
Step 2: 142×142 → UpSample(×2) → 284×284
        (+ skip connection from encoder 284×284 layer)
        ↓
Step 3: 284×284 → UpSample(×2) → 568×568
        (+ skip connection from encoder 568×568 layer)
        ↓
Final: 568×568 → Conv(1×1) → 572×572×num_classes
```

#### Advantages of Upsampling

| Aspect | Benefit |
|--------|---------|
| **Spatial Recovery** | Restores original image dimensions for pixel-wise prediction |
| **Feature Preservation** | Learnable upsampling preserves relevant features |
| **Skip Connections** | Combine low-level details from encoder with high-level semantics |
| **Precise Segmentation** | Enables accurate pixel-level classification |
| **Gradient Flow** | Facilitates backpropagation through multiple scales |

#### Upsampling vs. Simple Resizing

**Simple Resizing (Bilinear):**
- Fast but not learnable
- No feature refinement
- Can produce artifacts

**Learnable Upsampling (Transposed Conv):**
- Learnable parameters
- Can learn optimal feature restoration
- Better segmentation quality

---

## Task 3: Object Detection

### What is Object Detection?

Object detection combines classification and localization:
1. **Classify** what objects are in the image
2. **Localize** where each object is using bounding boxes

### Classification vs. Detection

```
CLASSIFICATION:
Input image → Output: Single class label
Example: "There is a dog"

DETECTION:
Input image → Output: Multiple (class, bounding box) pairs
Example: 
  - Dog at box(x=10, y=20, w=50, h=60)
  - Cat at box(x=80, y=15, w=45, h=55)
  - Bird at box(x=150, y=5, w=30, h=35)
```

### Bounding Box Representation

#### Format: (x, y, w, h)

```
Image: 640×480 pixels

Bounding Box Example for a Dog:
┌─────────────────────────────────────┐ 640 pixels
│                                     │
│  y=50  ┌──────────────┐ w=150      │
│        │              │            │
│        │    DOG       │  h=200     │
│ x=100  │              │            │
│        │              │            │
│        └──────────────┘            │
│                  y+h=250            │
│            x+w=250                  │
│                                     │
│                                     │
└─────────────────────────────────────┘
       480 pixels

Box parameters:
- x = 100 (left edge distance from image left)
- y = 50  (top edge distance from image top)
- w = 150 (width of box)
- h = 200 (height of box)

Box corners:
- Top-left: (100, 50)
- Bottom-right: (250, 250)
```

#### Alternative Representations

**Normalized Coordinates (0-1 range):**
```
If image is 640×480:
- x_norm = 100/640 = 0.156
- y_norm = 50/480 = 0.104
- w_norm = 150/640 = 0.234
- h_norm = 200/480 = 0.417

Output: [0.156, 0.104, 0.234, 0.417]
```

**Corner Coordinates:**
```
[x_min, y_min, x_max, y_max]
= [100, 50, 250, 250]
```

### How CNNs Predict Bounding Boxes

#### Output Structure

Instead of a single classification output, the network outputs:
1. **Class scores** (confidence for each class)
2. **Bounding box coordinates** (x, y, w, h)

**Output per detection:**
```
[class_id, confidence, x, y, w, h]

Example: [2, 0.95, 0.156, 0.104, 0.234, 0.417]
↑       ↑     ↑      ↑      ↑      ↑      ↑
│       │     │      │      │      │      └─ height (normalized)
│       │     │      │      │      └─ width (normalized)
│       │     │      │      └─ y coordinate (normalized)
│       │     │      └─ x coordinate (normalized)
│       │     └─ confidence score (0-1)
│       └─ class ID (2 = dog, for example)
└─ detection
```

#### Common Detection Architectures

**1. YOLO (You Only Look Once)**
```
Input Image (416×416)
       ↓
CNN backbone (feature extraction)
       ↓
Fully connected layers
       ↓
Output: S×S×(B×(4+C))
where:
  S×S = grid cells (e.g., 13×13)
  B = bounding boxes per cell (e.g., 5)
  4 = (x, y, w, h) coordinates
  C = number of classes
```

**2. R-CNN (Region-based CNN)**
```
Input Image
       ↓
Region Proposal (find candidate regions)
       ↓
Extract features for each region
       ↓
Classify and refine bounding boxes
       ↓
Output: Objects with bounding boxes
```

#### Training Objective

The network learns to minimize a **composite loss:**

```
Total Loss = Classification Loss + Localization Loss

Classification Loss = Cross-entropy loss for class prediction
Example: If dog (class 2) is in image, encourage prediction of class 2

Localization Loss = Regression loss for bounding box coordinates
Example: If dog box is [0.156, 0.104, 0.234, 0.417],
         minimize difference from predicted box coordinates
         (e.g., MSE or Huber loss)

Total = α × Classification_Loss + β × Localization_Loss
```

### Multi-Object Detection Example

```
Input Image (640×480):
┌──────────────────────────────────────┐
│                                      │
│  ┌────────┐      ┌──────────────┐   │
│  │  CAT   │      │   DOG        │   │
│  │        │      │              │   │
│  └────────┘      └──────────────┘   │
│                                      │
│              ┌───────┐               │
│              │ BIRD  │               │
│              └───────┘               │
└──────────────────────────────────────┘

Model Output (3 detections):
┌────────────────────────────────────┐
│ Detection 1:                       │
│ - Class: Cat                       │
│ - Confidence: 0.92                 │
│ - Box: [0.05, 0.10, 0.20, 0.30]   │
├────────────────────────────────────┤
│ Detection 2:                       │
│ - Class: Dog                       │
│ - Confidence: 0.88                 │
│ - Box: [0.40, 0.05, 0.50, 0.40]   │
├────────────────────────────────────┤
│ Detection 3:                       │
│ - Class: Bird                      │
│ - Confidence: 0.85                 │
│ - Box: [0.30, 0.50, 0.20, 0.20]   │
└────────────────────────────────────┘
```

### Key Differences: Classification vs. Detection

| Aspect | Classification | Detection |
|--------|----------------|-----------|
| **Output** | Single class label | Multiple boxes + classes |
| **Task** | What is in the image? | What and where? |
| **Loss** | Classification only | Classification + Localization |
| **Resolution** | Image-level prediction | Pixel-level localization |
| **Complexity** | Lower | Higher (dual task) |
| **Use Cases** | Image categorization | Surveillance, autonomous driving, medical imaging |

### Detection Metrics

**IoU (Intersection over Union):**
```
IoU = (Area of Intersection) / (Area of Union)

Predicted Box:  ┌────────┐
                │██████  │
True Box:       │  ┌────────┐
                │  │██████  │
                └──┴────────┘

IoU = (intersection area) / (union area)

Good detection: IoU > 0.5
Excellent detection: IoU > 0.75
```

**mAP (mean Average Precision):**
- Averages precision across all object classes
- Considers IoU threshold (typically 0.5)
- Standard metric for comparing detection models

---

## Summary: Three Vision Tasks

| Task | Input | Output | Use Case |
|------|-------|--------|----------|
| **Classification** | Image | Class label | Image categorization |
| **Segmentation** | Image | Pixel-wise labels | Medical imaging, scene understanding |
| **Detection** | Image | Boxes + classes | Object localization, tracking |

### Architectural Progression

```
Basic CNN
   ↓
Classification (predict class)
   ↓
+ Segmentation branch (predict per-pixel class)
   ↓
+ Localization branch (predict bounding boxes)
   ↓
Full Detection System
```

---

## Conclusion

These three tasks represent the core applications of CNNs in computer vision:

1. **Classification:** Answers "What is it?"
2. **Segmentation:** Answers "Where is it?" (pixel-level)
3. **Detection:** Answers "What is it and where?" (object-level)

Each builds upon convolutional feature extraction but differs in:
- Output structure (single label, pixel map, or object list)
- Loss function (classification or localization)
- Model architecture (encoder-decoder for segmentation, dual-branch for detection)

Understanding these distinctions is crucial for selecting and designing appropriate models for specific computer vision applications.
