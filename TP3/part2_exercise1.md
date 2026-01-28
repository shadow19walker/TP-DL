# Part 2: Exercise 1 - Basic CNN Implementation

## Overview
This exercise implements a basic Convolutional Neural Network (CNN) for CIFAR-10 image classification. The model consists of two convolutional blocks, each followed by max pooling, and two dense layers for classification.

## Model Architecture
```
Input: (32, 32, 3) images

Layer 1: Conv2D(32, 3×3, ReLU) + MaxPooling2D(2×2)
Layer 2: Conv2D(64, 3×3, ReLU) + MaxPooling2D(2×2)
Layer 3: Flatten()
Layer 4: Dense(512, ReLU)
Layer 5: Dense(10, Softmax) - Output layer
```

## Training Configuration
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Batch Size:** 64
- **Epochs:** 10
- **Validation Split:** 10% (5,000 images)
- **Dataset:** CIFAR-10 (50,000 training samples, 10,000 test samples)

## Training Results

| Epoch | Training Accuracy | Training Loss | Validation Accuracy | Validation Loss |
|-------|-------------------|---------------|---------------------|-----------------|
| 1     | 0.3902            | 1.6844        | 0.6142              | 1.1121          |
| 2     | 0.6250            | 1.0589        | 0.6612              | 0.9621          |
| 3     | 0.6932            | 0.8812        | 0.6846              | 0.9160          |
| 4     | 0.7343            | 0.7526        | 0.7102              | 0.8501          |
| 5     | 0.7818            | 0.6256        | 0.7278              | 0.8190          |
| 6     | 0.8238            | 0.5032        | 0.7348              | 0.8196          |
| 7     | 0.8661            | 0.3902        | 0.7214              | 0.9241          |
| 8     | 0.9006            | 0.2934        | 0.7188              | 0.9460          |
| 9     | 0.9342            | 0.2024        | 0.7188              | 1.0404          |
| 10    | 0.9529            | 0.1508        | 0.7086              | 1.1727          |

## Test Set Performance
- **Test Accuracy:** 0.7019 (70.19%)
- **Test Loss:** 1.2425

## Analysis

### Strengths
1. **Good Overall Performance:** The model achieves 70.19% accuracy on the test set, which is reasonable for CIFAR-10 with a simple CNN.
2. **Rapid Learning:** The model shows steep improvement in the first 3 epochs, indicating effective feature extraction by the convolutional layers.
3. **Convergence:** Training loss decreases consistently throughout training, reaching 0.1508 by epoch 10.

### Observations
1. **Overfitting Signs:** Starting from epoch 7, there's a divergence between training and validation performance:
   - Training accuracy continues to increase (90.06% → 95.29%)
   - Validation accuracy plateaus and slightly decreases (0.7348 → 0.7086)
   - Validation loss increases (0.8196 → 1.1727)
   
   This indicates the model is beginning to overfit on the training data.

2. **Validation Stabilization:** After epoch 6, validation metrics show minimal improvement and slight degradation, suggesting that training beyond epoch 6 provides little benefit.

## Recommendations for Improvement

1. **Early Stopping:** Implement early stopping based on validation loss to prevent overfitting (stop around epoch 5-6).
2. **Data Augmentation:** Add random rotations, shifts, and flips to increase training data diversity.
3. **Regularization:** Add Dropout layers after dense layers to reduce overfitting.
4. **Batch Normalization:** Add BatchNormalization layers to stabilize training and improve generalization.
5. **Model Complexity:** Experiment with different architectures (deeper networks, different filter sizes).

## Conclusion
The basic CNN successfully classifies CIFAR-10 images with 70.19% accuracy. While the model shows signs of overfitting toward the end of training, this is a solid baseline for the dataset. Future exercises will explore residual networks and advanced techniques to improve performance.
