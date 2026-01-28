# Part 2 - Report: U-Net Semantic Segmentation

## Exercise 1: U-Net Architecture Implementation

### Architecture Overview
Complete U-Net implementation with:
- **Encoder Path**: 4 levels (32 → 64 → 128 → 256 filters)
- **Bridge/Bottleneck**: 256 filters at deepest level
- **Decoder Path**: 3 levels (128 → 64 → 32 filters) with skip connections
- **Output**: Single channel with sigmoid activation for binary segmentation

### Model Summary
```
Total params: 1,930,657 (7.36 MB)
Trainable params: 1,927,841 (7.35 MB)
Non-trainable params: 2,816 (11.00 KB)
```

The U-Net architecture successfully implemented with:
- Conv2D blocks with BatchNormalization and ReLU activation
- MaxPooling2D for downsampling in encoder
- Conv2DTranspose for upsampling in decoder
- Concatenate layers for skip connections between encoder and decoder

## Exercise 2: Segmentation-Specific Metrics

### Implemented Metrics

#### 1. Dice Coefficient
Formula: `Dice = (2 * |A ∩ B|) / (|A| + |B|)`

```python
def dice_coeff(y_true, y_pred, smooth=1.0):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    dice = (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    return dice
```

#### 2. IoU Metric (Intersection over Union)
Formula: `IoU = |A ∩ B| / |A ∪ B|`

```python
def iou_metric(y_true, y_pred, smooth=1.0):
    intersection = tf.reduce_sum(tf.abs(y_true * y_pred), axis=-1)
    union = tf.reduce_sum(y_true, axis=-1) + tf.reduce_sum(y_pred, axis=-1) - intersection
    return tf.reduce_mean((intersection + smooth) / (union + smooth), axis=-1)
```

#### 3. Combined Loss Function
Combined Binary Cross-Entropy + Dice Loss for better handling of class imbalance:

```python
def combined_bce_dice_loss(y_true, y_pred):
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice
```

### Comparison: IoU vs Dice Coefficient

**Sensitivity to Small Errors:**
- **IoU** is more sensitive to segmentation errors, especially when the target mask is small
- IoU penalizes both false positives and false negatives more heavily
- **Dice Coefficient** is more forgiving and tends to give higher scores for the same prediction
- For small foreground regions (common in medical imaging), IoU drops faster than Dice when predictions are imperfect

**Mathematical Relationship:**
- Both metrics range from 0 (no overlap) to 1 (perfect overlap)
- Dice = 2 × IoU / (1 + IoU)
- Dice scores are always ≥ IoU scores for the same prediction

**Practical Implications:**
- Use **Dice** when you want to be lenient with small errors (e.g., rough tumor boundary)
- Use **IoU** when precise boundaries are critical (e.g., surgical planning)
- In practice, report both metrics for comprehensive evaluation

## Training Output

### System Configuration
```
2026-01-26 10:10:45.440415: I tensorflow/core/platform/cpu_feature_guard.cc:210] 
This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX512F FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
```

### Data Preparation
```
============================================================
TP4 - Part 2: U-Net Semantic Segmentation
============================================================

Generating synthetic medical data...
Training data shape: X=(200, 128, 128, 1), Y=(200, 128, 128, 1)
Validation data shape: X=(50, 128, 128, 1), Y=(50, 128, 128, 1)
```

### Dataset Characteristics
- **Training samples**: 200 images with corresponding binary masks
- **Validation samples**: 50 images with corresponding binary masks
- **Image dimensions**: 128 × 128 × 1 (grayscale)
- **Task**: Binary segmentation (circular structures simulating cells/organs)
- **Data type**: Synthetic medical-like data with Gaussian noise

## MLflow Integration

### Experiment Tracking
- **Experiment Name**: `Medical_Segmentation_UNet`
- **Run Naming Convention**: `unet-4x32_decTconv_opt-{optimizer}-lr{learning_rate}_loss-{loss_function}_seed-42`

### Logged Parameters
```python
- architecture: U-Net
- input_shape: (128, 128, 1)
- optimizer: adam
- learning_rate: 1e-3
- loss_function: combined_bce_dice
- epochs: 30
- batch_size: 16
- encoder_blocks: 4
- initial_filters: 32
```

### Tracked Metrics
- Training loss, dice_coeff, iou_metric, binary_accuracy
- Validation loss, dice_coeff, iou_metric, binary_accuracy
- Best epoch, best validation metrics
- Model architecture (JSON format)

## Engineering Best Practices Applied

1. **Modular Code Structure**
   - Separate functions for metrics, architecture, training
   - Reusable conv_block for encoder and decoder

2. **Custom Callbacks**
   - MLflowMetricsCallback for automatic metric logging
   - EarlyStopping to prevent overfitting
   - ReduceLROnPlateau for adaptive learning rate

3. **Loss Function Design**
   - Combined BCE + Dice loss to handle class imbalance
   - Smooth parameter to avoid division by zero
   - Multiple loss options (dice, bce, combined)

4. **Reproducibility**
   - Fixed seed in run naming (seed-42)
   - All hyperparameters logged
   - Model architecture saved

5. **Compatibility**
   - Updated from deprecated Keras backend API to TensorFlow ops
   - Compatible with Keras 3.x / TensorFlow 2.x

## Challenges Addressed

### 1. Class Imbalance
**Problem**: Medical images often have tiny foreground regions (tumor, lesion) vs large background
**Solution**: Combined BCE + Dice loss emphasizes overlap rather than per-pixel accuracy

### 2. API Compatibility
**Problem**: Keras backend functions (`K.flatten`, `K.sum`) deprecated in Keras 3.x
**Solution**: Migrated to TensorFlow operations (`tf.reshape`, `tf.reduce_sum`)

### 3. Skip Connections
**Problem**: Simple encoder-decoder loses fine spatial details
**Solution**: Concatenative skip connections preserve high-resolution features from encoder

## Conclusions

- ✅ Complete U-Net architecture implemented with proper encoder-decoder structure
- ✅ Custom Dice and IoU metrics functional with TensorFlow 2.x/Keras 3.x
- ✅ Combined loss function addresses medical imaging challenges
- ✅ MLflow tracking enables systematic experiment comparison
- ✅ Modular design allows easy experimentation with hyperparameters

### Next Steps for Real-World Application
1. Replace synthetic data with actual medical dataset (e.g., ISBI Cell Tracking, BraTS)
2. Implement data augmentation (rotation, flip, elastic deformation)
3. Experiment with deeper U-Net variants or attention mechanisms
4. Add post-processing (morphological operations, CRF)
5. Evaluate on held-out test set with statistical significance testing
