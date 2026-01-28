"""
TP4 - Part 2: U-Net Semantic Segmentation Implementation
Medical image segmentation with custom metrics (Dice, IoU) and MLflow tracking
"""

import tensorflow as tf
from tensorflow import keras
from keras import backend as K
import mlflow
import mlflow.keras
import numpy as np


# ============================================================================
# Part 2 - Exercise 2: Segmentation-Specific Metrics
# ============================================================================

def dice_coeff(y_true, y_pred, smooth=1.0):
    """
    Dice Similarity Coefficient (F1-Score for segmentation)
    Formula: 2 * |A ∩ B| / (|A| + |B|)
    """
    # Flatten the tensors for calculation
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    
    # Calculate intersection
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    
    # Dice formula: 2*intersection / (sum_true + sum_pred)
    dice = (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    
    return dice


def dice_loss(y_true, y_pred):
    """
    Dice loss function (1 - Dice coefficient)
    Better for imbalanced segmentation tasks
    """
    return 1.0 - dice_coeff(y_true, y_pred)


def iou_metric(y_true, y_pred, smooth=1.0):
    """
    Intersection over Union (IoU / Jaccard Index)
    Formula: |A ∩ B| / |A ∪ B|
    """
    intersection = tf.reduce_sum(tf.abs(y_true * y_pred), axis=-1)
    union = tf.reduce_sum(y_true, axis=-1) + tf.reduce_sum(y_pred, axis=-1) - intersection
    
    return tf.reduce_mean((intersection + smooth) / (union + smooth), axis=-1)


def combined_bce_dice_loss(y_true, y_pred):
    """
    Combined Binary Cross-Entropy + Dice Loss
    Balances pixel-wise calibration (BCE) with overlap optimization (Dice)
    """
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice


# ============================================================================
# Part 2 - Exercise 1: U-Net Architecture Implementation
# ============================================================================

def conv_block(input_tensor, num_filters):
    """
    Core convolutional block: Conv2D → BatchNorm → ReLU (×2)
    """
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    
    return x


def build_unet(input_shape=(128, 128, 1)):
    """
    Complete U-Net architecture with encoder-decoder structure and skip connections
    
    Architecture:
    - Encoder: 4 levels with doubling filters (32→64→128→256)
    - Bridge: Bottleneck at 256 filters
    - Decoder: 3 levels with skip connections (128→64→32)
    - Output: Single channel sigmoid for binary segmentation
    """
    inputs = keras.Input(input_shape)
    
    # ========== ENCODER PATH (Contracting) ==========
    # Level 1: 32 filters
    c1 = conv_block(inputs, 32)
    p1 = keras.layers.MaxPooling2D((2, 2))(c1)
    
    # Level 2: 64 filters
    c2 = conv_block(p1, 64)
    p2 = keras.layers.MaxPooling2D((2, 2))(c2)
    
    # Level 3: 128 filters
    c3 = conv_block(p2, 128)
    p3 = keras.layers.MaxPooling2D((2, 2))(c3)
    
    # ========== BRIDGE / BOTTLENECK ==========
    # 256 filters at the deepest level
    b = conv_block(p3, 256)
    
    # ========== DECODER PATH (Expansive) ==========
    # Level 1: Upsample to 128 filters + skip connection from c3
    u1 = keras.layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(b)
    u1 = keras.layers.Concatenate()([u1, c3])  # Skip connection
    d1 = conv_block(u1, 128)
    
    # Level 2: Upsample to 64 filters + skip connection from c2
    u2 = keras.layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(d1)
    u2 = keras.layers.Concatenate()([u2, c2])  # Skip connection
    d2 = conv_block(u2, 64)
    
    # Level 3: Upsample to 32 filters + skip connection from c1
    u3 = keras.layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(d2)
    u3 = keras.layers.Concatenate()([u3, c1])  # Skip connection
    d3 = conv_block(u3, 32)
    
    # ========== OUTPUT LAYER ==========
    # 1 filter for binary segmentation with sigmoid activation
    outputs = keras.layers.Conv2D(1, (1, 1), activation='sigmoid')(d3)
    
    return keras.Model(inputs=[inputs], outputs=[outputs])


# ============================================================================
# MLflow Integration & Training
# ============================================================================

class MLflowMetricsCallback(keras.callbacks.Callback):
    """Custom callback to log metrics to MLflow at each epoch"""
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            # Log all metrics from training
            for metric_name, metric_value in logs.items():
                mlflow.log_metric(metric_name, metric_value, step=epoch)


def train_unet_with_mlflow(X_train, Y_train, X_val, Y_val, 
                           input_shape=(128, 128, 1),
                           epochs=50, batch_size=16,
                           optimizer='adam', learning_rate=1e-3,
                           loss_function='combined_bce_dice',
                           experiment_name="Medical_Segmentation_UNet"):
    """
    Complete training pipeline with MLflow tracking
    
    Args:
        X_train, Y_train: Training data (images and masks)
        X_val, Y_val: Validation data
        input_shape: Input image dimensions
        epochs: Number of training epochs
        batch_size: Batch size for training
        optimizer: Optimizer name
        learning_rate: Learning rate
        loss_function: Loss function choice ('dice', 'bce', 'combined_bce_dice')
        experiment_name: MLflow experiment name
    """
    
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Define run name following naming convention
    run_name = f"unet-4x32_decTconv_opt-{optimizer}-lr{learning_rate}_loss-{loss_function}_seed-42"
    
    with mlflow.start_run(run_name=run_name):
        
        # Log hyperparameters
        mlflow.log_param("architecture", "U-Net")
        mlflow.log_param("input_shape", input_shape)
        mlflow.log_param("optimizer", optimizer)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("loss_function", loss_function)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("encoder_blocks", 4)
        mlflow.log_param("initial_filters", 32)
        
        # Build model
        model = build_unet(input_shape=input_shape)
        
        # Log model architecture
        model_json = model.to_json()
        mlflow.log_dict({"model_config": model_json}, "artifacts/model_architecture.json")
        
        # Select loss function
        if loss_function == 'dice':
            loss = dice_loss
        elif loss_function == 'bce':
            loss = 'binary_crossentropy'
        elif loss_function == 'combined_bce_dice':
            loss = combined_bce_dice_loss
        else:
            raise ValueError(f"Unknown loss function: {loss_function}")
        
        # Compile model with custom metrics
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        model.compile(
            optimizer=opt,
            loss=loss,
            metrics=[dice_coeff, iou_metric, 'binary_accuracy']
        )
        
        # Print model summary
        print("\n" + "="*60)
        print("U-Net Model Summary")
        print("="*60)
        model.summary()
        
        # Callbacks
        callbacks = [
            MLflowMetricsCallback(),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        print("\n" + "="*60)
        print("Starting Training...")
        print("="*60)
        
        history = model.fit(
            X_train, Y_train,
            validation_data=(X_val, Y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Log best metrics
        best_epoch = np.argmin(history.history['val_loss'])
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("best_val_loss", history.history['val_loss'][best_epoch])
        mlflow.log_metric("best_val_dice", history.history['val_dice_coeff'][best_epoch])
        mlflow.log_metric("best_val_iou", history.history['val_iou_metric'][best_epoch])
        
        # Log model
        mlflow.keras.log_model(model, "model")
        
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best Epoch: {best_epoch}")
        print(f"Best Val Loss: {history.history['val_loss'][best_epoch]:.4f}")
        print(f"Best Val Dice: {history.history['val_dice_coeff'][best_epoch]:.4f}")
        print(f"Best Val IoU: {history.history['val_iou_metric'][best_epoch]:.4f}")
        print("="*60)
        
        return model, history


# ============================================================================
# Example Usage & Data Generation
# ============================================================================

def generate_dummy_medical_data(n_samples=100, img_size=128):
    """
    Generate synthetic medical segmentation data for testing
    Creates circular masks with some noise to simulate cell/organ segmentation
    """
    X = np.zeros((n_samples, img_size, img_size, 1), dtype=np.float32)
    Y = np.zeros((n_samples, img_size, img_size, 1), dtype=np.float32)
    
    for i in range(n_samples):
        # Random circle parameters
        center_x = np.random.randint(img_size // 4, 3 * img_size // 4)
        center_y = np.random.randint(img_size // 4, 3 * img_size // 4)
        radius = np.random.randint(img_size // 8, img_size // 4)
        
        # Create coordinate grids
        y_coords, x_coords = np.ogrid[:img_size, :img_size]
        
        # Create circular mask
        mask = ((x_coords - center_x)**2 + (y_coords - center_y)**2 <= radius**2).astype(np.float32)
        
        # Generate image with noise
        img = mask * 0.8 + np.random.randn(img_size, img_size) * 0.1
        img = np.clip(img, 0, 1)
        
        X[i, :, :, 0] = img
        Y[i, :, :, 0] = mask
    
    return X, Y


# ============================================================================
# Part 3 - Exercise 3: Conv3D Block and Engineering Discipline
# ============================================================================

def simple_conv3d_block(input_shape=(32, 32, 32, 1)):
    """
    Simple Conv3D block for volumetric data demonstration
    
    Args:
        input_shape: 4D shape (D, H, W, C) for depth, height, width, channels
    
    Returns:
        keras.Model: Simple 3D CNN for classification/regression
    """
    # Simple block for demonstration: D x H x W x C
    inputs = keras.Input(input_shape)
    
    # First Conv3D layer: 16 filters, 3×3×3 kernel
    x = keras.layers.Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool3D((2, 2, 2))(x)
    
    # Second Conv3D block: 32 filters and another MaxPool3D
    x = keras.layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool3D((2, 2, 2))(x)
    
    # Third Conv3D block: 64 filters for richer representations
    x = keras.layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool3D((2, 2, 2))(x)
    
    # Flatten and classify
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dropout(0.5)(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    outputs = keras.layers.Dense(1, activation='sigmoid')(x)  # Binary classification
    
    return keras.Model(inputs, outputs)


def generate_dummy_3d_data(n_samples=50, volume_size=32):
    """
    Generate synthetic 3D volumetric data for testing Conv3D
    Creates spherical structures to simulate medical volumes
    """
    X = np.zeros((n_samples, volume_size, volume_size, volume_size, 1), dtype=np.float32)
    Y = np.zeros((n_samples, 1), dtype=np.float32)
    
    for i in range(n_samples):
        # Random sphere parameters
        center_d = np.random.randint(volume_size // 4, 3 * volume_size // 4)
        center_h = np.random.randint(volume_size // 4, 3 * volume_size // 4)
        center_w = np.random.randint(volume_size // 4, 3 * volume_size // 4)
        radius = np.random.randint(volume_size // 8, volume_size // 4)
        
        # Create coordinate grids
        d_coords, h_coords, w_coords = np.ogrid[:volume_size, :volume_size, :volume_size]
        
        # Create spherical mask
        distance = np.sqrt((d_coords - center_d)**2 + 
                          (h_coords - center_h)**2 + 
                          (w_coords - center_w)**2)
        sphere = (distance <= radius).astype(np.float32)
        
        # Add noise and normalize
        volume = sphere * 0.8 + np.random.randn(volume_size, volume_size, volume_size) * 0.1
        volume = np.clip(volume, 0, 1)
        
        X[i, :, :, :, 0] = volume
        Y[i, 0] = 1.0 if radius > volume_size // 6 else 0.0  # Binary label based on size
    
    return X, Y


def train_conv3d_with_mlflow(X_train, Y_train, X_val, Y_val,
                              input_shape=(32, 32, 32, 1),
                              epochs=20, batch_size=4,
                              optimizer='adam', learning_rate=1e-3,
                              experiment_name="3D_Volumetric_Analysis"):
    """
    Complete Conv3D training pipeline with MLflow tracking
    
    Args:
        X_train, Y_train: Training 3D volumes and labels
        X_val, Y_val: Validation data
        input_shape: 4D input shape (D, H, W, C)
        epochs: Number of training epochs
        batch_size: Batch size (typically small for 3D data)
        optimizer: Optimizer name
        learning_rate: Learning rate
        experiment_name: MLflow experiment name
    """
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_name="Conv3D_Baseline"):
        # Build model
        model_3d = simple_conv3d_block(input_shape)
        
        # Log Architecture (Engineering Practice)
        model_config = model_3d.to_json()
        mlflow.log_dict({"model_config": model_config}, "artifacts/model_architecture.json")
        
        # Log Hyperparameters
        mlflow.log_param("architecture", "Conv3D_Baseline")
        mlflow.log_param("input_shape", input_shape)
        mlflow.log_param("optimizer", optimizer)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("filters_start", 16)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("num_conv3d_blocks", 3)
        
        # Compile model
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        model_3d.compile(
            optimizer=opt,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Print model summary
        print("\n" + "="*60)
        print("Conv3D Model Summary")
        print("="*60)
        model_3d.summary()
        
        # Callbacks
        class MLflow3DCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if logs is not None:
                    for metric_name, metric_value in logs.items():
                        mlflow.log_metric(metric_name, metric_value, step=epoch)
        
        callbacks = [
            MLflow3DCallback(),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        # Train model
        print("\n" + "="*60)
        print("Starting Conv3D Training...")
        print("="*60)
        
        history = model_3d.fit(
            X_train, Y_train,
            validation_data=(X_val, Y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Log final metrics
        final_val_loss = history.history['val_loss'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        
        mlflow.log_metric("final_val_loss", final_val_loss)
        mlflow.log_metric("final_val_accuracy", final_val_acc)
        
        # Log model
        mlflow.keras.log_model(model_3d, "model")
        
        print("\n" + "="*60)
        print("Conv3D Training Complete!")
        print(f"Final Val Loss: {final_val_loss:.4f}")
        print(f"Final Val Accuracy: {final_val_acc:.4f}")
        print("="*60)
        print("MLflow tracking complete for 3D block experiment.")
        
        return model_3d, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TP4 - Medical Segmentation & 3D Convolutions')
    parser.add_argument('--mode', type=str, default='unet', choices=['unet', 'conv3d', 'both'],
                        help='Training mode: unet (2D segmentation), conv3d (3D volumetric), or both')
    args = parser.parse_args()
    
    if args.mode in ['unet', 'both']:
        print("="*60)
        print("TP4 - Part 2: U-Net Semantic Segmentation")
        print("="*60)
        
        # Generate synthetic 2D data
        print("\nGenerating synthetic medical data...")
        X_train, Y_train = generate_dummy_medical_data(n_samples=200, img_size=128)
        X_val, Y_val = generate_dummy_medical_data(n_samples=50, img_size=128)
        
        print(f"Training data shape: X={X_train.shape}, Y={Y_train.shape}")
        print(f"Validation data shape: X={X_val.shape}, Y={Y_val.shape}")
        
        # Train U-Net model with MLflow tracking
        model, history = train_unet_with_mlflow(
            X_train, Y_train,
            X_val, Y_val,
            input_shape=(128, 128, 1),
            epochs=30,
            batch_size=16,
            optimizer='adam',
            learning_rate=1e-3,
            loss_function='combined_bce_dice',
            experiment_name="Medical_Segmentation_UNet"
        )
        
        print("\n✓ U-Net training pipeline complete!")
        print("✓ Check MLflow UI for experiment tracking")
    
    if args.mode in ['conv3d', 'both']:
        print("\n" + "="*60)
        print("TP4 - Part 3: Conv3D for Volumetric Data")
        print("="*60)
        
        # Generate synthetic 3D volumetric data
        print("\nGenerating synthetic 3D volumetric data...")
        X_train_3d, Y_train_3d = generate_dummy_3d_data(n_samples=100, volume_size=32)
        X_val_3d, Y_val_3d = generate_dummy_3d_data(n_samples=20, volume_size=32)
        
        print(f"3D Training data shape: X={X_train_3d.shape}, Y={Y_train_3d.shape}")
        print(f"3D Validation data shape: X={X_val_3d.shape}, Y={Y_val_3d.shape}")
        
        # Train Conv3D model with MLflow tracking
        model_3d, history_3d = train_conv3d_with_mlflow(
            X_train_3d, Y_train_3d,
            X_val_3d, Y_val_3d,
            input_shape=(32, 32, 32, 1),
            epochs=20,
            batch_size=4,
            optimizer='adam',
            learning_rate=1e-3,
            experiment_name="3D_Volumetric_Analysis"
        )
        
        print("\n✓ Conv3D training pipeline complete!")
        print("✓ Check MLflow UI for 3D experiment tracking")
