import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import math

# ============================================================================
# PART 3: Research Challenge - Improving TAP Architecture
# Hierarchical Temporal Attention with Memory-Augmented Latent Space (HTAM)
# ============================================================================


class TemporalAttentionBlock(layers.Layer):
    """Multi-scale temporal attention for different timescales."""

    def __init__(self, latent_dim, num_scales=3, **kwargs):
        super().__init__(**kwargs)
        self.latent_dim = latent_dim
        self.num_scales = num_scales
        self.attention_heads = []
        for scale in range(num_scales):
            self.attention_heads.append(
                {
                    "W_q": None,
                    "W_k": None,
                    "W_v": None,
                    "scale_factor": 2 ** scale,  # Stride for downsampling
                }
            )

    def build(self, input_shape):
        # input_shape: (batch, time, latent_dim)
        for idx, head in enumerate(self.attention_heads):
            head["W_q"] = self.add_weight(
                name=f"W_q_scale{idx}", 
                shape=(self.latent_dim, self.latent_dim // self.num_scales),
                initializer="glorot_uniform",
            )
            head["W_k"] = self.add_weight(
                name=f"W_k_scale{idx}", 
                shape=(self.latent_dim, self.latent_dim // self.num_scales),
                initializer="glorot_uniform",
            )
            head["W_v"] = self.add_weight(
                name=f"W_v_scale{idx}", 
                shape=(self.latent_dim, self.latent_dim // self.num_scales),
                initializer="glorot_uniform",
            )
        super().build(input_shape)

    def call(self, x):
        """Multi-scale temporal attention."""
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        
        outputs = []
        for i, head in enumerate(self.attention_heads):
            stride = head["scale_factor"]
            # Downsample sequence
            x_down = x[:, ::stride, :]  # (batch, seq_len//stride, latent_dim)
            
            # Project to Q, K, V
            q = tf.matmul(x, head["W_q"])  # (batch, seq_len, latent_dim//num_scales)
            k = tf.matmul(x_down, head["W_k"])  # (batch, seq_len//stride, latent_dim//num_scales)
            v = tf.matmul(x_down, head["W_v"])  # (batch, seq_len//stride, latent_dim//num_scales)
            
            # Scaled dot-product attention
            scale = 1.0 / math.sqrt(self.latent_dim // self.num_scales)
            scores = tf.matmul(q, k, transpose_b=True) * scale  # (batch, seq_len, seq_len//stride)
            weights = tf.nn.softmax(scores, axis=-1)  # (batch, seq_len, seq_len//stride)
            output = tf.matmul(weights, v)  # (batch, seq_len, latent_dim//num_scales)
            outputs.append(output)
        
        # Concatenate multi-scale outputs
        concat_output = tf.concat(outputs, axis=-1)  # (batch, seq_len, latent_dim)
        return concat_output


class MemoryBank(layers.Layer):
    """External memory bank with gated read for stability."""

    def __init__(self, memory_size=20, latent_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.memory_size = memory_size
        self.latent_dim = latent_dim
        self.memory = None
        self.read_head = None
        # Bias init to favor residual (less memory) early in training
        self.gate_dense = layers.Dense(
            latent_dim,
            activation="sigmoid",
            bias_initializer=tf.keras.initializers.Constant(-1.0),
        )

    def build(self, input_shape):
        # Initialize memory (memory_size, latent_dim)
        self.memory = self.add_weight(
            name="memory_bank",
            shape=(self.memory_size, self.latent_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.read_head = self.add_weight(
            name="read_head_weight",
            shape=(self.latent_dim, self.memory_size),
            initializer="glorot_uniform",
        )
        super().build(input_shape)

    def call(self, x, training=None):
        """Read from memory with a learnable gate to stabilize contribution."""
        # x: (batch, latent_dim)
        read_logits = tf.matmul(x, self.read_head)  # (batch, memory_size)
        read_weights = tf.nn.softmax(read_logits, axis=1)  # (batch, memory_size)
        raw_mem = tf.matmul(read_weights, self.memory)  # (batch, latent_dim)

        gate = self.gate_dense(x)  # (batch, latent_dim) in [0,1]
        read_output = gate * raw_mem + (1.0 - gate) * x  # gated residual blend
        return read_output


def build_tap_baseline(seq_len=20, latent_dim=32, num_frames=10):
    """Original TAP-like baseline: simple temporal Conv + Dense."""
    inputs = layers.Input(shape=(seq_len, latent_dim), name="sequence_input")
    
    # Simple temporal convolution
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(x)
    
    # Predict next frames (reshape for video)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation="relu")(x)
    outputs = layers.Dense(num_frames * latent_dim, activation="linear")(x)
    outputs = layers.Reshape((num_frames, latent_dim))(outputs)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="tap_baseline")
    return model


def build_tap_improved(seq_len=20, latent_dim=32, num_frames=10, memory_size=15):
    """Improved TAP with Hierarchical Temporal Attention + Memory Bank."""
    inputs = layers.Input(shape=(seq_len, latent_dim), name="sequence_input")
    
    # Hierarchical Temporal Attention
    x = TemporalAttentionBlock(latent_dim, num_scales=3, name="htam_block")(inputs)
    
    # Temporal refinement
    x = layers.Dense(64, activation="relu")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dense(latent_dim, activation="linear")(x)
    
    # Extract context from entire sequence
    context = layers.GlobalAveragePooling1D()(x)  # (batch, latent_dim)
    
    # Memory-augmented decoding
    memory_output = MemoryBank(memory_size, latent_dim, name="memory_bank")(context)
    
    # Fuse attention output with memory (with mild dropout for regularization)
    fused = layers.Concatenate()([context, memory_output])
    fused = layers.Dense(128, activation="relu")(fused)
    fused = layers.Dropout(0.1)(fused)
    fused = layers.Dense(256, activation="relu")(fused)
    fused = layers.Dropout(0.1)(fused)
    
    # Generate next frames
    outputs = layers.Dense(num_frames * latent_dim, activation="linear")(fused)
    outputs = layers.Reshape((num_frames, latent_dim))(outputs)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="tap_improved_htam")
    return model


def generate_synthetic_video_data(num_sequences=100, seq_len=20, num_frames=10, latent_dim=32):
    """Synthetic temporal data: periodic motion patterns in latent space."""
    X = []
    y = []
    
    for _ in range(num_sequences):
        # Create periodic motion in latent space
        t = np.linspace(0, 4 * math.pi, seq_len)
        freq1 = np.random.uniform(0.5, 1.0)
        freq2 = np.random.uniform(0.5, 1.0)
        
        sequence = np.zeros((seq_len, latent_dim))
        for i in range(latent_dim):
            phase = np.random.uniform(0, 2 * math.pi)
            freq = freq1 if i % 2 == 0 else freq2
            sequence[:, i] = 0.5 * np.sin(freq * t + phase) + 0.3 * np.cos(2 * freq * t + phase)
            sequence[:, i] += np.random.normal(0, 0.05, seq_len)
        
        # Generate next frames (continuation of pattern)
        t_future = np.linspace(4 * math.pi, 4 * math.pi + 2 * math.pi, num_frames)
        future = np.zeros((num_frames, latent_dim))
        for i in range(latent_dim):
            phase = np.random.uniform(0, 2 * math.pi)
            freq = freq1 if i % 2 == 0 else freq2
            future[:, i] = 0.5 * np.sin(freq * t_future + phase) + 0.3 * np.cos(2 * freq * t_future + phase)
            future[:, i] += np.random.normal(0, 0.05, num_frames)
        
        X.append(sequence)
        y.append(future)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y


if __name__ == "__main__":
    print("=" * 80)
    print("PART 3: Research Challenge - TAP Improvement (HTAM)")
    print("=" * 80)
    
    # Hyperparameters
    SEQ_LEN = 20
    LATENT_DIM = 32
    NUM_FRAMES = 10
    MEMORY_SIZE = 15
    BATCH_SIZE = 16
    EPOCHS = 15
    
    print(f"\nHyperparameters:")
    print(f"  - Sequence length: {SEQ_LEN}")
    print(f"  - Latent dimension: {LATENT_DIM}")
    print(f"  - Prediction frames: {NUM_FRAMES}")
    print(f"  - Memory bank size: {MEMORY_SIZE}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Epochs: {EPOCHS}")
    
    # Generate synthetic data
    print(f"\nGenerating synthetic video data...")
    X, y = generate_synthetic_video_data(
        num_sequences=200, seq_len=SEQ_LEN, num_frames=NUM_FRAMES, latent_dim=LATENT_DIM
    )
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    print(f"  - Train: {X_train.shape} -> {y_train.shape}")
    print(f"  - Val:   {X_val.shape} -> {y_val.shape}")
    
    # Build and train baseline
    print(f"\n[1] Training TAP Baseline...")
    model_baseline = build_tap_baseline(SEQ_LEN, LATENT_DIM, NUM_FRAMES)
    model_baseline.compile(optimizer="adam", loss="mse", metrics=["mae"])
    history_baseline = model_baseline.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0
    )
    val_loss_baseline = history_baseline.history["val_loss"][-1]
    val_mae_baseline = history_baseline.history["val_mae"][-1]
    print(f"  - Baseline Val Loss: {val_loss_baseline:.6f} | Val MAE: {val_mae_baseline:.6f}")
    
    # Build and train improved
    print(f"\n[2] Training TAP Improved (HTAM + Memory)...")
    model_improved = build_tap_improved(SEQ_LEN, LATENT_DIM, NUM_FRAMES, MEMORY_SIZE)
    model_improved.compile(optimizer="adam", loss="mse", metrics=["mae"])
    history_improved = model_improved.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0
    )
    val_loss_improved = history_improved.history["val_loss"][-1]
    val_mae_improved = history_improved.history["val_mae"][-1]
    print(f"  - Improved Val Loss: {val_loss_improved:.6f} | Val MAE: {val_mae_improved:.6f}")
    
    # Compute improvement
    improvement_loss = (val_loss_baseline - val_loss_improved) / val_loss_baseline * 100
    improvement_mae = (val_mae_baseline - val_mae_improved) / val_mae_baseline * 100
    print(f"\n[3] Improvement Metrics:")
    print(f"  - Loss reduction: {improvement_loss:.2f}%")
    print(f"  - MAE reduction: {improvement_mae:.2f}%")
    
    # Ablation study: test without memory
    print(f"\n[4] Ablation Study: HTAM without Memory...")
    
    # Build HTAM-only model
    inputs_ablation = layers.Input(shape=(SEQ_LEN, LATENT_DIM))
    x_ablation = TemporalAttentionBlock(LATENT_DIM, num_scales=3)(inputs_ablation)
    x_ablation = layers.Dense(64, activation="relu")(x_ablation)
    x_ablation = layers.GlobalAveragePooling1D()(x_ablation)
    x_ablation = layers.Dense(256, activation="relu")(x_ablation)
    out_ablation = layers.Dense(NUM_FRAMES * LATENT_DIM, activation="linear")(x_ablation)
    out_ablation = layers.Reshape((NUM_FRAMES, LATENT_DIM))(out_ablation)
    model_ablation = keras.Model(inputs=inputs_ablation, outputs=out_ablation, name="htam_only")
    
    model_ablation.compile(optimizer="adam", loss="mse", metrics=["mae"])
    history_ablation = model_ablation.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0
    )
    val_loss_ablation = history_ablation.history["val_loss"][-1]
    val_mae_ablation = history_ablation.history["val_mae"][-1]
    print(f"  - HTAM-only Val Loss: {val_loss_ablation:.6f} | Val MAE: {val_mae_ablation:.6f}")
    print(f"  - Memory contribution (loss): {(val_loss_ablation - val_loss_improved) / val_loss_ablation * 100:.2f}%")
    
    # Plot training curves
    print(f"\n[5] Generating comparison plots...")
    plt.figure(figsize=(14, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(history_baseline.history["loss"], label="Baseline (train)", alpha=0.7)
    plt.plot(history_baseline.history["val_loss"], label="Baseline (val)", linewidth=2)
    plt.plot(history_improved.history["val_loss"], label="Improved (val)", linewidth=2)
    plt.ylabel("Loss (MSE)")
    plt.xlabel("Epoch")
    plt.title("Loss Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(history_baseline.history["val_mae"], label="Baseline", linewidth=2)
    plt.plot(history_improved.history["val_mae"], label="Improved (HTAM+Mem)", linewidth=2)
    plt.plot(history_ablation.history["val_mae"], label="Ablation (HTAM only)", linewidth=2, linestyle="--")
    plt.ylabel("MAE")
    plt.xlabel("Epoch")
    plt.title("MAE Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    models = ["Baseline", "HTAM+Mem", "HTAM only"]
    losses = [val_loss_baseline, val_loss_improved, val_loss_ablation]
    colors = ["#FF6B6B", "#51CF66", "#FFE66D"]
    plt.bar(models, losses, color=colors, alpha=0.8)
    plt.ylabel("Val Loss (MSE)")
    plt.title("Final Performance")
    plt.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    plt.savefig("part3_comparison.png", dpi=100, bbox_inches="tight")
    print(f"  - Saved: part3_comparison.png")
    
    # Model summaries
    print(f"\n[6] Model Summaries:")
    print(f"\nBaseline:")
    model_baseline.summary()
    print(f"\nImproved (HTAM+Memory):")
    model_improved.summary()
    
    print("\n" + "=" * 80)
    print("PART 3: Research Challenge - COMPLETED")
    print("=" * 80)
