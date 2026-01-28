import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# PART 1: Mastering Basic Attention
# Exercise 1: Implementing a Basic Attention Layer
# ============================================================================

class SimpleAttention(layers.Layer):
    """
    Custom Attention Layer that implements Scaled Dot-Product Attention.
    
    This layer computes attention weights over a sequence and returns
    a context vector weighted by these attention weights.
    """
    
    def __init__(self, **kwargs):
        super(SimpleAttention, self).__init__(**kwargs)
    
    def build(self, input_shape):
        # input_shape is (batch_size, seq_len, hidden_dim)
        # Create weight matrix for score calculation
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="normal"
        )
        # Create bias for score calculation
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros"
        )
        super(SimpleAttention, self).build(input_shape)
    
    def call(self, x):
        """
        Compute attention weights and context vector.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_dim)
        
        Returns:
            context_vector: Weighted sum of input sequence
            alignment_weights: Attention weights for each position
        """
        # Step 1: Compute score for each position (score = tanh(x @ W + b))
        # x shape: (batch_size, seq_len, hidden_dim)
        # x @ W shape: (batch_size, seq_len, 1)
        scores = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        # scores shape: (batch_size, seq_len, 1)
        
        # Step 2: Apply softmax to get alignment weights
        # Squeeze the last dimension before softmax
        scores = tf.squeeze(scores, axis=-1)  # (batch_size, seq_len)
        alignment_weights = tf.nn.softmax(scores, axis=-1)  # (batch_size, seq_len)
        
        # Step 3: Compute context vector (weighted sum of x)
        # Expand alignment_weights for broadcasting
        alignment_weights_expanded = tf.expand_dims(alignment_weights, axis=-1)  # (batch_size, seq_len, 1)
        # Multiply each position by its attention weight and sum
        context_vector = tf.reduce_sum(x * alignment_weights_expanded, axis=1)  # (batch_size, hidden_dim)
        
        return context_vector, alignment_weights


def build_model(input_length, hidden_dim, output_dim):
    """
    Build a complete model: Input -> GRU(return_sequences=True) -> SimpleAttention -> Dense
    """
    inputs = layers.Input(shape=(input_length, 1))  # (batch_size, seq_len, 1)
    gru_out = layers.GRU(hidden_dim, return_sequences=True)(inputs)  # (batch_size, seq_len, hidden_dim)
    context, _ = SimpleAttention()(gru_out)  # Use only context for prediction
    outputs = layers.Dense(output_dim, activation='linear')(context)  # (batch_size, output_dim)

    model = keras.Model(inputs=inputs, outputs=outputs)
    return model


def generate_synthetic_data(num_samples=100, seq_length=50):
    """
    Generate synthetic time series data for testing.
    Simple sine wave with some noise.
    """
    X = []
    y = []
    
    for _ in range(num_samples):
        t = np.linspace(0, 4 * np.pi, seq_length)
        # Generate sine wave with random frequency and phase
        freq = np.random.uniform(0.5, 2.0)
        phase = np.random.uniform(0, 2 * np.pi)
        signal = np.sin(freq * t + phase) + np.random.normal(0, 0.1, seq_length)
        
        X.append(signal)
        # Target: next value in sequence
        y.append(signal[-1] + 0.1)
    
    return np.array(X, dtype=np.float32).reshape(-1, seq_length, 1), np.array(y, dtype=np.float32).reshape(-1, 1)


if __name__ == "__main__":
    print("=" * 80)
    print("PART 1: EXERCISE 1 - SimpleAttention Layer Implementation")
    print("=" * 80)
    
    # Hyperparameters
    SEQ_LENGTH = 50
    HIDDEN_DIM = 32
    OUTPUT_DIM = 1
    BATCH_SIZE = 32
    EPOCHS = 10
    
    print(f"\nHyperparameters:")
    print(f"  - Sequence Length: {SEQ_LENGTH}")
    print(f"  - GRU Hidden Dimension: {HIDDEN_DIM}")
    print(f"  - Output Dimension: {OUTPUT_DIM}")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - Epochs: {EPOCHS}")
    
    # Generate synthetic data
    print(f"\nGenerating synthetic data...")
    X_train, y_train = generate_synthetic_data(num_samples=100, seq_length=SEQ_LENGTH)
    X_test, y_test = generate_synthetic_data(num_samples=20, seq_length=SEQ_LENGTH)
    print(f"  - Train set shape: X={X_train.shape}, y={y_train.shape}")
    print(f"  - Test set shape: X={X_test.shape}, y={y_test.shape}")
    
    # Build model
    print(f"\nBuilding model...")
    model = build_model(SEQ_LENGTH, HIDDEN_DIM, OUTPUT_DIM)
    model.summary()
    
    # Compile model
    print(f"\nCompiling model...")
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    # Train model
    print(f"\nTraining model for {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.2,
        verbose=1
    )
    
    # Evaluate model
    print(f"\nEvaluating on test set...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"  - Test Loss (MSE): {test_loss:.6f}")
    print(f"  - Test MAE: {test_mae:.6f}")
    
    # Test attention visualization
    print(f"\nVisualizing attention weights...")
    # Create a test sample
    sample_idx = 0
    sample_input = X_test[sample_idx:sample_idx+1]  # Shape: (1, SEQ_LENGTH, 1)
    
    # Get context vector and attention weights using the trained layers in eager mode
    intermediate_model = keras.Model(
        inputs=model.input,
        outputs=model.layers[1](model.input)  # GRU output
    )

    gru_output = intermediate_model.predict(sample_input, verbose=0)
    context, attention_weights = model.layers[2](gru_output)
    
    print(f"  - Sample input shape: {sample_input.shape}")
    print(f"  - GRU output shape: {gru_output.shape}")
    print(f"  - Context vector shape: {context.shape}")
    print(f"  - Attention weights shape: {attention_weights.shape}")
    print(f"  - Attention weights (first 10): {attention_weights[0, :10].numpy()}")
    print(f"  - Sum of attention weights: {tf.reduce_sum(attention_weights).numpy():.6f} (should be ~1.0)")
    
    # Plot training history
    print(f"\nPlotting training history...")
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Model Loss Over Time')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Model MAE Over Time')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('part1_training_history.png', dpi=100)
    print(f"  - Saved: part1_training_history.png")
    
    # Plot attention weights
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.bar(range(SEQ_LENGTH), attention_weights[0].numpy())
    plt.xlabel('Sequence Position')
    plt.ylabel('Attention Weight')
    plt.title('Attention Weights Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(sample_input[0].flatten(), label='Input Signal', marker='o', markersize=3)
    plt.xlabel('Sequence Position')
    plt.ylabel('Value')
    plt.title('Input Signal')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('part1_attention_analysis.png', dpi=100)
    print(f"  - Saved: part1_attention_analysis.png")
    
    print(f"\n" + "=" * 80)
    print("PART 1: EXERCISE 1 - COMPLETED")
    print("=" * 80)
