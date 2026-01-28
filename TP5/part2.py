import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import math

try:
    import mlflow
except ImportError:  # noqa: W0702
    mlflow = None

# ============================================================================
# PART 2: Sequence-to-Sequence with Cross-Attention (Time Series)
# ============================================================================


class CrossAttention(layers.Layer):
    """Additive cross-attention: query from decoder, keys/values from encoder."""

    def __init__(self, attn_dim, **kwargs):
        super().__init__(**kwargs)
        self.attn_dim = attn_dim

    def build(self, input_shape):
        # input_shape = [(batch, enc_len, enc_dim), (batch, dec_dim)]
        enc_dim = input_shape[0][-1]
        dec_dim = input_shape[1][-1]
        self.W_enc = self.add_weight(name="W_enc", shape=(enc_dim, self.attn_dim), initializer="glorot_uniform")
        self.W_dec = self.add_weight(name="W_dec", shape=(dec_dim, self.attn_dim), initializer="glorot_uniform")
        self.v = self.add_weight(name="v", shape=(self.attn_dim, 1), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.attn_dim,), initializer="zeros")
        super().build(input_shape)

    def call(self, inputs):
        enc_outputs, dec_query = inputs  # enc: (B, T, enc_dim), dec_query: (B, dec_dim)
        # score_t = v^T tanh(W_enc h_t + W_dec s)
        enc_proj = tf.tensordot(enc_outputs, self.W_enc, axes=1)  # (B, T, attn_dim)
        dec_proj = tf.expand_dims(tf.matmul(dec_query, self.W_dec), axis=1)  # (B, 1, attn_dim)
        score = tf.nn.tanh(enc_proj + dec_proj + self.b)  # (B, T, attn_dim)
        logits = tf.tensordot(score, self.v, axes=1)  # (B, T, 1)
        logits = tf.squeeze(logits, axis=-1)  # (B, T)
        weights = tf.nn.softmax(logits, axis=1)  # (B, T)
        context = tf.reduce_sum(enc_outputs * tf.expand_dims(weights, -1), axis=1)  # (B, enc_dim)
        return context, weights


def build_seq2seq(enc_len=60, dec_len=5, hidden_dim=32, attn_dim=32, output_dim=1):
    """Encoder: BiLSTM. Decoder: LSTM + cross-attention over encoder states."""
    enc_inputs = layers.Input(shape=(enc_len, 1), name="encoder_inputs")
    dec_inputs = layers.Input(shape=(dec_len, 1), name="decoder_inputs")

    enc_bi = layers.Bidirectional(
        layers.LSTM(hidden_dim, return_sequences=True, return_state=True),
        name="encoder_bi_lstm",
    )
    enc_outputs, f_h, f_c, b_h, b_c = enc_bi(enc_inputs)
    enc_state_h = layers.Concatenate()([f_h, b_h])
    enc_state_c = layers.Concatenate()([f_c, b_c])

    dec_lstm = layers.LSTM(2 * hidden_dim, return_sequences=True, return_state=True, name="decoder_lstm")
    dec_outputs, dec_h, dec_c = dec_lstm(dec_inputs, initial_state=[enc_state_h, enc_state_c])
    dec_last = dec_outputs[:, -1, :]  # query

    context, attn_weights = CrossAttention(attn_dim, name="cross_attention")([enc_outputs, dec_last])
    fused = layers.Concatenate()([context, dec_last])
    fused = layers.Dense(64, activation="relu")(fused)
    outputs = layers.Dense(output_dim, activation="linear", name="predictions")(fused)

    model = keras.Model(inputs=[enc_inputs, dec_inputs], outputs=outputs, name="seq2seq_cross_attention")

    # Helper model to inspect attention weights
    attn_model = keras.Model(inputs=[enc_inputs, dec_inputs], outputs=attn_weights)
    return model, attn_model


def generate_series(num_samples=200, enc_len=60, dec_len=5):
    """Synthetic series: sum of sines with slow trend."""
    X_enc = []
    X_dec = []
    y = []
    total_len = enc_len + dec_len
    for _ in range(num_samples):
        t = np.linspace(0, 2 * math.pi, total_len)
        freq1 = np.random.uniform(0.5, 1.2)
        freq2 = np.random.uniform(1.5, 2.5)
        phase1 = np.random.uniform(0, 2 * math.pi)
        phase2 = np.random.uniform(0, 2 * math.pi)
        trend = np.linspace(0, np.random.uniform(0.1, 0.5), total_len)
        signal = 0.6 * np.sin(freq1 * t + phase1) + 0.4 * np.sin(freq2 * t + phase2) + trend
        signal += np.random.normal(0, 0.05, total_len)
        enc_seq = signal[:enc_len]
        dec_seq = np.zeros(dec_len)  # simple start tokens
        target = signal[enc_len]  # next-step forecast
        X_enc.append(enc_seq)
        X_dec.append(dec_seq)
        y.append(target)
    X_enc = np.array(X_enc, dtype=np.float32)[..., None]
    X_dec = np.array(X_dec, dtype=np.float32)[..., None]
    y = np.array(y, dtype=np.float32)[..., None]
    return X_enc, X_dec, y


def compute_attention_span(weights, threshold=0.01):
    """Return farthest position with weight above threshold."""
    weights_np = np.array(weights).reshape(-1)
    idx = np.where(weights_np > threshold)[0]
    if len(idx) == 0:
        return 0
    return int(idx.max()) + 1  # span length in positions


if __name__ == "__main__":
    print("=" * 80)
    print("PART 2: EXERCISE 2 - Seq2Seq with Cross-Attention")
    print("=" * 80)

    # Hyperparameters
    ENC_LEN = 60
    DEC_LEN = 5
    HIDDEN_DIM = 32
    ATT_DIM = 32
    OUTPUT_DIM = 1
    BATCH_SIZE = 32
    EPOCHS = 8

    print("\nHyperparameters:")
    for k, v in {
        "Encoder length": ENC_LEN,
        "Decoder length": DEC_LEN,
        "Hidden dim": HIDDEN_DIM,
        "Attention dim": ATT_DIM,
        "Batch size": BATCH_SIZE,
        "Epochs": EPOCHS,
    }.items():
        print(f"  - {k}: {v}")

    print("\nGenerating synthetic dataset...")
    X_enc, X_dec, y = generate_series(num_samples=240, enc_len=ENC_LEN, dec_len=DEC_LEN)
    split = int(0.8 * len(X_enc))
    X_enc_train, X_dec_train, y_train = X_enc[:split], X_dec[:split], y[:split]
    X_enc_val, X_dec_val, y_val = X_enc[split:], X_dec[split:], y[split:]
    print(f"  - Train: enc {X_enc_train.shape}, dec {X_dec_train.shape}, y {y_train.shape}")
    print(f"  - Val:   enc {X_enc_val.shape}, dec {X_dec_val.shape}, y {y_val.shape}")

    print("\nBuilding model...")
    model, attn_model = build_seq2seq(ENC_LEN, DEC_LEN, HIDDEN_DIM, ATT_DIM, OUTPUT_DIM)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.summary()

    mlflow_run = None
    if mlflow is not None:
        mlflow_run = mlflow.start_run(run_name="part2_seq2seq_attention")
        mlflow.log_params(
            {
                "enc_len": ENC_LEN,
                "dec_len": DEC_LEN,
                "hidden_dim": HIDDEN_DIM,
                "att_dim": ATT_DIM,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
            }
        )
    else:
        print("[INFO] mlflow not installed; skipping experiment tracking.")

    print("\nTraining...")
    history = model.fit(
        [X_enc_train, X_dec_train],
        y_train,
        validation_data=([X_enc_val, X_dec_val], y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    val_loss = history.history["val_loss"][-1]
    val_mae = history.history["val_mae"][-1]
    print(f"\nValidation - Loss (MSE): {val_loss:.4f} | MAE: {val_mae:.4f}")

    # Attention span on one validation sample
    sample_enc = X_enc_val[:1]
    sample_dec = X_dec_val[:1]
    attn_weights = attn_model.predict([sample_enc, sample_dec], verbose=0)
    span = compute_attention_span(attn_weights, threshold=0.01)
    print(f"Attention span (threshold 0.01): {span} positions over encoder length {ENC_LEN}")

    if mlflow_run is not None:
        mlflow.log_metrics({"val_loss": float(val_loss), "val_mae": float(val_mae), "attention_span": span})
        mlflow.end_run()

    print("\n" + "=" * 80)
    print("PART 2: EXERCISE 2 - COMPLETED")
    print("=" * 80)
