"""
Wrist ICU — LSTM Model
Temporal biosignal analysis for early health deterioration detection.
Trained on MIMIC-IV ICU data and exported to Core ML for on-device inference.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler
import coremltools as ct


SEQUENCE_LENGTH = 60    # 5 minutes at 1 sample/5s
N_FEATURES = 7          # HR, HRV, SpO2, RR, Temp, Glucose trend, Motion


def build_lstm_model() -> tf.keras.Model:
    """
    Bidirectional LSTM for multi-signal temporal pattern detection.
    Input shape: (batch, 60 timesteps, 7 features)
    Output: risk probability (0.0–1.0)
    """
    inp = layers.Input(shape=(SEQUENCE_LENGTH, N_FEATURES), name="biosignal_input")

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True)
    )(inp)
    x = layers.Dropout(0.3)(x)

    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    risk_out = layers.Dense(1, activation="sigmoid", name="risk_probability")(x)

    model = models.Model(inputs=inp, outputs=risk_out, name="WristICU_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_glucose_trend_model() -> tf.keras.Model:
    """
    Separate LSTM head for non-invasive glucose trend prediction.
    Output: trend class (0=falling, 1=stable, 2=rising)
    """
    inp = layers.Input(shape=(SEQUENCE_LENGTH, N_FEATURES), name="glucose_input")

    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dense(16, activation="relu")(x)
    trend_out = layers.Dense(3, activation="softmax", name="glucose_trend")(x)

    model = models.Model(inputs=inp, outputs=trend_out, name="GlucoseTrend_LSTM")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_training_callbacks(checkpoint_path: str) -> list:
    return [
        callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_auc",
            save_best_only=True,
            mode="max",
        ),
        callbacks.EarlyStopping(
            monitor="val_auc",
            patience=10,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
        ),
    ]


def preprocess_sequence(raw_signals: np.ndarray, scaler: StandardScaler = None):
    """
    Normalize biosignal sequence for model input.
    raw_signals shape: (n_samples, N_FEATURES)
    Returns: (n_windows, SEQUENCE_LENGTH, N_FEATURES)
    """
    if scaler is None:
        scaler = StandardScaler()
        normalized = scaler.fit_transform(raw_signals)
    else:
        normalized = scaler.transform(raw_signals)

    windows = []
    for i in range(len(normalized) - SEQUENCE_LENGTH):
        windows.append(normalized[i : i + SEQUENCE_LENGTH])

    return np.array(windows), scaler


def export_to_coreml(keras_model: tf.keras.Model, output_path: str):
    """Convert trained Keras model to Core ML for on-device iPhone inference."""
    coreml_model = ct.convert(
        keras_model,
        inputs=[
            ct.TensorType(
                name="biosignal_input",
                shape=(1, SEQUENCE_LENGTH, N_FEATURES),
            )
        ],
        outputs=[ct.TensorType(name="risk_probability")],
        minimum_deployment_target=ct.target.iOS17,
    )

    coreml_model.short_description = "Wrist ICU — AI Risk Score Engine"
    coreml_model.author = "Biomedical Engineering Research"
    coreml_model.license = "Research Use Only"
    coreml_model.save(output_path)
    print(f"Core ML model saved → {output_path}")


def predict_risk(model: tf.keras.Model, sequence: np.ndarray) -> dict:
    """
    Run inference on a single 5-minute biosignal window.
    sequence shape: (SEQUENCE_LENGTH, N_FEATURES)
    """
    inp = sequence[np.newaxis, ...]  # add batch dim
    prob = float(model.predict(inp, verbose=0)[0][0])
    score = round(prob * 100, 1)

    return {
        "risk_probability": prob,
        "risk_score": score,
        "level": (
            "safe" if score < 30 else
            "watch" if score < 60 else
            "warning" if score < 80 else
            "critical"
        ),
    }


if __name__ == "__main__":
    risk_model = build_lstm_model()
    risk_model.summary()

    glucose_model = build_glucose_trend_model()
    glucose_model.summary()

    dummy_input = np.random.randn(SEQUENCE_LENGTH, N_FEATURES).astype(np.float32)
    result = predict_risk(risk_model, dummy_input)
    print(f"\nSample prediction: {result}")
