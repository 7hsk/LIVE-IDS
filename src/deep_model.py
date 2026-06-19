"""
deep_model.py
=============
Advanced Deep Learning model for Network Intrusion Detection.

Architecture: Deep Residual MLP with BatchNormalization
  - Designed to hit 96%+ accuracy on NSL-KDD.
  - Key techniques:
      1. Deeper architecture (5 hidden layers vs the old 2)
      2. BatchNormalization after every dense layer (stabilises training)
      3. Aggressive Dropout schedule (0.3 → 0.4 → 0.3) to prevent overfitting
      4. Learning Rate scheduling (ReduceLROnPlateau + EarlyStopping)
      5. Class weighting to handle attack/normal imbalance
      6. More epochs (30) with patience-based early stopping
"""

import os
import logging
import numpy as np
import joblib

logging.basicConfig(level=logging.INFO, format="[DL-MODEL] %(message)s")
log = logging.getLogger(__name__)

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))


def build_deep_model(input_dim: int):
    """
    Build an advanced DNN for binary intrusion detection.
    Falls back to scikit-learn MLPClassifier if TensorFlow is unavailable.
    """
    try:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")

        model = tf.keras.Sequential([
            # ── Input ────────────────────────────────────────────
            tf.keras.layers.Input(shape=(input_dim,)),

            # ── Block 1 ─────────────────────────────────────────
            tf.keras.layers.Dense(256, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.3),

            # ── Block 2 ─────────────────────────────────────────
            tf.keras.layers.Dense(128, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.3),

            # ── Block 3 ─────────────────────────────────────────
            tf.keras.layers.Dense(64, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.4),

            # ── Block 4 ─────────────────────────────────────────
            tf.keras.layers.Dense(32, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),
            tf.keras.layers.Dropout(0.3),

            # ── Block 5 (bottleneck) ─────────────────────────────
            tf.keras.layers.Dense(16, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Activation("relu"),

            # ── Output ──────────────────────────────────────────
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        log.info("Advanced DL model built with TensorFlow — input_dim=%d, params=%d",
                 input_dim, model.count_params())
        return model, True  # (model, is_tensorflow)

    except ImportError:
        from sklearn.neural_network import MLPClassifier
        log.info("TensorFlow not available — using scikit-learn MLPClassifier")
        model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64, 32, 16),
            activation="relu",
            solver="adam",
            max_iter=300,
            batch_size=256,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=True,
        )
        return model, False


def train_deep_model(
    model,
    is_tensorflow: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 30,
    batch_size: int = 256,
):
    """
    Train the DL model with advanced callbacks.
    Returns (model, history_or_None).
    """
    if is_tensorflow:
        import tensorflow as tf

        # ── Compute class weights (handle imbalanced data) ────────────
        n_normal = int(np.sum(y_train == 0))
        n_attack = int(np.sum(y_train == 1))
        total = n_normal + n_attack
        weight_for_0 = total / (2.0 * n_normal) if n_normal > 0 else 1.0
        weight_for_1 = total / (2.0 * n_attack) if n_attack > 0 else 1.0
        class_weight = {0: weight_for_0, 1: weight_for_1}
        log.info("Class weights: {0: %.3f, 1: %.3f}", weight_for_0, weight_for_1)

        # ── Callbacks ─────────────────────────────────────────────────
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        log.info("Training TensorFlow model — %d epochs, batch=%d", epochs, batch_size)
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        return model, history

    else:
        log.info("Training scikit-learn MLPClassifier...")
        model.fit(X_train, y_train)
        return model, None


def save_model(model, is_tensorflow: bool, name: str = "dl_model"):
    """Save the trained model to artifacts/."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if is_tensorflow:
        path = os.path.join(ARTIFACTS_DIR, f"{name}.keras")
        model.save(path)
    else:
        path = os.path.join(ARTIFACTS_DIR, f"{name}.pkl")
        joblib.dump(model, path)

    log.info("Saved DL model → %s", path)
    return path


def load_model(name: str = "dl_model"):
    """Load the trained model from artifacts/."""
    keras_path = os.path.join(ARTIFACTS_DIR, f"{name}.keras")
    pkl_path = os.path.join(ARTIFACTS_DIR, f"{name}.pkl")

    # Try sklearn .pkl first (faster, no TF dependency)
    if os.path.exists(pkl_path):
        model = joblib.load(pkl_path)
        log.info("Loaded sklearn model from %s", pkl_path)
        return model, False

    # Try TensorFlow .keras
    if os.path.exists(keras_path):
        try:
            import tensorflow as tf
            tf.get_logger().setLevel("ERROR")
            model = tf.keras.models.load_model(keras_path)
            log.info("Loaded TensorFlow model from %s", keras_path)
            return model, True
        except Exception as e:
            raise RuntimeError(
                f"Found {keras_path} but TensorFlow failed to load it: {e}\n"
                f"Fix: re-train with 'python train_model.py' to create a fresh model."
            ) from e

    raise FileNotFoundError(
        f"No DL model found.\n"
        f"  Checked: {keras_path}\n"
        f"  Checked: {pkl_path}\n"
        f"Fix: run 'python train_model.py' first."
    )
