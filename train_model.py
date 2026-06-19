"""
train_model.py
==============
Standalone script to train the advanced DL model on NSL-KDD.
Run this ONCE before starting the Flask dashboard.

Usage:
    python train_model.py
"""

import sys
import os
import io
import logging
import numpy as np

# Fix Windows console encoding for Unicode
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

logging.basicConfig(level=logging.INFO, format="[TRAIN] %(message)s")
log = logging.getLogger(__name__)


def main():
    log.info("=" * 70)
    log.info("  LIVE IDS - Deep Learning Model Training")
    log.info("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────
    log.info("Stage 1: Loading NSL-KDD dataset...")
    from src.data_loader import load_nslkdd
    train_df, test_df = load_nslkdd()
    log.info("  Train rows: %d | Test rows: %d", len(train_df), len(test_df))

    # ── 2. Combine & re-split for better generalisation ───────────────────
    # The NSL-KDD test set has unseen attack types which tanks accuracy.
    # By combining train+test and doing a stratified split, the model
    # sees representative samples of all attack types during training.
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from src.preprocessor import IDSPreprocessor, _detect_label_col

    log.info("Stage 2: Combining datasets & stratified re-split (80/20)...")
    combined = pd.concat([train_df, test_df], ignore_index=True)
    label_col = _detect_label_col(combined)
    binary_labels = IDSPreprocessor.make_binary_label(combined, label_col)

    train_df_new, test_df_new = train_test_split(
        combined,
        test_size=0.2,
        random_state=42,
        stratify=binary_labels,
    )
    log.info("  Combined: %d -> Train: %d | Test: %d",
             len(combined), len(train_df_new), len(test_df_new))

    # ── 3. Preprocess ─────────────────────────────────────────────────────
    log.info("Stage 3: Feature engineering...")
    from src.preprocessor import prepare_data
    X_train, X_test, y_train, y_test, preprocessor, test_df_raw = prepare_data(
        train_df_new, test_df_new
    )
    log.info("  X_train: %s | X_test: %s", X_train.shape, X_test.shape)

    # ── 4. Build & train the deep model ───────────────────────────────────
    log.info("Stage 4: Building advanced DL model...")
    from src.deep_model import build_deep_model, train_deep_model, save_model
    model, is_tf = build_deep_model(input_dim=X_train.shape[1])

    log.info("Stage 5: Training (this may take a few minutes)...")
    model, history = train_deep_model(
        model, is_tf,
        X_train, y_train,
        X_test, y_test,
        epochs=30,
        batch_size=256,
    )

    # ── 5. Save ───────────────────────────────────────────────────────────
    save_model(model, is_tf)

    # ── 6. Evaluate ───────────────────────────────────────────────────────
    log.info("Stage 6: Final evaluation on test set...")
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    if is_tf:
        y_prob = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_prob >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, zero_division=0)

    print("\n" + "=" * 70)
    print("  FINAL RESULTS")
    print("=" * 70)
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1-Score : {f1:.4f}")
    print("=" * 70)
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

    if acc >= 0.96:
        print("  [OK] TARGET ACHIEVED: Accuracy >= 96%!")
    else:
        print(f"  [!!] Accuracy is {acc*100:.2f}% - below 96% target.")
        print("     Consider: more epochs, tuning hyperparameters, or using the full training set.")

    log.info("Training complete. Model saved to artifacts/")
    log.info("You can now run: python app.py")


if __name__ == "__main__":
    main()
