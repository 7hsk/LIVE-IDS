"""
data_loader.py
==============
Downloads NSL-KDD via kagglehub, applies the standard 42 column names,
detects the label column, and returns clean (train, test) DataFrames.
"""

import os
import glob
import logging
import pandas as pd
import kagglehub

logging.basicConfig(level=logging.INFO, format="[DATA] %(message)s")
log = logging.getLogger(__name__)

# ── NSL-KDD standard 42 feature names (column 43 = label) ─────────────────────
NSL_KDD_COLS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label",
]

NSL_KDD_COLS_EXT = NSL_KDD_COLS + ["difficulty"]

LABEL_CANDIDATES = {"label", "class", "attack_type", "attack", "category", "target"}


def _find_csvs(base_path: str) -> list[str]:
    patterns = ["**/*.csv", "**/*.txt"]
    found = []
    for p in patterns:
        found.extend(glob.glob(os.path.join(base_path, p), recursive=True))
    return sorted(found)


def _detect_label_col(df: pd.DataFrame) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in LABEL_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _try_load_csv(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        log.warning("  Could not read %s: %s", path, exc)
        return None

    log.info("  Loaded %-55s  shape=%s", os.path.basename(path), df.shape)

    col_names_are_ints = all(str(c).isdigit() for c in df.columns)
    n_cols = len(df.columns)

    if col_names_are_ints or _detect_label_col(df) is None:
        if n_cols == len(NSL_KDD_COLS):
            df.columns = NSL_KDD_COLS
            log.info("    → Applied 42-col NSL-KDD header")
        elif n_cols == len(NSL_KDD_COLS_EXT):
            df.columns = NSL_KDD_COLS_EXT
            log.info("    → Applied 43-col NSL-KDD header (with difficulty)")
        else:
            try:
                df2 = pd.read_csv(path, header=None, low_memory=False)
                if len(df2.columns) == len(NSL_KDD_COLS):
                    df2.columns = NSL_KDD_COLS
                    df = df2
                elif len(df2.columns) == len(NSL_KDD_COLS_EXT):
                    df2.columns = NSL_KDD_COLS_EXT
                    df = df2
            except Exception:
                pass

    label_col = _detect_label_col(df)
    if label_col is None:
        log.warning("    ✗ No recognisable label column — skipping")
        return None

    log.info("    ✓ Label column: '%s'  |  unique values: %s",
             label_col, df[label_col].unique()[:10].tolist())
    return df


def load_nslkdd() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download NSL-KDD and return (train_df, test_df)."""
    log.info("=== Downloading NSL-KDD dataset ===")
    path = kagglehub.dataset_download("hassan06/nslkdd")
    log.info("NSL-KDD path: %s", path)

    files = _find_csvs(path)
    log.info("Found files: %s", files)

    train_frames, test_frames, other_frames = [], [], []
    for f in files:
        df = _try_load_csv(f)
        if df is None:
            continue
        fname_lower = os.path.basename(f).lower()
        if "train" in fname_lower or "20percent" in fname_lower:
            train_frames.append(df)
        elif "test" in fname_lower:
            test_frames.append(df)
        else:
            other_frames.append(df)

    if not train_frames and not test_frames:
        all_frames = other_frames
        if not all_frames:
            raise RuntimeError("NSL-KDD: no usable files found")
        combined = pd.concat(all_frames, ignore_index=True)
        split = int(0.8 * len(combined))
        return combined.iloc[:split].copy(), combined.iloc[split:].copy()

    train_df = pd.concat(train_frames + other_frames, ignore_index=True) if train_frames else pd.concat(other_frames, ignore_index=True)
    test_df  = pd.concat(test_frames, ignore_index=True) if test_frames else train_df.iloc[int(0.8 * len(train_df)):].copy()

    log.info("NSL-KDD → train: %s | test: %s", train_df.shape, test_df.shape)
    return train_df, test_df
