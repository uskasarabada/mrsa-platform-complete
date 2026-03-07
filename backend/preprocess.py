"""
preprocess.py — Data ingestion and preprocessing for the MRSA SNP pipeline.

Supports:
  1. Single merged CSV/TSV  (rows=isolates, cols=SNPs + label)
  2. Separate SNP matrix + metadata file (merged on isolate_id)

Column name config — adjust to match your dataset:
  ISOLATE_ID_COL : unique identifier per isolate
  LABEL_COL      : binary resistance phenotype column
"""

import io
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold

logger = logging.getLogger(__name__)

# ── Column configuration ───────────────────────────────────────────────────
ISOLATE_ID_COL = "isolate_id"           # Change to match your data
LABEL_COL      = "oxacillin_resistance" # 1=Resistant, 0=Susceptible

# Columns that would cause data leakage and must be dropped
LEAKAGE_COLS = {
    "methicillin_resistance", "oxacillin_MIC", "MIC",
    "resistance_phenotype", "AMR_phenotype",
}

# Flexible label normalization
RESISTANT_MAP   = {"r", "resistant", "1", "yes", "true", "mrsa", "non-susceptible"}
SUSCEPTIBLE_MAP = {"s", "susceptible", "0", "no", "false", "mssa", "susceptible"}


def load_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load dataframe from uploaded file bytes with robust parsing and memory management."""
    import gc  # Garbage collection for memory management

    if not file_bytes:
        raise ValueError(f"File '{filename}' is empty")

    file_size_mb = len(file_bytes) / (1024 * 1024)
    logger.info(f"Loading file '{filename}' ({file_size_mb:.1f}MB)")

    # For very large files (>500MB), use chunked reading to avoid memory issues
    if file_size_mb > 500:
        logger.info("Large file detected, using chunked reading approach")
        return _load_large_dataframe(file_bytes, filename)

    # Try different separators and encodings
    separators = [",", "\t", ";", "|"]
    encodings = ["utf-8", "latin1", "cp1252", "iso-8859-1"]

    df = None
    last_error = None
    successful_params = None

    for sep in separators:
        for encoding in encodings:
            try:
                # Skip inefficient combinations
                if sep != "," and encoding not in ["utf-8", "latin1"]:
                    continue

                logger.debug(f"Trying sep='{sep}', encoding='{encoding}'")

                # Use more memory-efficient options for large files
                read_options = {
                    "sep": sep,
                    "encoding": encoding,
                    "engine": "python" if file_size_mb > 50 else "c",  # Python engine for robustness
                    "low_memory": False,
                    "dtype": str if file_size_mb > 100 else None,  # String dtype for large files
                    "na_filter": False,  # Disable NA filtering for performance
                    "comment": None,  # No comment handling
                }

                # Add additional options for very large files
                if file_size_mb > 200:
                    read_options.update({
                        "chunksize": None,  # Read all at once but with optimizations
                        "memory_map": False,
                    })

                df = pd.read_csv(io.BytesIO(file_bytes), **read_options)

                # Basic validation
                if df.empty:
                    logger.warning(f"Parsed file is empty with sep='{sep}', encoding='{encoding}'")
                    continue

                # Check for reasonable dimensions
                if df.shape[0] == 0 or df.shape[1] == 0:
                    logger.warning(f"Invalid dimensions {df.shape} with sep='{sep}', encoding='{encoding}'")
                    continue

                # Check for too many columns (likely wrong separator)
                if df.shape[1] > 10000:
                    logger.warning(f"Too many columns ({df.shape[1]}) - likely wrong separator")
                    continue

                successful_params = (sep, encoding)
                logger.info(f"Successfully loaded '{filename}' with sep='{sep}', encoding='{encoding}': {df.shape[0]} rows × {df.shape[1]} cols")
                break

            except Exception as exc:
                last_error = exc
                logger.debug(f"Failed with sep='{sep}', encoding='{encoding}': {exc}")
                continue

        if df is not None:
            break

    # Clean up memory
    gc.collect()

    if df is None:
        error_msg = f"Cannot parse '{filename}' with any separator/encoding combination."
        if last_error:
            error_msg += f" Last error: {str(last_error)}"
        raise ValueError(error_msg)

    # Post-processing for data quality
    try:
        # Remove completely empty rows/columns
        df = df.dropna(how='all').dropna(axis=1, how='all')

        # Reset index
        df = df.reset_index(drop=True)

        logger.info(f"Final dataframe shape: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    except Exception as e:
        logger.error(f"Error during post-processing: {e}")
        raise ValueError(f"Error processing parsed data: {str(e)}")


def _load_large_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Handle very large CSV files with chunked reading and memory optimization."""
    import gc

    logger.info(f"Processing very large file '{filename}' with specialized handling")

    try:
        # First, try to determine the best separator by reading just the first few lines
        sample_size = min(10240, len(file_bytes))  # First 10KB
        sample = file_bytes[:sample_size].decode('utf-8', errors='ignore')

        # Count potential separators in sample
        sep_counts = {}
        for sep in [',', '\t', ';', '|']:
            sep_counts[sep] = sample.count(sep)

        best_sep = max(sep_counts, key=sep_counts.get)
        logger.info(f"Detected best separator '{best_sep}' (count: {sep_counts[best_sep]})")

        # Read in chunks to manage memory
        chunk_size = 10000  # Adjust based on available memory
        chunks = []

        # Create a string buffer for chunked reading
        file_str = io.StringIO(file_bytes.decode('utf-8', errors='replace'))

        # Read header first
        header = pd.read_csv(file_str, nrows=0, sep=best_sep)
        logger.info(f"Detected {len(header.columns)} columns: {list(header.columns)}")

        # Reset file pointer
        file_str.seek(0)

        # Read in chunks
        for i, chunk in enumerate(pd.read_csv(file_str, chunksize=chunk_size, sep=best_sep, low_memory=False)):
            if i == 0:
                logger.info(f"Processing first chunk: {chunk.shape}")

            chunks.append(chunk)

            # Memory management - clean up periodically
            if i % 10 == 0:
                gc.collect()

        # Concatenate all chunks
        logger.info(f"Concatenating {len(chunks)} chunks...")
        df = pd.concat(chunks, ignore_index=True)

        # Final cleanup
        del chunks
        gc.collect()

        logger.info(f"Successfully loaded large file: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    except Exception as e:
        logger.error(f"Error loading large file: {e}")
        raise ValueError(f"Failed to load large CSV file: {str(e)}")


def merge_datasets(snp_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Merge SNP matrix with phenotype metadata on ISOLATE_ID_COL."""
    # Find isolate ID column in SNP file
    snp_isolate_col = None
    for col in snp_df.columns:
        if col.lower() in ['isolate_id', 'isolate', 'id', 'sample_id', 'sample']:
            snp_isolate_col = col
            break

    if not snp_isolate_col:
        raise ValueError(
            f"SNP file must contain an isolate ID column. "
            f"Available: {list(snp_df.columns[:10])}"
        )

    # Find isolate ID column in metadata file
    meta_isolate_col = None
    for col in meta_df.columns:
        if col.lower() in ['isolate_id', 'isolate', 'id', 'sample_id', 'sample']:
            meta_isolate_col = col
            break

    if not meta_isolate_col:
        raise ValueError(
            f"Metadata file must contain an isolate ID column. "
            f"Available: {list(meta_df.columns[:10])}"
        )

    # Merge on the found columns
    merged = pd.merge(snp_df, meta_df, left_on=snp_isolate_col, right_on=meta_isolate_col, how="inner")
    logger.info(f"Merged on '{snp_isolate_col}' (SNP) and '{meta_isolate_col}' (metadata): {merged.shape[0]} isolates matched")

    if merged.empty:
        raise ValueError("No matching isolates found between SNP and metadata files")

    return merged


def _normalize_label(series: pd.Series) -> pd.Series:
    def _map(val):
        v = str(val).strip().lower()
        if v in RESISTANT_MAP:
            return 1
        if v in SUSCEPTIBLE_MAP:
            return 0
        try:
            return 1 if float(v) >= 1 else 0
        except ValueError:
            return np.nan
    return series.map(_map)


def dataset_summary(df: pd.DataFrame) -> dict:
    """Quick stats for the Dataset Explorer — no full preprocessing."""
    if df is None or df.empty:
        return {
            "n_rows": 0,
            "n_cols": 0,
            "n_snp_features": 0,
            "label_col": None,
            "class_balance": {},
            "top_missing_pct": {},
            "columns_preview": [],
            "head": [],
        }

    # Find label column
    label_col = next(
        (c for c in [LABEL_COL, "resistance", "resistant", "phenotype", "status", "label"]
         if c in df.columns),
        None,
    )

    # Find isolate ID column
    isolate_col = next(
        (c for c in [ISOLATE_ID_COL, "isolate_id", "isolate", "id", "sample_id"]
         if c in df.columns),
        None,
    )

    non_feature_cols = {isolate_col, label_col} | LEAKAGE_COLS
    n_snp = sum(1 for c in df.columns if c not in non_feature_cols and c is not None)

    class_balance = {}
    if label_col:
        try:
            normed = _normalize_label(df[label_col])
            vc = normed.value_counts().to_dict()
            class_balance = {
                ("Resistant" if k == 1 else "Susceptible"): int(v) for k, v in vc.items() if pd.notna(k)
            }
        except Exception as e:
            logger.warning(f"Could not compute class balance: {e}")

    missing = {}
    try:
        missing_series = (df.isnull().mean() * 100).round(2)
        missing = missing_series[missing_series > 0].nlargest(10).to_dict()
    except Exception as e:
        logger.warning(f"Could not compute missing values: {e}")

    return {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "n_snp_features": int(n_snp),
        "label_col": label_col,
        "isolate_col": isolate_col,
        "class_balance": class_balance,
        "top_missing_pct": missing,
        "columns_preview": list(df.columns[:30]),
        "head": df.head(5).fillna("").to_dict(orient="records"),
    }


def preprocess(
    df: pd.DataFrame,
    label_col: str = LABEL_COL,
    isolate_col: str = ISOLATE_ID_COL,
    variance_threshold: float = 0.01,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Full preprocessing pipeline. Returns train/test splits + metadata.
    """
    df = df.copy()

    # 1 ── Resolve label column
    if label_col not in df.columns:
        for alt in ["resistance", "resistant", "phenotype", "status", "label"]:
            if alt in df.columns:
                label_col = alt
                break
        else:
            raise ValueError(
                f"No resistance label column found. Expected '{LABEL_COL}'. "
                f"Columns available: {list(df.columns[:20])}"
            )

    # 2 ── Normalize labels to binary int
    df["_label"] = _normalize_label(df[label_col])
    n_before = len(df)
    df = df.dropna(subset=["_label"])
    df["_label"] = df["_label"].astype(int)
    logger.info(f"Dropped {n_before - len(df)} rows with unparseable labels")

    # 3 ── Capture isolate IDs (for prediction page)
    isolate_ids = df[isolate_col].values if isolate_col in df.columns else np.arange(len(df))

    # 4 ── Drop non-feature / leakage columns
    drop_cols = {"_label", label_col, isolate_col} | LEAKAGE_COLS
    drop_cols = {c for c in drop_cols if c in df.columns}
    feature_df = df.drop(columns=list(drop_cols))

    # 5 ── Missing value summary
    missing_pct = (feature_df.isnull().mean() * 100).round(2)
    missing_summary = missing_pct[missing_pct > 0].to_dict()

    # 6 ── Coerce to numeric; drop cols with >50% missing
    for col in feature_df.columns:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    feature_df = feature_df.loc[:, feature_df.isnull().mean() < 0.5]
    feature_df = feature_df.fillna(feature_df.median())

    # 7 ── Remove near-constant (low-variance) SNPs
    vt = VarianceThreshold(threshold=variance_threshold)
    X = vt.fit_transform(feature_df.values)
    mask = vt.get_support()
    removed_low_var = list(feature_df.columns[~mask])
    feature_names = list(feature_df.columns[mask])
    logger.info(
        f"Variance filter: removed {len(removed_low_var)}, kept {len(feature_names)} features"
    )

    y = df["_label"].values
    class_counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}

    # 8 ── Stratified train/test split
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, isolate_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test":  X_test,
        "y_train": y_train,
        "y_test":  y_test,
        "feature_names":       feature_names,
        "label_col":           label_col,
        "n_samples":           int(len(df)),
        "n_features":          int(len(feature_names)),
        "class_counts":        class_counts,
        "missing_summary":     missing_summary,
        "removed_low_variance": removed_low_var,
        "isolate_ids_test":    list(ids_test.astype(str)),
    }
