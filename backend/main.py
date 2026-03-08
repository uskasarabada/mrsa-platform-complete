"""
main.py — FastAPI backend for the MRSA SNP Resistance Prediction Platform.

Run with:  uvicorn main:app --reload --port 8000
"""

import logging
import os
import re
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .preprocess import dataset_summary, load_dataframe, merge_datasets, preprocess, load_isolates_csv
    from .mutation_analysis import MutationAnalyzer, GenomicPredictor, ResearchDatabase
    from .pipeline import train_combined_ensemble, train_ensemble_a, train_ensemble_b, predict_single
    from .pipeline import _build_ensemble_a_models, _build_ensemble_b_models, _evaluate, _cross_validate
    from .data_fetcher import (
        get_card_genes, download_ncbi_staph_aureus,
        MRSA_PRIMARY_GENES, MRSA_SECONDARY_GENES, CARD_MRSA_GENES,
    )
except ImportError:
    from preprocess import dataset_summary, load_dataframe, merge_datasets, preprocess, load_isolates_csv
    from mutation_analysis import MutationAnalyzer, GenomicPredictor, ResearchDatabase
    from pipeline import train_combined_ensemble, train_ensemble_a, train_ensemble_b, predict_single
    from pipeline import _build_ensemble_a_models, _build_ensemble_b_models, _evaluate, _cross_validate
    from data_fetcher import (
        get_card_genes, download_ncbi_staph_aureus,
        MRSA_PRIMARY_GENES, MRSA_SECONDARY_GENES, CARD_MRSA_GENES,
    )

# Add optimization imports
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import make_scorer, roc_auc_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MRSA SNP Resistance Predictor API",
    description="Predict oxacillin resistance in S. aureus from genomic SNP data.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure for large file uploads (1GB limit)
from starlette.middleware.base import BaseHTTPMiddleware

class LargeFileMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Increase the maximum request size for file uploads
        if request.method == "POST" and "/api/upload" in request.url.path:
            # This is handled by the endpoint validation, but we can add additional checks here if needed
            pass
        response = await call_next(request)
        return response

app.add_middleware(LargeFileMiddleware)

# ── In-memory state (single-user research demo) ────────────────────────────
STATE: dict = {
    "df":             None,   # raw dataframe
    "preprocessed":   None,   # output of preprocess()
    "results":        None,   # output of train_all()
    "trained_models": None,
    "best_model_name": None,
    "mutation_analyzer": MutationAnalyzer(),
    "genomic_predictor": GenomicPredictor(MutationAnalyzer()),
}

DEMO_CSV_PATH     = Path(__file__).parent.parent / "data" / "demo_snp.csv"
ISOLATES_CSV_PATH = Path(__file__).parent.parent / "isolates.csv"
NCBI_CACHE_PATH   = Path(__file__).parent.parent / "data" / "staph_aureus_ncbi.csv"
MODEL_CACHE_PATH  = Path(__file__).parent.parent / "data" / "trained_model.joblib"

# Startup training status
STATE["startup_status"] = "not_started"
STATE["startup_error"]  = None

def _is_staph_aureus_csv(path: Path) -> bool:
    """Peek at the first few rows to confirm this is S. aureus (not Listeria etc.)."""
    try:
        sample = pd.read_csv(path, nrows=5, dtype=str, engine="python", on_bad_lines="skip")
        # NCBI exports have '#Organism group' or 'organism_group'
        for col in sample.columns:
            if "organism" in col.lower():
                vals = sample[col].dropna().str.lower()
                if vals.str.contains("staphylococcus aureus").any():
                    return True
                # If column exists but shows a different organism, reject
                return False
        # No organism column — accept as generic (demo CSV etc.)
        return True
    except Exception:
        return True  # conservative: don't block on read errors

def _active_csv() -> Path:
    """Priority: NCBI S. aureus cache → local isolates.csv (if S. aureus) → demo CSV."""
    if NCBI_CACHE_PATH.exists():
        return NCBI_CACHE_PATH
    if ISOLATES_CSV_PATH.exists() and _is_staph_aureus_csv(ISOLATES_CSV_PATH):
        return ISOLATES_CSV_PATH
    return DEMO_CSV_PATH

def _load_active_df() -> pd.DataFrame:
    """Load and convert the active CSV into the standard binary-feature DataFrame."""
    path = _active_csv()
    if path in (ISOLATES_CSV_PATH, NCBI_CACHE_PATH):
        return load_isolates_csv(path)
    return pd.read_csv(path)

def _run_startup_training():
    """
    Download NCBI S. aureus data and train the ensemble.
    Called from the startup event. Runs synchronously in a thread.
    """
    import threading
    def _train():
        # ── Step 1: Try loading a pre-trained model from disk ──────────────
        STATE["startup_status"] = "loading_cache"
        if _load_model_cache():
            STATE["startup_status"] = "ready"
            return

        # ── Step 2: No cache — attempt NCBI download ───────────────────────
        STATE["startup_status"] = "downloading"
        try:
            download_ncbi_staph_aureus()
        except Exception as e:
            logger.warning(f"NCBI download skipped: {e}")

        # ── Step 3: Train from best available data ─────────────────────────
        STATE["startup_status"] = "training"
        try:
            df = _load_active_df()
            STATE["df"] = df
            prep = preprocess(df, variance_threshold=0.01, test_size=0.20)
            STATE["preprocessed"] = prep
            results = train_combined_ensemble(
                prep["X_train"], prep["X_test"],
                prep["y_train"], prep["y_test"],
                prep["feature_names"], run_cv=True,
            )
            STATE["results"] = results
            STATE["trained_models"] = results["trained_models"]
            STATE["best_model_name"] = "combined"

            # Save to disk so next startup skips training entirely
            _save_model_cache(results, prep)

            # Free large training arrays — no longer needed after fit
            prep.pop("X_train", None)
            prep.pop("y_train", None)
            import gc; gc.collect()

            m = results["meta_learner"]["metrics"]
            STATE["startup_status"] = "ready"
            logger.info(
                f"Training complete — "
                f"F1={m['f1']:.4f}  ROC-AUC={m['roc_auc']:.4f}  "
                f"Accuracy={m['accuracy']:.4f}"
            )
        except Exception as e:
            STATE["startup_status"] = "failed"
            STATE["startup_error"] = str(e)
            logger.error(f"Startup training failed: {e}", exc_info=True)

    t = threading.Thread(target=_train, daemon=True)
    t.start()


# ── Helpers ────────────────────────────────────────────────────────────────

def _require_state(key: str, msg: str):
    if STATE.get(key) is None:
        raise HTTPException(status_code=400, detail=msg)


def _save_model_cache(results: dict, prep: dict) -> None:
    """Persist trained models + test data to disk so subsequent server starts skip training."""
    try:
        import joblib
        MODEL_CACHE_PATH.parent.mkdir(exist_ok=True)
        cache = {
            "trained_models":   results["trained_models"],
            "feature_names":    prep["feature_names"],
            "results_meta":     _sanitize(results),  # metrics etc. (no model objects)
            "prep_meta": {
                **{k: v for k, v in prep.items()
                   if k not in ("X_train", "y_train")},  # drop large training arrays
                "n_train": int(len(prep["y_train"])),     # save count for analytics
            },
            "data_source":      _active_csv().name,
        }
        joblib.dump(cache, MODEL_CACHE_PATH, compress=3)
        logger.info(f"Model saved to {MODEL_CACHE_PATH} ({MODEL_CACHE_PATH.stat().st_size // 1024} KB)")
    except Exception as e:
        logger.warning(f"Could not save model cache: {e}")


def _load_model_cache() -> bool:
    """Load pre-trained models from disk into STATE. Returns True on success."""
    if not MODEL_CACHE_PATH.exists():
        return False
    try:
        import joblib
        logger.info(f"Loading pre-trained model from {MODEL_CACHE_PATH} ...")
        cache = joblib.load(MODEL_CACHE_PATH)
        STATE["trained_models"]  = cache["trained_models"]
        STATE["preprocessed"]    = cache["prep_meta"]
        STATE["results"]         = cache["results_meta"]
        STATE["best_model_name"] = "combined"
        m = cache["results_meta"].get("meta_learner", {}).get("metrics", {})
        logger.info(
            f"Pre-trained model loaded — "
            f"F1={m.get('f1', '?'):.4f}  ROC-AUC={m.get('roc_auc', '?'):.4f}  "
            f"source={cache.get('data_source', '?')}"
        )
        return True
    except Exception as e:
        logger.warning(f"Model cache load failed ({e}) — will re-train.")
        MODEL_CACHE_PATH.unlink(missing_ok=True)  # remove corrupt cache
        return False


def _sanitize(obj):
    """Recursively strip non-JSON-serializable objects (sklearn models, numpy arrays, etc.)."""
    import numpy as np
    if isinstance(obj, dict):
        return {
            k: _sanitize(v)
            for k, v in obj.items()
            if k not in ("model", "trained_models")  # drop model objects
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # Reject anything not a basic JSON type
    if not isinstance(obj, (str, int, float, bool, type(None))):
        return None
    return obj


def load_and_train_from_csv(csv_path: Path, sample_size: Optional[int] = None) -> dict:
    """Load data from CSV file and train optimized models."""
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"CSV file not found: {csv_path}")

    logger.info(f"Loading data from {csv_path}")
    if csv_path in (ISOLATES_CSV_PATH, NCBI_CACHE_PATH):
        df = load_isolates_csv(csv_path, sample_size=sample_size or 5000)
    else:
        df = pd.read_csv(csv_path)
        if sample_size and len(df) > sample_size:
            logger.info(f"Sampling {sample_size} rows from {len(df)} total rows")
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    STATE["df"] = df
    STATE["preprocessed"] = None
    STATE["results"] = None
    STATE["trained_models"] = None

    # Preprocess
    logger.info("Preprocessing data...")
    preprocessed = preprocess(df, variance_threshold=0.01, test_size=0.20)
    STATE["preprocessed"] = preprocessed

    # Train with hyperparameter optimization
    logger.info("Training and optimizing models...")
    optimized_results = train_optimized_ensemble(
        preprocessed["X_train"], preprocessed["X_test"],
        preprocessed["y_train"], preprocessed["y_test"],
        preprocessed["feature_names"]
    )
    STATE["results"] = optimized_results
    STATE["trained_models"] = optimized_results["trained_models"]
    STATE["best_model_name"] = "optimized_combined"

    summary = dataset_summary(df)
    summary["training_completed"] = True
    summary["model_performance"] = optimized_results["meta_learner"]["metrics"]
    summary["optimization_results"] = optimized_results["optimization_summary"]

    return summary


def train_optimized_ensemble(X_train, X_test, y_train, y_test, feature_names):
    """Train ensemble with hyperparameter optimization for each model."""
    # Get base models
    a_models = _build_ensemble_a_models()
    b_models = _build_ensemble_b_models()

    # Define parameter grids for optimization
    param_grids = {
        "Random Forest": {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        "XGBoost": {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 6, 9],
            'subsample': [0.8, 0.9, 1.0]
        },
        "Logistic Regression": {
            'C': [0.01, 0.1, 1.0, 10.0],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        },
        "SVM": {
            'C': [0.1, 1.0, 10.0],
            'gamma': ['scale', 'auto', 0.01, 0.1],
            'kernel': ['rbf', 'linear']
        }
    }

    optimized_models = {}
    optimization_summary = {}

    # Optimize each model
    for name in list(a_models.keys()) + list(b_models.keys()):
        if name in param_grids:
            logger.info(f"Optimizing {name}...")
            base_model = a_models.get(name) or b_models.get(name)
            
            # Extract the actual estimator from pipeline if needed
            if hasattr(base_model, 'named_steps'):
                estimator = base_model.named_steps['clf']
                param_grid = {f'clf__{k}': v for k, v in param_grids[name].items()}
            else:
                estimator = base_model
                param_grid = param_grids[name]

            grid_search = GridSearchCV(
                estimator, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=0
            )
            
            try:
                grid_search.fit(X_train, y_train)
                optimized_models[name] = grid_search.best_estimator_
                optimization_summary[name] = {
                    "best_params": grid_search.best_params_,
                    "best_score": grid_search.best_score_,
                    "cv_results": {
                        "mean_test_score": grid_search.cv_results_['mean_test_score'].tolist(),
                        "std_test_score": grid_search.cv_results_['std_test_score'].tolist()
                    }
                }
                logger.info(f"  {name} optimized: AUC={grid_search.best_score_:.4f}")
            except Exception as e:
                logger.warning(f"Optimization failed for {name}: {e}")
                optimized_models[name] = base_model
                optimization_summary[name] = {"error": str(e)}
        else:
            # Use default for models without param grid
            optimized_models[name] = a_models.get(name) or b_models.get(name)
            optimization_summary[name] = {"status": "default_params"}

    # Create optimized ensembles
    ensemble_a_models = {k: v for k, v in optimized_models.items() if k in a_models}
    ensemble_b_models = {k: v for k, v in optimized_models.items() if k in b_models}

    # Train meta-learner with optimized models
    from sklearn.linear_model import LogisticRegression
    from sklearn.utils.class_weight import compute_class_weight
    import sklearn.utils.class_weight

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(zip(np.unique(y_train), class_weights))

    # Get predictions from optimized ensembles
    a_preds_train = _get_ensemble_predictions(ensemble_a_models, X_train)
    b_preds_train = _get_ensemble_predictions(ensemble_b_models, X_train)
    a_preds_test = _get_ensemble_predictions(ensemble_a_models, X_test)
    b_preds_test = _get_ensemble_predictions(ensemble_b_models, X_test)

    meta_X_train = np.column_stack([a_preds_train, b_preds_train])
    meta_X_test = np.column_stack([a_preds_test, b_preds_test])

    meta_learner = LogisticRegression(random_state=42, class_weight=class_weight_dict, max_iter=1000)
    meta_learner.fit(meta_X_train, y_train)

    meta_metrics = _evaluate(meta_learner, meta_X_test, y_test)
    meta_cv = _cross_validate(meta_learner, np.vstack([meta_X_train, meta_X_test]), np.concatenate([y_train, y_test]))

    # Set optimized models in GenomicPredictor
    STATE["genomic_predictor"].set_models({
        "Ensemble A": ensemble_a_models,
        "Ensemble B": ensemble_b_models,
        "Meta Learner": meta_learner,
    }, feature_names)

    return {
        "ensemble_name": "Optimized Combined Ensemble",
        "individual_ensembles": {
            "Ensemble A": {"models": list(ensemble_a_models.keys())},
            "Ensemble B": {"models": list(ensemble_b_models.keys())},
        },
        "meta_learner": {
            "model": meta_learner,
            "metrics": meta_metrics,
            "cv_roc_auc": meta_cv,
        },
        "trained_models": {
            "Ensemble A": ensemble_a_models,
            "Ensemble B": ensemble_b_models,
            "Meta Learner": meta_learner,
        },
        "optimization_summary": optimization_summary,
    }


def _get_ensemble_predictions(models: dict, X: np.ndarray) -> np.ndarray:
    """Get probability predictions from an ensemble of models."""
    preds = []
    for model in models.values():
        if hasattr(model, "predict_proba"):
            pred = model.predict_proba(X)[:, 1]
        else:
            pred = model.decision_function(X)
            pred = 1 / (1 + np.exp(-pred))  # sigmoid
        preds.append(pred)
    return np.mean(preds, axis=0)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """On server start: download NCBI S. aureus data and auto-train the ensemble."""
    logger.info("Server startup — launching background training from NCBI S. aureus data...")
    _run_startup_training()


@app.get("/api/health")
def health():
    active = _active_csv()
    metrics = None
    if STATE.get("results"):
        m = STATE["results"]["meta_learner"]["metrics"]
        metrics = {"f1": m["f1"], "roc_auc": m["roc_auc"], "accuracy": m["accuracy"]}
    return {
        "status": "ok",
        "demo_ready": DEMO_CSV_PATH.exists(),
        "isolates_ready": ISOLATES_CSV_PATH.exists(),
        "ncbi_cache_ready": NCBI_CACHE_PATH.exists(),
        "active_dataset": active.name,
        "models_trained": STATE.get("trained_models") is not None,
        "startup_status": STATE.get("startup_status", "not_started"),
        "model_metrics": metrics,
    }


@app.get("/api/model-status")
def model_status():
    """Return current training status and model metrics for the frontend status bar."""
    trained = STATE.get("trained_models") is not None
    metrics = None
    if trained and STATE.get("results"):
        m = STATE["results"]["meta_learner"]["metrics"]
        metrics = {
            "f1":        m["f1"],
            "roc_auc":   m["roc_auc"],
            "accuracy":  m["accuracy"],
            "precision": m["precision"],
            "recall":    m["recall"],
            "specificity": m.get("specificity", 0),
        }
    n_features = STATE["preprocessed"]["n_features"] if STATE.get("preprocessed") else None
    return {
        "startup_status":  STATE.get("startup_status", "not_started"),
        "startup_error":   STATE.get("startup_error"),
        "models_trained":  trained,
        "active_dataset":  _active_csv().name,
        "n_features":      n_features,
        "metrics":         metrics,
        "research_note": (
            "Models trained on NCBI Pathogen Detection S. aureus AMR data. "
            "MRSA label = mecA or mecC gene present (PBP2a mechanism). "
            "Ensemble: Random Forest + XGBoost + SVM + Logistic Regression with meta-learner stacking. "
            "Per Zhang et al. (2022): non-linear ensemble models best capture polygenic AMR patterns."
        ),
    }


# ── Load from CSV ──────────────────────────────────────────────────────────

@app.post("/api/load/csv")
def load_from_csv(sample_size: Optional[int] = 1000):
    """Load and train models from the active dataset automatically."""
    try:
        csv_path = _active_csv()
        summary = load_and_train_from_csv(csv_path, sample_size)
        return {"message": f"Data loaded and models trained from {csv_path.name}", "summary": summary}
    except Exception as e:
        logger.error(f"Failed to load from CSV: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load and train from CSV: {str(e)}")


@app.post("/api/load/demo")
def load_demo():
    """Load the built-in demo SNP dataset and train optimized models."""
    try:
        summary = load_and_train_from_csv(DEMO_CSV_PATH)
        return {"message": "Demo SNP dataset loaded and optimized models trained.", "summary": summary}
    except Exception as e:
        logger.error(f"Failed to load demo: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load demo: {str(e)}")


# ── Dataset upload ─────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_dataset(
    snp_file: UploadFile = File(...),
    meta_file: Optional[UploadFile] = File(None),
):
    """
    Upload a SNP feature matrix (required) and optional metadata file.
    Automatically analyzes, preprocesses, and trains models on the data.
    """
    import gc
    import psutil
    import os

    # Track memory usage
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB

    try:
        logger.info("Starting automatic dataset upload and training process")

        # Validate file size (max 1GB)
        snp_bytes = await snp_file.read()
        file_size_mb = len(snp_bytes) / (1024 * 1024)
        logger.info(f"Uploading SNP file: {snp_file.filename}, size: {file_size_mb:.1f}MB")

        if len(snp_bytes) == 0:
            raise HTTPException(status_code=400, detail="SNP file is empty")
        if len(snp_bytes) > 1024 * 1024 * 1024:  # 1GB
            raise HTTPException(status_code=400, detail="SNP file too large (max 1GB)")

        # Check available memory before processing
        available_memory = psutil.virtual_memory().available / 1024 / 1024  # MB
        logger.info(f"Available system memory: {available_memory:.1f}MB")

        if available_memory < file_size_mb * 3:  # Need at least 3x file size for processing
            logger.warning(f"Low memory warning: {available_memory:.1f}MB available, {file_size_mb:.1f}MB file")
            if available_memory < file_size_mb * 2:
                raise HTTPException(
                    status_code=400,
                    detail=f"Insufficient memory to process {file_size_mb:.1f}MB file. Available: {available_memory:.1f}MB"
                )

        # Load SNP data with comprehensive error handling
        try:
            df = load_dataframe(snp_bytes, snp_file.filename)
        except Exception as e:
            logger.error(f"Failed to load SNP dataframe: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to parse SNP file: {str(e)}")

        # Clear snp_bytes to free memory
        del snp_bytes
        gc.collect()

        # Basic validation
        if df.empty:
            raise HTTPException(status_code=400, detail="SNP file contains no data after parsing")

        if df.shape[0] < 10:
            raise HTTPException(status_code=400, detail=f"Dataset too small: only {df.shape[0]} samples (minimum 10 required)")

        if df.shape[1] < 2:
            raise HTTPException(status_code=400, detail=f"Dataset has too few columns: {df.shape[1]} (minimum 2 required)")

        # Process metadata file if provided
        if meta_file:
            try:
                meta_bytes = await meta_file.read()
                meta_size_mb = len(meta_bytes) / (1024 * 1024)
                logger.info(f"Processing metadata file: {meta_file.filename}, size: {meta_size_mb:.1f}MB")

                if len(meta_bytes) == 0:
                    raise HTTPException(status_code=400, detail="Metadata file is empty")
                if len(meta_bytes) > 100 * 1024 * 1024:  # 100MB for metadata
                    raise HTTPException(status_code=400, detail="Metadata file too large (max 100MB)")

                meta_df = load_dataframe(meta_bytes, meta_file.filename)
                if meta_df.empty:
                    raise HTTPException(status_code=400, detail="Metadata file contains no data")

                # Attempt to merge datasets
                try:
                    df = merge_datasets(df, meta_df)
                    logger.info(f"Successfully merged datasets: {df.shape[0]} rows × {df.shape[1]} cols")
                except Exception as merge_error:
                    logger.error(f"Dataset merge failed: {merge_error}")
                    raise HTTPException(status_code=400, detail=f"Failed to merge SNP and metadata files: {str(merge_error)}")

                # Clean up
                del meta_bytes, meta_df
                gc.collect()

            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Metadata processing error: {e}")
                raise HTTPException(status_code=400, detail=f"Error processing metadata file: {str(e)}")

        # Store in state
        STATE["df"] = df
        STATE["preprocessed"] = None
        STATE["results"] = None
        STATE["trained_models"] = None

        # Generate summary
        try:
            summary = dataset_summary(df)
        except Exception as summary_error:
            logger.error(f"Error generating dataset summary: {summary_error}")
            summary = {
                "n_rows": len(df),
                "n_cols": len(df.columns),
                "n_snp_features": "unknown",
                "label_col": None,
                "class_balance": {},
                "top_missing_pct": {},
                "columns_preview": list(df.columns[:30]),
                "head": df.head(5).fillna("").to_dict(orient="records"),
            }

        # Automatically preprocess and train the model
        logger.info("Starting automatic preprocessing and training...")
        try:
            # Step 1: Preprocess the data
            preprocessed = preprocess(df, variance_threshold=0.01, test_size=0.20)
            STATE["preprocessed"] = preprocessed
            logger.info("✓ Preprocessing completed successfully")

            # Step 2: Train the combined ensemble model
            trained_results = train_combined_ensemble(
                preprocessed["X_train"], preprocessed["X_test"],
                preprocessed["y_train"], preprocessed["y_test"],
                preprocessed["feature_names"],
                run_cv=True,
            )
            STATE["results"] = trained_results
            STATE["trained_models"] = trained_results["trained_models"]
            STATE["best_model_name"] = "combined"

            logger.info("✓ Model training completed successfully")
            logger.info(f"  Best AUC: {trained_results['meta_learner']['metrics']['roc_auc']:.4f}")
            logger.info(f"  Best F1: {trained_results['meta_learner']['metrics']['f1']:.4f}")

            # Add training results to summary
            summary["training_completed"] = True
            summary["model_performance"] = {
                "auc": trained_results["meta_learner"]["metrics"]["roc_auc"],
                "f1": trained_results["meta_learner"]["metrics"]["f1"],
                "accuracy": trained_results["meta_learner"]["metrics"]["accuracy"],
                "precision": trained_results["meta_learner"]["metrics"]["precision"],
                "recall": trained_results["meta_learner"]["metrics"]["recall"],
            }
            summary["cv_performance"] = trained_results["meta_learner"]["cv_roc_auc"]

        except Exception as train_error:
            logger.error(f"Automatic training failed: {train_error}")
            summary["training_completed"] = False
            summary["training_error"] = str(train_error)
            # Don't fail the upload if training fails - user can retry manually

        # Final cleanup
        gc.collect()

        final_memory = process.memory_info().rss / 1024 / 1024
        memory_used = final_memory - initial_memory
        logger.info(f"Total memory usage: {memory_used:.1f}MB (initial: {initial_memory:.1f}MB, final: {final_memory:.1f}MB)")

        logger.info(f"Dataset upload and training completed: {df.shape[0]} rows × {df.shape[1]} cols")
        return {"message": "Dataset uploaded and models trained successfully.", "summary": summary}

    except HTTPException:
        raise
    except MemoryError:
        gc.collect()
        logger.error("Memory error during upload")
        raise HTTPException(status_code=500, detail="Insufficient memory to process the dataset. Try a smaller file or more system memory.")
    except Exception as e:
        logger.error(f"Unexpected upload error: {e}", exc_info=True)
        gc.collect()
        raise HTTPException(status_code=500, detail=f"Internal server error during upload: {str(e)}")


@app.get("/api/demo")
def load_demo_get():
    """Load the active dataset (isolates.csv when available, else demo) and auto-preprocess."""
    path = _active_csv()
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Data file not found: {path.name}")

    try:
        df = _load_active_df()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load dataset: {str(e)}")

    STATE["df"] = df
    STATE["results"] = None
    STATE["trained_models"] = None

    try:
        preprocessed = preprocess(df, variance_threshold=0.01, test_size=0.20)
        STATE["preprocessed"] = preprocessed
    except Exception as e:
        logger.warning(f"Auto-preprocess failed: {e}")
        STATE["preprocessed"] = None

    summary = dataset_summary(df)
    source = "isolates.csv" if path == ISOLATES_CSV_PATH else "demo_snp.csv"
    return {
        "message": f"Dataset loaded from {source}.",
        "summary": summary,
    }


@app.get("/api/features")
def get_features():
    """Return all feature names from the active dataset (no training required)."""
    try:
        df = _load_active_df()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    feature_cols = [c for c in df.columns if c not in ["isolate_id", "oxacillin_resistance"]]
    return {"feature_names": feature_cols}


@app.get("/api/isolates")
def list_all_isolates():
    """Return all isolate IDs and resistance labels from the active dataset."""
    try:
        df = _load_active_df()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    isolates = [
        {"id": str(row["isolate_id"]), "label": int(row["oxacillin_resistance"])}
        for _, row in df.iterrows()
    ]
    return {"isolates": isolates}


@app.get("/api/isolates/{isolate_id}")
def get_isolate_snp_values(isolate_id: str):
    """Return the feature values for a specific isolate from the active dataset."""
    try:
        df = _load_active_df()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    feature_cols = [c for c in df.columns if c not in ["isolate_id", "oxacillin_resistance"]]
    row = df[df["isolate_id"] == isolate_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Isolate '{isolate_id}' not found.")
    values = {col: float(row[col].iloc[0]) if pd.notna(row[col].iloc[0]) else 0.0 for col in feature_cols}
    label = int(row["oxacillin_resistance"].iloc[0])
    return {"isolate_id": isolate_id, "values": values, "label": label}


@app.post("/api/auto-train")
def auto_train():
    """Auto-train the combined ensemble with default settings from the active dataset."""
    try:
        df = _load_active_df()
        STATE["df"] = df
        preprocessed = preprocess(df, variance_threshold=0.01, test_size=0.20)
        STATE["preprocessed"] = preprocessed
        results = train_combined_ensemble(
            preprocessed["X_train"], preprocessed["X_test"],
            preprocessed["y_train"], preprocessed["y_test"],
            preprocessed["feature_names"], run_cv=False,
        )
        STATE["results"] = results
        STATE["trained_models"] = results["trained_models"]
        STATE["best_model_name"] = "combined"
        m = results["meta_learner"]["metrics"]
        logger.info(f"Auto-train complete — F1={m['f1']:.4f}  ROC-AUC={m['roc_auc']:.4f}")
        return {
            "status":     "trained",
            "metrics":    m,
            "n_features": preprocessed["n_features"],
            "f1":         m["f1"],
            "roc_auc":    m["roc_auc"],
            "accuracy":   m["accuracy"],
            "data_source": _active_csv().name,
        }
    except Exception as e:
        logger.error(f"Auto-train failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Auto-training failed: {str(e)}")


@app.get("/api/dataset/summary")
def dataset_summary_route():
    _require_state("df", "No dataset loaded. Upload a file or load the demo first.")
    return dataset_summary(STATE["df"])


# ── Preprocessing ──────────────────────────────────────────────────────────

class PreprocessRequest(BaseModel):
    variance_threshold: float = 0.01
    test_size: float = 0.20


@app.post("/api/preprocess")
def run_preprocess(req: PreprocessRequest):
    _require_state("df", "No dataset loaded.")
    try:
        result = preprocess(
            STATE["df"],
            variance_threshold=req.variance_threshold,
            test_size=req.test_size,
        )
        STATE["preprocessed"] = result
        # Return summary (not the full arrays)
        return {
            "n_samples":            result["n_samples"],
            "n_features":           result["n_features"],
            "class_counts":         result["class_counts"],
            "removed_low_variance": len(result["removed_low_variance"]),
            "missing_summary":      result["missing_summary"],
            "label_col":            result["label_col"],
            "train_size":           len(result["y_train"]),
            "test_size":            len(result["y_test"]),
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


# ── Model training ─────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    ensemble_mode: str = "combined"  # "combined", "ensemble_a", "ensemble_b"
    run_cv: bool = True


@app.post("/api/train")
def run_training(req: TrainRequest):
    _require_state("preprocessed", "Run /api/preprocess before training.")
    p = STATE["preprocessed"]

    valid_modes = {"combined", "ensemble_a", "ensemble_b"}
    if req.ensemble_mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Invalid ensemble_mode. Choose from: {valid_modes}")

    if req.ensemble_mode == "combined":
        results = train_combined_ensemble(
            p["X_train"], p["X_test"],
            p["y_train"], p["y_test"],
            p["feature_names"],
            run_cv=req.run_cv,
        )
    elif req.ensemble_mode == "ensemble_a":
        results = train_ensemble_a(
            p["X_train"], p["X_test"],
            p["y_train"], p["y_test"],
            p["feature_names"],
            run_cv=req.run_cv,
        )
    else:  # ensemble_b
        results = train_ensemble_b(
            p["X_train"], p["X_test"],
            p["y_train"], p["y_test"],
            p["feature_names"],
            run_cv=req.run_cv,
        )

    STATE["results"] = results
    STATE["trained_models"] = results["trained_models"]
    STATE["best_model_name"] = req.ensemble_mode

    return _sanitize(results)


@app.get("/api/results")
def get_results():
    _require_state("results", "No results yet. Run /api/train first.")
    return _sanitize(STATE["results"])


@app.get("/api/analytics")
def get_analytics():
    """
    Comprehensive analytics endpoint for ISEF-quality presentation.

    Essential Question:
      How accurately can ML models predict oxacillin resistance in S. aureus
      using genomic SNP features?

    Hypothesis:
      SVM, Random Forest, and ensemble models will classify S. aureus as MRSA
      or MSSA, with resistance-related genetic features contributing to prediction.

    Expected Outcome:
      Models perform better than random classification and identify key genetic
      features driving oxacillin and overall resistance.
    """
    if STATE.get("trained_models") is None or STATE.get("results") is None:
        raise HTTPException(
            status_code=400,
            detail="Models not yet trained. Startup training in progress — check /api/model-status."
        )

    results     = STATE["results"]
    prep        = STATE["preprocessed"]
    df          = STATE["df"]
    meta_m      = results["meta_learner"]["metrics"]
    ens_a       = results["individual_ensembles"]["Ensemble A"]
    ens_b       = results["individual_ensembles"]["Ensemble B"]
    feature_names = prep["feature_names"]

    # ── Per-model metrics table ────────────────────────────────────────
    model_table = []
    for ens_label, ens_data in [("Ensemble A", ens_a), ("Ensemble B", ens_b)]:
        for model_name, mdata in ens_data.get("individual_models", {}).items():
            m = mdata.get("metrics", {})
            model_table.append({
                "model":       model_name,
                "ensemble":    ens_label,
                "f1":          m.get("f1", 0),
                "roc_auc":     m.get("roc_auc", 0),
                "accuracy":    m.get("accuracy", 0),
                "precision":   m.get("precision", 0),
                "recall":      m.get("recall", 0),
                "specificity": m.get("specificity", 0),
                "npv":         m.get("npv", 0),
            })
        # Ensemble aggregate
        em = ens_data.get("ensemble_metrics", {})
        model_table.append({
            "model":       f"{ens_label} (avg)",
            "ensemble":    ens_label,
            "f1":          em.get("f1", 0),
            "roc_auc":     em.get("roc_auc", 0),
            "accuracy":    em.get("accuracy", 0),
            "precision":   em.get("precision", 0),
            "recall":      em.get("recall", 0),
            "specificity": em.get("specificity", 0),
            "npv":         0,
        })
    # Meta-ensemble
    model_table.append({
        "model":       "Meta-Ensemble (final)",
        "ensemble":    "Combined",
        "f1":          meta_m.get("f1", 0),
        "roc_auc":     meta_m.get("roc_auc", 0),
        "accuracy":    meta_m.get("accuracy", 0),
        "precision":   meta_m.get("precision", 0),
        "recall":      meta_m.get("recall", 0),
        "specificity": meta_m.get("specificity", 0),
        "npv":         meta_m.get("npv", 0),
    })

    # ── Feature importance (RF or XGBoost — most interpretable) ───────
    feature_importance = []
    for ens_data in [ens_a, ens_b]:
        for mname in ["Random Forest", "XGBoost", "Extra Trees"]:
            mdata = ens_data.get("individual_models", {}).get(mname)
            if mdata and mdata.get("feature_importance"):
                feature_importance = mdata["feature_importance"][:20]
                break
        if feature_importance:
            break

    # ── SHAP values (for top contributing genes) ───────────────────────
    shap_values = []
    for ens_data in [ens_a, ens_b]:
        for mname in ["Random Forest", "XGBoost"]:
            mdata = ens_data.get("individual_models", {}).get(mname)
            if mdata and mdata.get("shap_values"):
                shap_values = mdata["shap_values"][:15]
                break
        if shap_values:
            break

    # ── Cross-validation results ───────────────────────────────────────
    cv_scores = results["meta_learner"].get("cv_roc_auc", {})
    model_cv = {}
    for ens_data in [ens_a, ens_b]:
        for mname, mdata in ens_data.get("individual_models", {}).items():
            cv = mdata.get("cv_roc_auc", {})
            if cv:
                model_cv[mname] = cv

    # ── Dataset stats ──────────────────────────────────────────────────
    n_test  = int(len(prep.get("y_test", [])))
    # n_train may be absent after cache load (X_train/y_train freed to save memory)
    n_train = prep.get("n_train") or (prep.get("n_samples", 0) - n_test) or n_test * 4
    class_counts = prep.get("class_counts", {})

    # ── Random baseline (AUC = 0.5, acc = 50%) ────────────────────────
    baseline_acc = float(max(class_counts.values())) / (n_train + n_test) if class_counts else 0.5

    # ── Key MRSA gene features present in model ────────────────────────
    mrsa_features_in_model = [
        f for f in feature_names
        if any(g in f for g in ["mecA", "mecC", "blaZ", "erm", "tet", "van", "mprF", "norA"])
    ]

    # ── Overfitting detection ──────────────────────────────────────────
    # Compare test AUC vs CV AUC: if CV mean is much lower, the model overfit to test split
    overfitting_warnings = []
    meta_cv_auc = cv_scores.get("mean", None)
    meta_test_auc = meta_m.get("roc_auc", 0)
    if meta_cv_auc is not None:
        gap = meta_test_auc - meta_cv_auc
        if gap > 0.10:
            overfitting_warnings.append(
                f"Meta-ensemble: test AUC ({meta_test_auc:.3f}) vs CV AUC ({meta_cv_auc:.3f}) "
                f"gap = {gap:.3f} — possible overfitting to the test split."
            )
    # Per-model overfitting check
    per_model_overfitting = {}
    for ens_data in [ens_a, ens_b]:
        for mname, mdata in ens_data.get("individual_models", {}).items():
            m_cv = mdata.get("cv_roc_auc", {})
            m_test_auc = mdata.get("metrics", {}).get("roc_auc", 0)
            cv_mean = m_cv.get("mean")
            if cv_mean is not None:
                gap = m_test_auc - cv_mean
                per_model_overfitting[mname] = {
                    "test_auc": round(m_test_auc, 4),
                    "cv_auc":   round(cv_mean, 4),
                    "cv_std":   round(m_cv.get("std", 0), 4),
                    "gap":      round(gap, 4),
                    "overfit":  gap > 0.10,
                }
                if gap > 0.10:
                    overfitting_warnings.append(
                        f"{mname}: test AUC={m_test_auc:.3f}, CV AUC={cv_mean:.3f} (gap={gap:.3f})"
                    )

    return {
        # Research framing
        "research": {
            "essential_question": (
                "How accurately can machine learning models predict oxacillin resistance "
                "in Staphylococcus aureus using genomic SNP features?"
            ),
            "hypothesis": (
                "Machine learning models (SVM, Random Forest, and ensemble models) will "
                "classify Staphylococcus aureus as MRSA or MSSA, with resistance-related "
                "genetic features (mecA, erm, tet, blaZ) contributing to the prediction."
            ),
            "expected_outcome": (
                "Models are expected to achieve AUC > 0.5 (better than random classification) "
                "and identify key genetic features driving oxacillin and overall AMR resistance."
            ),
            "mrsa_mechanism": (
                "mecA gene → PBP2a protein → blocks β-lactam antibiotic binding → oxacillin resistance. "
                "MRSA resistance is polygenic — whole-genome context (regulatory systems, metabolic "
                "pathways, cell wall genes) contributes beyond mecA alone."
            ),
            "data_sources": [
                "NCBI Pathogen Detection — Staphylococcus aureus AMR genotypes",
                "CARD (Comprehensive Antibiotic Resistance Database) v3.2+",
                "Li et al. (2025) Antibiotics 14(8):771",
                "Zhang et al. (2022) Bioinformatics 38(2):325",
                "CDC MRSA Lab Methods (2024)",
                "PMC3676290 — mecA, erm, tet, blaZ primary resistance genes",
                "PMC10583679 — mec-independent resistance mechanisms",
            ],
        },

        # Final model performance
        "final_metrics": {
            "f1":          meta_m.get("f1", 0),
            "roc_auc":     meta_m.get("roc_auc", 0),
            "accuracy":    meta_m.get("accuracy", 0),
            "precision":   meta_m.get("precision", 0),
            "recall":      meta_m.get("recall", 0),
            "specificity": meta_m.get("specificity", 0),
            "npv":         meta_m.get("npv", 0),
            "pr_auc":      meta_m.get("pr_auc", 0),
            "confusion_matrix": meta_m.get("confusion_matrix", [[0,0],[0,0]]),
        },

        # Curves
        "roc_curve":  meta_m.get("roc_curve", {"fpr": [], "tpr": []}),
        "pr_curve":   meta_m.get("pr_curve", {"precision": [], "recall": []}),

        # Baseline for comparison
        "baseline": {
            "random_auc":  0.5,
            "majority_acc": round(baseline_acc, 4),
            "note": "Random classifier AUC = 0.5. Majority-class baseline accuracy shown for context.",
        },

        # All model metrics (for comparison chart)
        "model_table": model_table,

        # Feature importance + SHAP
        "feature_importance": feature_importance,
        "shap_values":        shap_values,

        # Cross-validation
        "cv_meta":   cv_scores,
        "cv_models": model_cv,

        # Dataset
        "dataset": {
            "n_train":         n_train,
            "n_test":          n_test,
            "n_features":      prep.get("n_features", 0),
            "class_counts":    {str(k): int(v) for k, v in class_counts.items()},
            "active_dataset":  _active_csv().name,
            "mrsa_features_count": len(mrsa_features_in_model),
            "mrsa_features":   mrsa_features_in_model[:20],
        },

        # Training hierarchy
        "training_hierarchy": results.get("training_hierarchy", {}),
        "ensemble_weights":   results["meta_learner"].get("ensemble_weights", {}),

        # Overfitting analysis
        "overfitting": {
            "warnings":           overfitting_warnings,
            "per_model":          per_model_overfitting,
            "note": (
                "Gap = test AUC − CV AUC. Gap > 0.10 may indicate overfitting to the test split. "
                "CV AUC is the primary reliability metric (stratified 5-fold)."
            ),
        },

        # ISEF compliance
        "isef": {
            "scientific_method": [
                "Research Question defined: ML accuracy for MRSA prediction",
                "Hypothesis: non-linear ensemble models outperform random baseline",
                "Data: NCBI Pathogen Detection S. aureus AMR genotypes (open access)",
                "Independent variable: genomic AMR gene features (binary presence/absence)",
                "Dependent variable: MRSA/MSSA classification (mecA/mecC label)",
                "Controls: balanced sampling, stratified train/test split, 5-fold CV",
                "Analysis: F1 score, ROC-AUC, confusion matrix, SHAP interpretability",
            ],
            "ethical_notes": [
                "All data from open-access NCBI public databases — no patient privacy concerns",
                "Research conducted for educational/scientific purposes only",
                "Transparent methodology — all code and data sources documented",
                "No human experimentation — purely computational analysis",
            ],
        },
    }


# ── Interpretability ───────────────────────────────────────────────────────

@app.get("/api/insights/{model_name}")
def get_insights(model_name: str):
    _require_state("results", "No results yet.")
    results = STATE["results"]

    # Search through nested individual_ensembles -> individual_models structure
    r = None
    if "individual_ensembles" in results:
        for ensemble in results["individual_ensembles"].values():
            if isinstance(ensemble, dict) and "individual_models" in ensemble:
                if model_name in ensemble["individual_models"]:
                    r = ensemble["individual_models"][model_name]
                    break
    # Fallback: direct key lookup
    if r is None and model_name in results:
        r = results[model_name]

    if r is None:
        # Collect available model names for the error message
        available = []
        if "individual_ensembles" in results:
            for ens in results["individual_ensembles"].values():
                if isinstance(ens, dict) and "individual_models" in ens:
                    available.extend(ens["individual_models"].keys())
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available: {available or list(results.keys())}"
        )

    return {
        "model_name":         model_name,
        "feature_importance": r.get("feature_importance", []),
        "shap_values":        r.get("shap_values", []),
        "metrics":            r.get("metrics", {}),
    }


# ── Sample prediction ──────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: dict[str, float]           # SNP name → value
    ensemble_mode: Optional[str] = "combined"  # "combined", "ensemble_a", "ensemble_b"


@app.post("/api/predict")
def predict(req: PredictRequest):
    _require_state("trained_models", "Train models first.")
    p = STATE["preprocessed"]

    valid_modes = {"combined", "ensemble_a", "ensemble_b"}
    ensemble_mode = req.ensemble_mode or "combined"
    if ensemble_mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Invalid ensemble_mode. Choose from: {valid_modes}")

    # Build feature vector aligned to training features
    feature_names = p["feature_names"]
    vec = np.array([req.features.get(f, 0.0) for f in feature_names], dtype=float)

    if ensemble_mode == "combined":
        # Use meta-learner for combined ensemble
        meta_learner = STATE["trained_models"]["Meta Learner"]
        ensemble_a_models = STATE["trained_models"]["Ensemble A"]
        ensemble_b_models = STATE["trained_models"]["Ensemble B"]

        # Get predictions from both ensembles
        a_pred = _get_ensemble_predictions(ensemble_a_models, vec.reshape(1, -1))
        b_pred = _get_ensemble_predictions(ensemble_b_models, vec.reshape(1, -1))

        # Meta-learner prediction
        meta_features = np.array([[a_pred[0], b_pred[0]]])
        proba = meta_learner.predict_proba(meta_features)[0]
        prediction = int(np.argmax(proba))

    elif ensemble_mode == "ensemble_a":
        models = STATE["trained_models"]
        proba = _get_ensemble_predictions(models, vec.reshape(1, -1))
        prediction = int(proba[0] > 0.5)
        proba = np.array([1 - proba[0], proba[0]])

    else:  # ensemble_b
        models = STATE["trained_models"]
        proba = _get_ensemble_predictions(models, vec.reshape(1, -1))
        prediction = int(proba[0] > 0.5)
        proba = np.array([1 - proba[0], proba[0]])

    return {
        "prediction": prediction,
        "label": "Resistant" if prediction == 1 else "Susceptible",
        "prob_resistant": round(float(proba[1]) * 100, 2),
        "prob_susceptible": round(float(proba[0]) * 100, 2),
        "ensemble_used": ensemble_mode,
    }


@app.get("/api/predict/sample/{isolate_id}")
def predict_from_test_set(isolate_id: str, ensemble_mode: str = "combined"):
    """Predict for a specific isolate from the test set."""
    _require_state("preprocessed", "Preprocess data first.")
    _require_state("trained_models", "Train models first.")

    valid_modes = {"combined", "ensemble_a", "ensemble_b"}
    if ensemble_mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Invalid ensemble_mode. Choose from: {valid_modes}")

    p    = STATE["preprocessed"]
    ids  = p["isolate_ids_test"]

    if isolate_id not in ids:
        raise HTTPException(status_code=404, detail=f"Isolate '{isolate_id}' not in test set.")

    idx  = list(ids).index(isolate_id)
    vec  = p["X_test"][idx]

    if ensemble_mode == "combined":
        # Use meta-learner for combined ensemble
        meta_learner = STATE["trained_models"]["Meta Learner"]
        ensemble_a_models = STATE["trained_models"]["Ensemble A"]
        ensemble_b_models = STATE["trained_models"]["Ensemble B"]

        # Get predictions from both ensembles
        a_pred = _get_ensemble_predictions(ensemble_a_models, vec.reshape(1, -1))
        b_pred = _get_ensemble_predictions(ensemble_b_models, vec.reshape(1, -1))

        # Meta-learner prediction
        meta_features = np.array([[a_pred[0], b_pred[0]]])
        proba = meta_learner.predict_proba(meta_features)[0]
        prediction = int(np.argmax(proba))

    elif ensemble_mode == "ensemble_a":
        models = STATE["trained_models"]
        proba = _get_ensemble_predictions(models, vec.reshape(1, -1))
        prediction = int(proba[0] > 0.5)
        proba = np.array([1 - proba[0], proba[0]])

    else:  # ensemble_b
        models = STATE["trained_models"]
        proba = _get_ensemble_predictions(models, vec.reshape(1, -1))
        prediction = int(proba[0] > 0.5)
        proba = np.array([1 - proba[0], proba[0]])

    # Per-sample SHAP explanation using best tree model
    top_features = []
    try:
        ensemble_a_models = STATE["trained_models"]["Ensemble A"]
        best_name = next((n for n in ["Random Forest", "XGBoost", "Extra Trees"] if n in ensemble_a_models), None)
        if best_name:
            top_features = predict_single(
                ensemble_a_models[best_name], vec, p["feature_names"], best_name
            )["top_features"]
    except Exception as e:
        logger.warning(f"SHAP explanation failed: {e}")

    return {
        "prediction":      prediction,
        "label":           "Resistant" if prediction == 1 else "Susceptible",
        "prob_resistant":  round(float(proba[1]) * 100, 2),
        "prob_susceptible": round(float(proba[0]) * 100, 2),
        "model_used":      ensemble_mode,
        "ensemble_used":   ensemble_mode,
        "true_label":      int(p["y_test"][idx]),
        "top_features":    top_features,
    }


@app.get("/api/test-isolates")
def get_test_isolates():
    _require_state("preprocessed", "Preprocess data first.")
    p = STATE["preprocessed"]
    return {
        "isolate_ids": p["isolate_ids_test"],
        "true_labels": [int(y) for y in p["y_test"]],
    }


# ── Custom SNP profile prediction ─────────────────────────────────────────

class CustomProfileRequest(BaseModel):
    snp_profile: dict       # SNP feature name → value (0 or 1)
    model: str = "all"      # "all", "Random Forest", "XGBoost", "Logistic Regression"


@app.post("/api/predict/custom")
def predict_custom_profile(req: CustomProfileRequest):
    """
    Predict resistance from a user-defined SNP profile.
    Returns combined ensemble probability, per-model comparison, and SHAP explanation.
    Auto-trains from the demo CSV if no models are trained yet.
    """
    # Auto-train if needed
    if STATE.get("trained_models") is None:
        logger.info("No trained models — auto-training from active dataset...")
        try:
            df = _load_active_df()
            STATE["df"] = df
            prep = preprocess(df, variance_threshold=0.01, test_size=0.20)
            STATE["preprocessed"] = prep
            results = train_combined_ensemble(
                prep["X_train"], prep["X_test"],
                prep["y_train"], prep["y_test"],
                prep["feature_names"], run_cv=False,
            )
            STATE["results"] = results
            STATE["trained_models"] = results["trained_models"]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Auto-training failed: {str(e)}")

    p = STATE["preprocessed"]
    feature_names = p["feature_names"]

    # Build feature vector aligned to training features
    vec = np.array([
        float(req.snp_profile.get(f, 0.0)) for f in feature_names
    ], dtype=float)

    trained = STATE["trained_models"]
    ensemble_a_models = trained.get("Ensemble A", {})
    ensemble_b_models = trained.get("Ensemble B", {})
    meta_learner = trained.get("Meta Learner")

    # Per-model predictions
    model_comparisons = {}
    all_models = {**ensemble_a_models, **ensemble_b_models}
    for model_name, model in all_models.items():
        if req.model != "all" and model_name != req.model:
            continue
        # Skip models without predict_proba (LinearSVC) — handled by meta-ensemble
        if not hasattr(model, "predict_proba"):
            continue
        try:
            result = predict_single(model, vec, feature_names, model_name)
            model_comparisons[model_name] = {
                "prediction": result["prediction"],
                "label": result["label"],
                "prob_resistant": result["prob_resistant"],
                "prob_susceptible": result["prob_susceptible"],
            }
        except Exception as e:
            logger.warning(f"Prediction failed for {model_name}: {e}")

    # Combined ensemble prediction
    a_pred = _get_ensemble_predictions(ensemble_a_models, vec.reshape(1, -1))
    b_pred = _get_ensemble_predictions(ensemble_b_models, vec.reshape(1, -1))
    meta_proba = meta_learner.predict_proba(np.array([[a_pred[0], b_pred[0]]]))[0]
    meta_pred = int(np.argmax(meta_proba))

    # SHAP explanation from best tree model
    top_features = []
    best_name = next((n for n in ["Random Forest", "XGBoost", "Extra Trees"] if n in ensemble_a_models), None)
    if best_name:
        try:
            top_features = predict_single(ensemble_a_models[best_name], vec, feature_names, best_name)["top_features"]
        except Exception as e:
            logger.warning(f"SHAP failed: {e}")

    # ── Active MRSA loci from the profile ─────────────────────────────
    card_ref = get_card_genes()

    # Detect which active features map to known CARD MRSA genes
    active_mrsa_loci = []
    for feat, val in req.snp_profile.items():
        if float(val) != 1.0:
            continue
        # Strip gene_ prefix and normalise back to gene name
        gene_name = feat.replace("gene_", "").replace("_or_", "/")
        # Check against CARD reference keys (case-insensitive prefix match)
        for card_gene, card_info in card_ref.items():
            norm = card_gene.replace("(", "").replace(")", "").replace("-", "_").replace("/", "_").replace("'", "")
            if gene_name.lower() == norm.lower() or feat.lower().endswith(norm.lower()):
                active_mrsa_loci.append({
                    "feature":    feat,
                    "gene":       card_gene,
                    "mechanism":  card_info.get("mechanism", ""),
                    "drug_class": card_info.get("drug_class", ""),
                    "priority":   card_info.get("priority", "moderate"),
                    "mrsa_defining": card_info.get("mrsa_defining", False),
                })
                break

    # mecA / mecC found → PBP2a explanation (Li et al. 2025; CDC 2024)
    has_pbp2a = any(
        locus["mrsa_defining"] for locus in active_mrsa_loci
    ) or any(
        float(v) == 1.0 for f, v in req.snp_profile.items()
        if "mecA" in f or "mecC" in f
    )

    # ── Model performance metrics ──────────────────────────────────────
    model_metrics = None
    if STATE.get("results"):
        m = STATE["results"]["meta_learner"]["metrics"]
        model_metrics = {
            "f1":          m["f1"],
            "roc_auc":     m["roc_auc"],
            "accuracy":    m["accuracy"],
            "precision":   m["precision"],
            "recall":      m["recall"],
            "specificity": m.get("specificity", 0),
        }

    # ── Research-aligned interpretation ───────────────────────────────
    research_context = []
    if has_pbp2a:
        research_context.append(
            "mecA/mecC detected: encodes PBP2a protein which continues cell wall synthesis "
            "in the presence of β-lactam antibiotics (oxacillin, methicillin), "
            "rendering them ineffective. Primary MRSA mechanism (Li et al. 2025; CDC 2024)."
        )
    if any(g["gene"].startswith("erm") for g in active_mrsa_loci):
        research_context.append(
            "erm gene(s) detected: 23S rRNA methyltransferase — confers MLS resistance "
            "(erythromycin, clindamycin). Common co-resistance in MRSA (PMC3676290)."
        )
    if any(g["gene"].startswith("van") for g in active_mrsa_loci):
        research_context.append(
            "vanA/vanB detected: alters peptidoglycan precursor, reducing vancomycin binding. "
            "Raises concern for VRSA. Vancomycin is first-line MRSA treatment (Li et al. 2025)."
        )
    if any(g["gene"] == "mprF" for g in active_mrsa_loci):
        research_context.append(
            "mprF detected: membrane charge modification — mec-independent resistance mechanism. "
            "Resistance in S. aureus can arise without mecA (PMC10583679)."
        )
    if len(active_mrsa_loci) > 1:
        research_context.append(
            "Multiple resistance genes detected: MRSA resistance is polygenic — "
            "whole-genome context (regulatory systems, metabolic pathways, cell wall genes) "
            "contributes to overall resistance level beyond mecA alone (Zhang et al. 2022)."
        )

    return {
        "prediction":        meta_pred,
        "label":             "Resistant" if meta_pred == 1 else "Susceptible",
        "prob_resistant":    round(float(meta_proba[1]) * 100, 2),
        "prob_susceptible":  round(float(meta_proba[0]) * 100, 2),
        "confidence":        round(float(max(meta_proba)) * 100, 2),
        "model_comparisons": model_comparisons,
        "top_features":      top_features,
        "active_mrsa_loci":  active_mrsa_loci,
        "has_pbp2a_gene":    has_pbp2a,
        "research_context":  research_context,
        "model_metrics":     model_metrics,
        "data_sources": [
            "NCBI Pathogen Detection — Staphylococcus aureus AMR genotypes",
            "CARD (Comprehensive Antibiotic Resistance Database) v3.2+",
            "Li et al. (2025) Antibiotics 14(8):771",
            "Zhang et al. (2022) Bioinformatics 38(2):325",
            "CDC MRSA Lab Methods (2024)",
        ],
    }


# ── Mutation-based prediction ──────────────────────────────────────────────

class MutationPredictRequest(BaseModel):
    mutations: List[str]  # List of mutation descriptions (e.g., ["mecA_G143S", "gyrA_D87Y"])


@app.post("/api/predict/mutations")
def predict_from_mutations(req: MutationPredictRequest):
    """
    Predict AMR resistance based on user-described mutations.

    This endpoint analyzes mutations in context, assesses threat levels,
    and provides genomic predictions with research-backed insights.
    """
    _require_state("trained_models", "Train models first.")
    _require_state("preprocessed", "Preprocess data first.")

    if not req.mutations:
        raise HTTPException(status_code=400, detail="At least one mutation must be provided")

    # Set up the genomic predictor with trained models
    predictor = STATE["genomic_predictor"]
    predictor.set_models(STATE["trained_models"], STATE["preprocessed"]["feature_names"])

    try:
        # Get comprehensive prediction with mutation analysis
        result = predictor.predict_from_mutations(req.mutations)

        # Add ISEF compliance and ethical notes
        result["isef_compliance"] = [
            "Research follows ISEF guidelines for scientific research",
            "Maintains data privacy and subject confidentiality",
            "Research benefits outweigh minimal risks",
            "Transparent methodology and reproducible results",
            "No human experimentation conducted",
        ]

        result["ethical_considerations"] = [
            "Research conducted with scientific integrity",
            "Potential to improve clinical outcomes",
            "Responsible use of genomic data",
            "Consideration of broader societal impacts",
        ]

        return result

    except Exception as e:
        logger.error(f"Mutation prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/api/mutations/analyze/{mutation_description}")
def analyze_single_mutation(mutation_description: str):
    """
    Analyze a single mutation for context, threat assessment, and research insights.
    """
    analyzer = STATE["mutation_analyzer"]

    try:
        # Parse and analyze the mutation
        context = analyzer.analyze_mutation_context(mutation_description)
        threat_assessment = analyzer.assess_threat_level(context)

        return {
            "mutation_description": mutation_description,
            "genomic_context": {
                "gene": context.gene,
                "position": context.position,
                "mutation_type": context.mutation_type.value,
                "functional_impact": context.functional_impact,
                "genomic_location": context.genomic_context,
                "conservation_score": context.conservation_score,
            },
            "threat_assessment": {
                "level": threat_assessment.threat_level.value,
                "confidence_score": threat_assessment.confidence_score,
                "likelihood_of_occurrence": threat_assessment.likelihood_of_occurrence,
                "potential_outcomes": threat_assessment.potential_outcomes,
                "prevention_strategies": threat_assessment.prevention_strategies,
                "research_evidence": threat_assessment.research_evidence,
            },
            "isef_compliance": threat_assessment.isef_compliance_notes,
            "ethical_considerations": threat_assessment.ethical_considerations,
        }

    except Exception as e:
        logger.error(f"Mutation analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Failed to analyze mutation: {str(e)}")


@app.get("/api/research/{gene}")
def get_gene_research_info(gene: str):
    """
    Get research information and literature for a specific gene.
    """
    research_db = ResearchDatabase()
    info = research_db.get_mutation_info(gene)

    if info["threat_level"].value == "medium":  # Default case
        return {
            "gene": gene,
            "function": research_db.get_gene_function(gene),
            "threat_level": "medium",
            "research_status": "Limited specific research data available",
            "recommendations": [
                "Monitor for resistance development",
                "Standard infection control practices",
                "Antibiotic stewardship",
            ],
        }

    return {
        "gene": gene,
        "function": research_db.get_gene_function(gene),
        "threat_level": info["threat_level"].value,
        "evidence": info["evidence"],
        "prevention_strategies": info["prevention"],
        "research_status": "Well-documented in scientific literature",
    }


# ── Free-form Scenario Analysis ─────────────────────────────────────────────

class ScenarioRequest(BaseModel):
    scenario: str   # Free-form text describing the clinical/genomic scenario


# All known AMR gene names for extraction from free text
_AMR_GENE_PATTERNS = [
    # MRSA-defining
    r"\bmecA\b", r"\bmecC\b", r"\bmecI\b", r"\bmecR\b",
    # β-lactamase
    r"\bblaZ\b", r"\bblaTEM\b", r"\bblaSHV\b", r"\bblaCTX-M\b", r"\bblaOXA\b",
    # MLS resistance
    r"\berm[A-Z]\b", r"\berm\([A-Z]\)\b", r"\berm\(A\)\b", r"\berm\(B\)\b", r"\berm\(C\)\b",
    # Tetracyclines
    r"\btet\([A-Z]\)\b", r"\btet[A-Z]\b", r"\btetK\b", r"\btetM\b", r"\btetL\b",
    # Vancomycin
    r"\bvanA\b", r"\bvanB\b", r"\bvanC\b", r"\bvanH\b", r"\bvanX\b",
    # Aminoglycosides
    r"\baac\b", r"\baph\b", r"\bant\b",
    # Efflux / other
    r"\bnorA\b", r"\bnorB\b", r"\bmprF\b", r"\bfusA\b", r"\brpoB\b", r"\bgyrA\b",
    r"\bparC\b", r"\bdfrA\b", r"\bfexA\b", r"\bcfr\b", r"\boptrA\b",
    r"\bpbp2a\b", r"\bPBP2a\b", r"\bSCCmec\b",
    # General gene names
    r"\b[a-z]{3}[A-Z]\b",   # match generic 3-letter gene names like mecA, blaZ, norA etc.
]

_AMR_GENE_RE = re.compile(
    "|".join(_AMR_GENE_PATTERNS),
    re.IGNORECASE,
)

# High-impact clinical context keywords
_MRSA_KEYWORDS = {
    "mrsa", "methicillin-resistant", "oxacillin-resistant", "meca", "mecc", "pbp2a",
    "sccmec", "beta-lactam resistant", "beta lactam resistant",
}
_MSSA_KEYWORDS = {
    "mssa", "methicillin-susceptible", "oxacillin-susceptible", "susceptible",
    "no meca", "no mecA", "mecA negative", "meca negative",
}
_VANCOMYCIN_KEYWORDS = {"vrsa", "visa", "vancomycin resistant", "vana", "vanb", "glycopeptide resistant"}


def _extract_genes_from_text(text: str) -> list[str]:
    """Extract AMR gene mentions from free-form text."""
    found = set()
    # Use regex to find gene patterns
    for match in _AMR_GENE_RE.finditer(text):
        gene = match.group(0).strip()
        if len(gene) >= 3:  # filter noise
            found.add(gene)
    # Also check for explicit phrases
    text_lower = text.lower()
    extra_genes = {
        "mecA": ["meca", "mec a", "mec-a", "pbp2a", "pbp 2a", "sccmec"],
        "mecC": ["mecc", "mec c", "mec-c"],
        "blaZ": ["blaz", "bla z"],
        "vanA": ["vana", "van a"],
        "vanB": ["vanb", "van b"],
        "mprF": ["mprf"],
        "norA": ["nora", "nor a"],
    }
    for gene, aliases in extra_genes.items():
        if any(alias in text_lower for alias in aliases):
            found.add(gene)
    return list(found)


def _build_feature_vector_from_genes(
    genes: list[str],
    feature_names: list[str],
) -> np.ndarray:
    """Build a binary feature vector from a list of detected gene names."""
    vec = np.zeros(len(feature_names), dtype=float)
    genes_lower = [g.lower().replace("(", "").replace(")", "").replace("-", "") for g in genes]

    for i, feat in enumerate(feature_names):
        feat_lower = feat.lower().replace("(", "").replace(")", "").replace("-", "")
        for g in genes_lower:
            if g in feat_lower or feat_lower.startswith(g[:4]):
                vec[i] = 1.0
                break
    return vec


def _interpret_scenario(text: str, genes: list[str]) -> dict:
    """Rule-based clinical interpretation aligned with research framework."""
    text_lower = text.lower()

    # Determine MRSA/MSSA status from text keywords
    has_mrsa_keyword = any(kw in text_lower for kw in _MRSA_KEYWORDS)
    has_mssa_keyword = any(kw in text_lower for kw in _MSSA_KEYWORDS)
    has_vanco_concern = any(kw in text_lower for kw in _VANCOMYCIN_KEYWORDS)

    genes_lower = [g.lower() for g in genes]

    has_meca = any("meca" in g or "mecc" in g or "pbp2" in g or "sccmec" in g.lower() for g in genes_lower)
    has_blaz = any("blaz" in g for g in genes_lower)
    has_erm  = any("erm" in g for g in genes_lower)
    has_tet  = any("tet" in g for g in genes_lower)
    has_van  = any("van" in g for g in genes_lower)
    has_mprf = any("mprf" in g for g in genes_lower)

    context_notes = []
    treatment_implications = []
    research_refs = []

    # mecA/mecC → primary MRSA mechanism
    if has_meca or has_mrsa_keyword:
        context_notes.append(
            "mecA/mecC encodes PBP2a (penicillin-binding protein 2a), which has reduced affinity "
            "for β-lactam antibiotics. Cell wall synthesis continues despite oxacillin/methicillin "
            "presence → MRSA phenotype. Primary mechanism (Li et al. 2025; CDC 2024)."
        )
        treatment_implications.append(
            "Oxacillin and all β-lactams (penicillins, cephalosporins) are INEFFECTIVE. "
            "First-line: Vancomycin IV (15–20 mg/kg q8–12h). Alternatives: Daptomycin, Linezolid, "
            "TMP-SMX for mild infections (Li et al. 2025)."
        )
        research_refs.append("Li et al. (2025) Antibiotics 14(8):771 — mecA mechanism and treatment")
        research_refs.append("CDC MRSA Lab Methods (2024) — mecA/mecC as MRSA-defining genes")

    if has_blaz:
        context_notes.append(
            "blaZ encodes β-lactamase which hydrolyzes the β-lactam ring of penicillins. "
            "Co-occurs with mecA in 40–60% of MRSA isolates — does not confer oxacillin resistance "
            "alone but broadens penicillin resistance (PMC3676290)."
        )
        research_refs.append("PMC3676290 — blaZ co-occurrence with mecA in MRSA")

    if has_erm:
        context_notes.append(
            "erm gene(s) encode 23S rRNA methyltransferases that modify the ribosomal target, "
            "blocking macrolide/lincosamide/streptogramin B (MLS) binding → clindamycin and "
            "erythromycin resistance. Common in MRSA multi-drug resistant strains."
        )
        treatment_implications.append(
            "Clindamycin and erythromycin may be ineffective — perform D-zone test. "
            "Consider Linezolid or Daptomycin."
        )

    if has_tet:
        context_notes.append(
            "tet genes encode tetracycline efflux pumps (tetK, tetL) or ribosomal protection "
            "proteins (tetM). Tetracycline resistance is common in community-acquired MRSA."
        )
        treatment_implications.append(
            "Tetracycline antibiotics ineffective. Doxycycline may retain activity depending "
            "on tet gene type."
        )

    if has_van:
        context_notes.append(
            "vanA/vanB encodes D-Ala:D-Lac ligase — alters peptidoglycan precursors to reduce "
            "vancomycin binding affinity by ~1000×. VRSA (Vancomycin-Resistant S. aureus) is rare "
            "but critical. First documented VRSA in Michigan 2002."
        )
        treatment_implications.append(
            "Vancomycin INEFFECTIVE if vanA/vanB confirmed. Use Linezolid, Daptomycin, "
            "or Quinupristin-dalfopristin. Requires immediate infection control escalation."
        )
        research_refs.append("Li et al. (2025) — vancomycin as first-line MRSA treatment")

    if has_mprf:
        context_notes.append(
            "mprF (multiple peptide resistance factor) modifies membrane lysylphosphatidylglycerol, "
            "reducing membrane negative charge → repels cationic daptomycin. "
            "mec-independent resistance mechanism (PMC10583679)."
        )
        treatment_implications.append(
            "Daptomycin resistance possible — susceptibility testing required. "
            "Consider Linezolid or Ceftaroline."
        )
        research_refs.append("PMC10583679 — mec-independent resistance mechanisms in S. aureus")

    if len(genes) > 2:
        context_notes.append(
            f"Multi-drug resistance pattern detected ({len(genes)} resistance genes). "
            "MRSA resistance is polygenic — whole-genome context contributes beyond mecA alone. "
            "Non-linear ensemble models (RF + XGBoost) best capture these interaction effects "
            "(Zhang et al. 2022)."
        )
        research_refs.append("Zhang et al. (2022) Bioinformatics — ensemble models for polygenic AMR")

    # Classify phenotype
    if has_van or has_vanco_concern:
        phenotype = "VRSA (Vancomycin-Resistant S. aureus)"
        phenotype_class = "vrsa"
    elif has_meca or has_mrsa_keyword:
        phenotype = "MRSA (Methicillin/Oxacillin-Resistant S. aureus)"
        phenotype_class = "mrsa"
    elif has_mssa_keyword and not genes:
        phenotype = "MSSA (Methicillin-Susceptible S. aureus)"
        phenotype_class = "mssa"
    elif genes:
        phenotype = "AMR profile detected — oxacillin susceptibility depends on mecA/mecC status"
        phenotype_class = "amr_other"
    else:
        phenotype = "Insufficient genetic data — unable to classify without mecA/mecC status"
        phenotype_class = "unknown"

    return {
        "phenotype": phenotype,
        "phenotype_class": phenotype_class,
        "context_notes": context_notes,
        "treatment_implications": treatment_implications,
        "research_refs": research_refs,
        "has_mecA_mecC": has_meca or has_mrsa_keyword,
        "has_vancomycin_resistance": has_van or has_vanco_concern,
        "resistance_gene_count": len(genes),
    }


@app.post("/api/analyze/scenario")
def analyze_scenario(req: ScenarioRequest):
    """
    Free-form scenario analysis: parse clinical/genomic text, extract resistance genes,
    run ML prediction, and return comprehensive MRSA/MSSA classification with research context.

    Accepts any natural language description such as:
      - "Patient isolate with mecA positive, blaZ, and erm(C). Hospital-acquired MRSA."
      - "Community MRSA strain with SCCmec type IV, mecA, tetK, norA upregulation"
      - "MSSA with blaZ only — susceptible to oxacillin"
      - "Novel mutation in PBP2a binding domain — possible reduced oxacillin susceptibility"
    """
    text = req.scenario.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Scenario text is required.")
    if len(text) > 2000:
        raise HTTPException(status_code=400, detail="Scenario text too long (max 2000 chars).")

    # ── Step 1: Extract genes from free-form text ──────────────────────────
    detected_genes = _extract_genes_from_text(text)

    # ── Step 2: Rule-based clinical interpretation (research-aligned) ──────
    interpretation = _interpret_scenario(text, detected_genes)

    # ── Step 3: ML prediction if models are trained ────────────────────────
    ml_prediction = None
    model_confidence = None
    model_comparisons = {}

    if STATE.get("trained_models") and STATE.get("preprocessed"):
        try:
            p = STATE["preprocessed"]
            feature_names = p["feature_names"]
            vec = _build_feature_vector_from_genes(detected_genes, feature_names)

            trained = STATE["trained_models"]
            ensemble_a_models = trained.get("Ensemble A", {})
            ensemble_b_models = trained.get("Ensemble B", {})
            meta_learner = trained.get("Meta Learner")

            # Per-model predictions
            all_models = {**ensemble_a_models, **ensemble_b_models}
            for model_name, model in all_models.items():
                try:
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(vec.reshape(1, -1))[0]
                    else:
                        score = model.decision_function(vec.reshape(1, -1))[0]
                        p_resist = float(1 / (1 + np.exp(-score)))
                        proba = np.array([1 - p_resist, p_resist])

                    pred = int(np.argmax(proba))
                    model_comparisons[model_name] = {
                        "prediction":      pred,
                        "label":           "MRSA (Resistant)" if pred == 1 else "MSSA (Susceptible)",
                        "prob_mrsa":       round(float(proba[1]) * 100, 1),
                        "prob_mssa":       round(float(proba[0]) * 100, 1),
                    }
                except Exception:
                    pass

            # Meta-ensemble final prediction
            if meta_learner and ensemble_a_models and ensemble_b_models:
                a_pred = _get_ensemble_predictions(ensemble_a_models, vec.reshape(1, -1))
                b_pred = _get_ensemble_predictions(ensemble_b_models, vec.reshape(1, -1))
                meta_proba = meta_learner.predict_proba(np.array([[a_pred[0], b_pred[0]]]))[0]
                meta_pred = int(np.argmax(meta_proba))
                ml_prediction = "MRSA (Oxacillin-Resistant)" if meta_pred == 1 else "MSSA (Oxacillin-Susceptible)"
                model_confidence = round(float(max(meta_proba)) * 100, 1)

        except Exception as e:
            logger.warning(f"ML prediction failed in scenario analysis: {e}")

    # ── Step 4: MRSA/MSSA summary ──────────────────────────────────────────
    is_mrsa = interpretation["has_mecA_mecC"]

    # ── Step 5: Compose response ───────────────────────────────────────────
    return {
        "scenario_input":     text,
        "detected_genes":     detected_genes,
        "gene_count":         len(detected_genes),

        # MRSA/MSSA classification
        "phenotype":          interpretation["phenotype"],
        "phenotype_class":    interpretation["phenotype_class"],
        "is_mrsa":            is_mrsa,
        "mrsa_label":         "MRSA — Methicillin/Oxacillin-Resistant S. aureus" if is_mrsa else "MSSA — Methicillin-Susceptible S. aureus",
        "mssa_label":         "MSSA — Methicillin-Susceptible S. aureus",

        # ML model prediction (if trained)
        "ml_prediction":      ml_prediction,
        "model_confidence":   model_confidence,
        "model_comparisons":  model_comparisons,
        "models_available":   STATE.get("trained_models") is not None,

        # Research-aligned interpretation
        "context_notes":      interpretation["context_notes"],
        "treatment_implications": interpretation["treatment_implications"],
        "research_refs":      interpretation["research_refs"],

        # Resistance profile
        "resistance_profile": {
            "has_meca_mecc":         interpretation["has_mecA_mecC"],
            "vancomycin_resistance": interpretation["has_vancomycin_resistance"],
            "gene_count":            len(detected_genes),
            "multi_drug_resistant":  len(detected_genes) > 2,
            "primary_mechanism":     "PBP2a-mediated β-lactam resistance" if is_mrsa else
                                     "No primary MRSA mechanism detected",
        },

        # ISEF research alignment
        "research_alignment": {
            "mrsa_definition":    "MRSA = mecA or mecC gene present (CDC 2024; Li et al. 2025)",
            "mssa_definition":    "MSSA = mecA and mecC absent, susceptible to oxacillin",
            "labeling_source":    "MRSA label per CDC 2024 laboratory criteria + Li et al. (2025)",
            "model_basis":        "Trained on NCBI Pathogen Detection S. aureus AMR genotypes",
            "primary_metric":     "F1 Score + ROC-AUC (Zhang et al. 2022 primary metrics for AMR)",
        },

        "disclaimer": (
            "This analysis is for research/educational purposes only. "
            "Clinical decisions require wet-lab confirmation (PCR, disc diffusion, MIC testing). "
            "Feature importance reflects predictive association — not confirmed causal mechanism."
        ),
    }
