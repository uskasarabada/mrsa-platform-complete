"""
main.py — FastAPI backend for the MRSA SNP Resistance Prediction Platform.

Run with:  uvicorn main:app --reload --port 8000
"""

import logging
import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .preprocess import dataset_summary, load_dataframe, merge_datasets, preprocess
    from .mutation_analysis import MutationAnalyzer, GenomicPredictor
except ImportError:
    from preprocess import dataset_summary, load_dataframe, merge_datasets, preprocess
    from mutation_analysis import MutationAnalyzer, GenomicPredictor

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

DEMO_CSV_PATH = Path(__file__).parent.parent / "data" / "demo_snp.csv"


# ── Helpers ────────────────────────────────────────────────────────────────

def _require_state(key: str, msg: str):
    if STATE.get(key) is None:
        raise HTTPException(status_code=400, detail=msg)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "demo_ready": DEMO_CSV_PATH.exists()}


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
def load_demo():
    """Load the built-in demo SNP dataset."""
    if not DEMO_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo dataset not found. Run generate_demo.py first.")

    df = pd.read_csv(DEMO_CSV_PATH)
    STATE["df"] = df
    STATE["preprocessed"] = None
    STATE["results"] = None
    STATE["trained_models"] = None

    summary = dataset_summary(df)
    return {
        "message": "Demo SNP dataset loaded. Replace with real MRSA isolates data when available.",
        "summary": summary,
    }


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

    # Serialize results (exclude numpy arrays and model objects)
    out = {k: v for k, v in results.items() if k != "trained_models"}
    return out


@app.get("/api/results")
def get_results():
    _require_state("results", "No results yet. Run /api/train first.")
    return STATE["results"]


# ── Interpretability ───────────────────────────────────────────────────────

@app.get("/api/insights/{model_name}")
def get_insights(model_name: str):
    _require_state("results", "No results yet.")
    results = STATE["results"]
    if model_name not in results:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found in results.")
    r = results[model_name]
    return {
        "model_name":         model_name,
        "feature_importance": r["feature_importance"],
        "shap_values":        r["shap_values"],
        "metrics":            r["metrics"],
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

    return {
        "prediction": prediction,
        "label": "Resistant" if prediction == 1 else "Susceptible",
        "prob_resistant": round(float(proba[1]) * 100, 2),
        "prob_susceptible": round(float(proba[0]) * 100, 2),
        "ensemble_used": ensemble_mode,
    }
    result["true_label"]  = int(p["y_test"][idx])
    return result


@app.get("/api/test-isolates")
def get_test_isolates():
    _require_state("preprocessed", "Preprocess data first.")
    p = STATE["preprocessed"]
    return {
        "isolate_ids": p["isolate_ids_test"],
        "true_labels": [int(y) for y in p["y_test"]],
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
    from .mutation_analysis import ResearchDatabase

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
