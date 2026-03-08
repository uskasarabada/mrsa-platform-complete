"""
pipeline.py — ML training pipeline for MRSA oxacillin resistance prediction.

Models:
  - Logistic Regression  (L2, liblinear)
  - Random Forest
  - Gradient Boosting (XGBoost)
  - Support Vector Machine (RBF kernel)

Interpretability:
  - Feature importance (RF / XGB native)
  - SHAP values (TreeExplainer for tree models, LinearExplainer for LR)
"""

import logging
import warnings
from typing import Any

import numpy as np
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ── Model definitions ──────────────────────────────────────────────────────
def _build_ensemble_a_models() -> dict[str, Any]:
    """Ensemble A: Tree-based models optimized for AUC/ROC and F1 scores."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,           # Increased for better performance
            max_depth=10,               # Prevent overfitting
            min_samples_split=10,       # Better generalization
            min_samples_leaf=4,         # Smoother decision boundaries
            max_features='sqrt',        # Feature subset selection
            class_weight="balanced",    # Handle class imbalance
            bootstrap=True,             # Bootstrap sampling
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,           # More estimators for convergence
            learning_rate=0.05,         # Conservative learning rate
            max_depth=6,                # Balanced depth
            subsample=0.8,              # Subsampling for robustness
            colsample_bytree=0.8,       # Feature subsampling
            scale_pos_weight=1,         # Will be adjusted based on class balance
            eval_metric="auc",          # Optimize for AUC
            random_state=42,
            verbosity=0,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,           # More trees for stability
            max_depth=None,             # Allow full depth
            min_samples_split=5,        # Split criteria
            min_samples_leaf=2,         # Leaf size
            max_features='sqrt',        # Feature selection
            class_weight="balanced",    # Handle imbalance
            bootstrap=True,             # Bootstrap sampling
            random_state=42,
            n_jobs=-1,
        ),
        "Balanced Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=15,
            min_samples_leaf=5,
            class_weight="balanced_subsample",  # Balance at each bootstrap
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        ),
    }


def _build_ensemble_b_models() -> dict[str, Any]:
    """Ensemble B: Linear and kernel-based models optimized for AUC/ROC."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.1,                    # Regularization strength
                max_iter=2000,            # Ensure convergence
                solver="liblinear",       # Good for small datasets
                class_weight="balanced",  # Handle imbalance
                random_state=42
            )),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",             # RBF kernel for non-linear
                C=1.0,                    # Regularization
                gamma="scale",            # Kernel coefficient
                probability=True,         # Enable probability estimates
                class_weight="balanced",  # Handle imbalance
                random_state=42
            )),
        ]),
        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(
                C=0.1,                   # Regularization
                max_iter=3000,           # Ensure convergence
                class_weight="balanced", # Handle imbalance
                random_state=42,
                dual=False,              # Faster convergence
            )),
        ]),
        "L2 Regularized LR": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.01,                  # Strong regularization
                penalty='l2',            # L2 regularization
                max_iter=2000,
                solver="lbfgs",          # Better for L2
                class_weight="balanced",
                random_state=42
            )),
        ]),
    }


def _evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Enhanced evaluation with comprehensive metrics for ISEF compliance."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        roc_auc_score, confusion_matrix, classification_report,
        precision_recall_curve, roc_curve, auc
    )

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # LinearSVC — use decision function + sigmoid
        scores = model.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-scores))

    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Precision-Recall curve metrics
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall_curve, precision_curve)

    # ROC curve points for plotting
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Additional metrics for research quality
    specificity = cm[0][0] / (cm[0][0] + cm[0][1]) if (cm[0][0] + cm[0][1]) > 0 else 0
    npv = cm[0][0] / (cm[0][0] + cm[1][0]) if (cm[0][0] + cm[1][0]) > 0 else 0  # Negative predictive value

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "specificity": round(float(specificity), 4),
        "npv": round(float(npv), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "confusion_matrix": cm,
        "classification_report": {
            "macro_avg": {k: round(float(v), 4) for k, v in class_report["macro avg"].items()},
            "weighted_avg": {k: round(float(v), 4) for k, v in class_report["weighted avg"].items()},
        },
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "pr_curve": {
            "precision": [round(float(x), 4) for x in precision_curve],
            "recall": [round(float(x), 4) for x in recall_curve],
        },
    }


def _cross_validate(model, X: np.ndarray, y: np.ndarray, cv: int = 5) -> dict:
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv_strategy, scoring="roc_auc", n_jobs=-1)
    return {
        "mean":  round(float(scores.mean()), 4),
        "std":   round(float(scores.std()),  4),
        "folds": [round(float(s), 4) for s in scores],
    }


def _get_feature_importance(model_name: str, model, feature_names: list[str]) -> list[dict]:
    """Extract top-20 feature importances from tree models or LR coefficients."""
    try:
        if model_name in ("Random Forest", "XGBoost"):
            clf = model if not hasattr(model, "named_steps") else model.named_steps["clf"]
            imps = clf.feature_importances_
        elif model_name == "Logistic Regression":
            clf = model.named_steps["clf"]
            imps = np.abs(clf.coef_[0])
        else:
            # SVM: no direct feature importance — return empty
            return []

        ranked = sorted(
            zip(feature_names, imps.tolist()),
            key=lambda x: x[1], reverse=True
        )[:20]
        return [{"feature": f, "importance": round(v, 6)} for f, v in ranked]

    except Exception as e:
        logger.warning(f"Feature importance unavailable for {model_name}: {e}")
        return []


def _compute_shap(
    model_name: str, model, X_train: np.ndarray, X_test: np.ndarray,
    feature_names: list[str], max_samples: int = 100,
) -> list[dict]:
    """
    Compute mean absolute SHAP values for the top-20 features.
    Uses TreeExplainer for RF/XGB, LinearExplainer for LR.
    Returns [] for SVM (KernelExplainer is too slow for a web app).
    """
    try:
        sample = X_test[:max_samples]

        if model_name in ("Random Forest", "XGBoost"):
            clf = model if not hasattr(model, "named_steps") else model.named_steps["clf"]
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(sample)
            # RF returns list[array] for multiclass; for binary take class-1
            if isinstance(sv, list):
                sv = sv[1]

        elif model_name == "Logistic Regression":
            scaler = model.named_steps["scaler"]
            clf    = model.named_steps["clf"]
            X_scaled = scaler.transform(sample)
            background = shap.maskers.Independent(scaler.transform(X_train[:50]))
            explainer  = shap.LinearExplainer(clf, background)
            sv = explainer.shap_values(X_scaled)
            if isinstance(sv, list):
                sv = sv[1]
        else:
            return []

        mean_abs = np.abs(sv).mean(axis=0)
        ranked = sorted(
            zip(feature_names, mean_abs.tolist()),
            key=lambda x: x[1], reverse=True,
        )[:20]
        return [{"feature": f, "shap_value": round(v, 6)} for f, v in ranked]

    except Exception as e:
        logger.warning(f"SHAP failed for {model_name}: {e}")
        return []


def train_ensemble_a(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    run_cv: bool = True,
) -> dict:
    """Train Ensemble A: Tree-based models with optimized hyperparameters."""
    # Calculate class weights for imbalanced data
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(zip(np.unique(y_train), class_weights))

    # Update XGBoost scale_pos_weight based on class distribution
    pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1

    models = _build_ensemble_a_models()

    # Adjust XGBoost scale_pos_weight
    if "XGBoost" in models:
        models["XGBoost"].scale_pos_weight = pos_weight

    return _train_ensemble("Ensemble A", models, X_train, X_test, y_train, y_test, feature_names, run_cv)


def train_ensemble_b(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    run_cv: bool = True,
) -> dict:
    """Train Ensemble B: Linear and kernel-based models with optimized hyperparameters."""
    models = _build_ensemble_b_models()
    return _train_ensemble("Ensemble B", models, X_train, X_test, y_train, y_test, feature_names, run_cv)


def train_combined_ensemble(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    run_cv: bool = True,
) -> dict:
    """
    Full three-level training hierarchy per Zhang et al. (2022) ensemble recommendation:

    Level 1 — Individual models trained independently on all AMR features:
      Ensemble A: Random Forest, XGBoost, Extra Trees, Balanced RF  (non-linear; best for AMR per Zhang 2022)
      Ensemble B: Logistic Regression, SVM (RBF), Linear SVM, L2-LR (linear/kernel)

    Level 2 — Each ensemble aggregates its individual model predictions (probability averaging).

    Level 3 — Meta-learner (Logistic Regression stacking) takes Ensemble A + B outputs
              and learns optimal weights for the final MRSA/MSSA prediction.

    Research basis:
      - Non-linear ensemble (RF + XGBoost + SVM) best captures polygenic AMR patterns (Zhang et al. 2022)
      - Each model sees full feature context (whole genome) — resistance from many genes (PMC3676290)
      - Stacking meta-learner learns which ensemble is more reliable for specific gene patterns
    """
    from sklearn.utils.class_weight import compute_class_weight

    logger.info("="*60)
    logger.info("LEVEL 1+2: Training Ensemble A — Tree-based models")
    logger.info("  (Random Forest, XGBoost, Extra Trees, Balanced RF)")
    logger.info("  Research: non-linear models best for polygenic AMR (Zhang et al. 2022)")

    # Level 1+2: Train Ensemble A (tree-based, non-linear) ─────────────────
    ensemble_a = train_ensemble_a(X_train, X_test, y_train, y_test, feature_names, run_cv)
    a_models   = ensemble_a["trained_models"]

    logger.info("-"*60)
    logger.info("LEVEL 1+2: Training Ensemble B — Linear/kernel models")
    logger.info("  (Logistic Regression, SVM RBF, Linear SVM, L2-LR)")

    # Level 1+2: Train Ensemble B (linear/kernel) ──────────────────────────
    ensemble_b = train_ensemble_b(X_train, X_test, y_train, y_test, feature_names, run_cv)
    b_models   = ensemble_b["trained_models"]

    # Level 3: Meta-learner stacking ───────────────────────────────────────
    logger.info("="*60)
    logger.info("LEVEL 3: Meta-learner stacking (Ensemble A + B → final prediction)")

    class_weights      = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict  = dict(zip(np.unique(y_train), class_weights))

    # Ensemble A and B produce probability estimates → meta-features
    a_preds_train = _get_ensemble_predictions(a_models, X_train)
    b_preds_train = _get_ensemble_predictions(b_models, X_train)
    a_preds_test  = _get_ensemble_predictions(a_models, X_test)
    b_preds_test  = _get_ensemble_predictions(b_models, X_test)

    meta_X_train = np.column_stack([a_preds_train, b_preds_train])
    meta_X_test  = np.column_stack([a_preds_test,  b_preds_test])

    meta_learner = LogisticRegression(
        random_state=42, class_weight=class_weight_dict, max_iter=1000
    )
    meta_learner.fit(meta_X_train, y_train)

    meta_metrics = _evaluate(meta_learner, meta_X_test, y_test)
    meta_cv = (
        _cross_validate(
            meta_learner,
            np.vstack([meta_X_train, meta_X_test]),
            np.concatenate([y_train, y_test]),
        )
        if run_cv else {}
    )

    # Meta-learner ensemble weights (coefficients = how much it trusts each sub-ensemble)
    meta_fi = [
        {"feature": f"Ensemble_{'A' if i == 0 else 'B'}_output", "importance": float(abs(coef))}
        for i, coef in enumerate(meta_learner.coef_[0])
    ]

    logger.info(
        f"FINAL META-ENSEMBLE — "
        f"F1={meta_metrics['f1']:.4f}  "
        f"ROC-AUC={meta_metrics['roc_auc']:.4f}  "
        f"Accuracy={meta_metrics['accuracy']:.4f}"
    )
    logger.info("="*60)

    return {
        "ensemble_name": "Combined Ensemble (3-Level: Individual → A/B → Meta)",
        "individual_ensembles": {
            "Ensemble A": ensemble_a,
            "Ensemble B": ensemble_b,
        },
        "meta_learner": {
            "model":             meta_learner,
            "metrics":           meta_metrics,
            "feature_importance": meta_fi,
            "cv_roc_auc":        meta_cv,
            "ensemble_weights": {
                "Ensemble A weight": float(abs(meta_learner.coef_[0][0])),
                "Ensemble B weight": float(abs(meta_learner.coef_[0][1])),
            },
        },
        "trained_models": {
            "Ensemble A":  a_models,
            "Ensemble B":  b_models,
            "Meta Learner": meta_learner,
        },
        "training_hierarchy": {
            "level_1": "Individual models trained independently (full AMR feature set)",
            "level_2": "Ensemble A (tree-based) + Ensemble B (linear/kernel) average predictions",
            "level_3": "Meta-learner stacks A+B outputs — learns optimal ensemble weighting",
            "rationale": "Zhang et al. (2022): non-linear ensemble + stacking captures polygenic resistance",
        },
    }


def _train_ensemble(
    name: str,
    models: dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    run_cv: bool = True,
) -> dict:
    """Helper function to train an ensemble of models."""
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    results = {}
    trained_models = {}

    for model_name, model in models.items():
        logger.info(f"Training {name}: {model_name}")
        model.fit(X_train, y_train)
        trained_models[model_name] = model

        metrics = _evaluate(model, X_test, y_test)
        fi = _get_feature_importance(model_name, model, feature_names)
        shap_vals = _compute_shap(model_name, model, X_train, X_test, feature_names)
        cv_scores = _cross_validate(model, X_all, y_all) if run_cv else {}

        results[model_name] = {
            "metrics": metrics,
            "feature_importance": fi,
            "shap_values": shap_vals,
            "cv_roc_auc": cv_scores,
        }
        logger.info(f"  {model_name} → AUC={metrics['roc_auc']}, F1={metrics['f1']}")

    # Ensemble-level aggregation (simple averaging; handles LinearSVC via sigmoid)
    proba_class1 = np.mean([
        m.predict_proba(X_test)[:, 1] if hasattr(m, "predict_proba")
        else (lambda x: 1 / (1 + np.exp(-x)))(m.decision_function(X_test))
        for m in trained_models.values()
    ], axis=0)
    ensemble_pred_proba = np.column_stack([1 - proba_class1, proba_class1])
    ensemble_pred = (proba_class1 > 0.5).astype(int)

    ensemble_metrics = {
        "accuracy": round(float(accuracy_score(y_test, ensemble_pred)), 4),
        "precision": round(float(precision_score(y_test, ensemble_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, ensemble_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, ensemble_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, ensemble_pred_proba[:, 1])), 4),
        "confusion_matrix": confusion_matrix(y_test, ensemble_pred).tolist(),
    }

    return {
        "ensemble_name": name,
        "individual_models": results,
        "ensemble_metrics": ensemble_metrics,
        "trained_models": trained_models,
    }


def _get_ensemble_predictions(models: dict, X: np.ndarray) -> np.ndarray:
    """Get probability predictions from an ensemble of models."""
    preds = []
    for model in models.values():
        if hasattr(model, "predict_proba"):
            pred = model.predict_proba(X)[:, 1]
        else:
            # For models without predict_proba (like LinearSVC), use decision function
            pred = model.decision_function(X)
            # Normalize to [0,1] range
            pred = 1 / (1 + np.exp(-pred))
        preds.append(pred)
    return np.mean(preds, axis=0)


def predict_single(
    model,
    feature_vector: np.ndarray,
    feature_names: list[str],
    model_name: str,
) -> dict:
    """Predict resistance for a single isolate and return top contributing features."""
    proba      = model.predict_proba(feature_vector.reshape(1, -1))[0]
    prediction = int(np.argmax(proba))

    # Per-sample SHAP for explanation
    try:
        if model_name in ("Random Forest", "XGBoost"):
            clf = model if not hasattr(model, "named_steps") else model.named_steps["clf"]
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(feature_vector.reshape(1, -1))
            sv = sv[1] if isinstance(sv, list) else sv
        elif model_name == "Logistic Regression":
            scaler = model.named_steps["scaler"]
            clf    = model.named_steps["clf"]
            background = shap.maskers.Independent(np.zeros((1, len(feature_names))))
            explainer  = shap.LinearExplainer(clf, background)
            sv = explainer.shap_values(scaler.transform(feature_vector.reshape(1, -1)))
            sv = sv[1] if isinstance(sv, list) else sv
        else:
            sv = None

        if sv is not None:
            sv_flat = sv.flatten()
            ranked  = sorted(zip(feature_names, sv_flat.tolist()), key=lambda x: abs(x[1]), reverse=True)[:8]
            top_features = [{"feature": f, "shap": round(v, 5)} for f, v in ranked]
        else:
            top_features = []
    except Exception:
        top_features = []

    return {
        "prediction":          prediction,
        "label":               "Resistant" if prediction == 1 else "Susceptible",
        "prob_resistant":      round(float(proba[1]) * 100, 2),
        "prob_susceptible":    round(float(proba[0]) * 100, 2),
        "top_features":        top_features,
    }


def _generate_interpretation(best_name: str, result: dict) -> str:
    m  = result["metrics"]
    fi = result["feature_importance"]
    top_snp = fi[0]["feature"] if fi else "an unidentified SNP"
    return (
        f"The best-performing model was {best_name}, achieving an ROC-AUC of {m['roc_auc']}, "
        f"F1-score of {m['f1']}, and recall of {m['recall']} on the held-out test set. "
        f"The most predictive genomic feature identified was '{top_snp}'. "
        f"Note: predictive association does not imply causation — "
        f"wet-lab validation is required to confirm any mechanistic role."
    )
