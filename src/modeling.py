from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report, roc_auc_score, average_precision_score
from sklearn.dummy import DummyClassifier
from .schema import ROOT, load_config, validate_statements, training_rows, multiclass_training_rows, motive_training_rows, MOTIVE_LABELS
from .deception_extender import MotiveDrivenRandomForestClassifier, M2RF_DISPLAY

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

class ResearchDataError(ValueError):
    pass


class _CatBoostSklearnAdapter(ClassifierMixin, BaseEstimator):
    """Expose CatBoost through a stable sklearn estimator interface.

    CatBoost releases may lag scikit-learn tag API changes. This thin adapter
    gives GridSearchCV a native BaseEstimator/ClassifierMixin contract while
    delegating all tree learning to CatBoostClassifier.
    """

    def __init__(self, depth=6, iterations=160, learning_rate=0.05, random_seed=42, thread_count=1):
        self.depth = depth
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        self.thread_count = thread_count

    def fit(self, X, y):
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("CatBoost is not installed. Run INSTALL_BENCHMARK_MODELS_CPU.bat.") from exc
        self.model_ = CatBoostClassifier(
            loss_function="MultiClass", depth=self.depth, iterations=self.iterations,
            learning_rate=self.learning_rate, random_seed=self.random_seed,
            verbose=False, allow_writing_files=False, thread_count=self.thread_count,
            auto_class_weights="Balanced",
        )
        self.model_.fit(X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        self.n_features_in_ = getattr(self.model_, "n_features_in_", np.asarray(X).shape[1])
        return self

    def predict(self, X):
        values = np.asarray(self.model_.predict(X))
        return values.reshape(-1)

    def predict_proba(self, X):
        return np.asarray(self.model_.predict_proba(X), dtype=float)

def _feature_sets(config):
    return {
        "facial_only": config["au_features"],
        "linguistic_only": config["liwc_features"],
        "multimodal": config["au_features"] + config["liwc_features"],
        "efficientnet_only": config.get("efficientnet_features", []),
        "au_efficientnet": config["au_features"] + config.get("efficientnet_features", []),
        "liwc_efficientnet": config["liwc_features"] + config.get("efficientnet_features", []),
        "au_liwc_efficientnet": config["au_features"] + config["liwc_features"] + config.get("efficientnet_features", []),
    }

def _make_estimators(seed):
    base = [("logistic_regression", LogisticRegression(max_iter=3000, class_weight="balanced"), {"model__C": [0.1, 1.0, 10.0]}),
            ("random_forest", RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=-1), {"model__max_depth": [None, 8, 16]}),
            ("rbf_svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed), {"model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale", "auto"]})]
    return base


MULTICLASS_DISPLAY = {
    "verified_truth": "Predicted Truth",
    "verified_falsehood": "Predicted Falsehood",
    "indeterminate": "Predicted Indeterminate",
}


def _train_multiclass_random_forest(statements, features, config, min_speakers_per_class=3):
    """Train separate T/F/I Random Forests using only resolved, opted-in records."""
    result = {"status": "not_trained", "variants": {}, "class_order": list(MULTICLASS_DISPLAY)}
    MODELS_DIR.mkdir(exist_ok=True)
    for stale in MODELS_DIR.glob("multiclass_random_forest__*.joblib"):
        stale.unlink(missing_ok=True)
    rows = multiclass_training_rows(statements)
    if rows.empty:
        result["reason"] = (
            "No statements are explicitly selected for three-class training. "
            "Complete multi-reviewer adjudication, resolve each case and enable multiclass inclusion."
        )
        return result
    issues = validate_statements(rows, require_adjudicated=True)
    if issues:
        result["reason"] = "Multiclass statement validation failed: " + " | ".join(issues)
        return result
    data = rows.merge(features, on=["statement_id", "speaker_id"], how="inner", validate="one_to_one")
    if data.empty:
        result["reason"] = "No selected, adjudicated three-class statements matched feature records."
        return result
    class_speakers = data.groupby("label").speaker_id.nunique().reindex(MULTICLASS_DISPLAY, fill_value=0)
    if len(class_speakers) != 3 or int(class_speakers.min()) < min_speakers_per_class:
        result["reason"] = (
            "Insufficient independent speakers for a defensible three-class evaluation. "
            f"Speaker counts by class: {class_speakers.to_dict()}; at least "
            f"{min_speakers_per_class} distinct speakers per class are required."
        )
        result["speaker_counts_by_class"] = {k: int(v) for k, v in class_speakers.items()}
        return result

    n_splits = min(5, int(class_speakers.min()))
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config["random_state"])
    train_idx, test_idx = next(outer.split(data, data.label, groups=data.speaker_id))
    train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
    if set(train.speaker_id) & set(test.speaker_id):
        raise ResearchDataError("Internal error: multiclass speaker leakage detected across train/test split.")
    train_speakers = train.groupby("label").speaker_id.nunique().reindex(MULTICLASS_DISPLAY, fill_value=0)
    cv_splits = min(3, int(train_speakers.min()))
    if cv_splits < 2:
        result["reason"] = (
            "Too few training speakers per class for grouped inner cross-validation after the held-out split. "
            f"Training speaker counts: {train_speakers.to_dict()}."
        )
        return result

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    result.update({
        "status": "completed_with_variant_results",
        "model_type": "RandomForestClassifier",
        "target": "adjudicated evidence status (Truth / Falsehood / Indeterminate)",
        "train_speakers": sorted(train.speaker_id.astype(str).unique().tolist()),
        "test_speakers": sorted(test.speaker_id.astype(str).unique().tolist()),
        "train_statements": int(len(train)),
        "test_statements": int(len(test)),
        "speaker_counts_by_class": {k: int(v) for k, v in class_speakers.items()},
        "indeterminate_interpretation": "Evidence insufficiency/conflict status, not an inferred mental state or proof of deceptive intent.",
    })
    for variant, cols in _feature_sets(config).items():
        if not cols:
            result["variants"][variant] = {"status": "not_trained", "reason": "No features are configured for this modality variant."}
            continue
        absent = [c for c in cols if c not in data.columns]
        if absent:
            result["variants"][variant] = {"status": "not_trained", "missing_features": absent}
            continue
        Xtr = train[cols].apply(pd.to_numeric, errors="coerce")
        Xte = test[cols].apply(pd.to_numeric, errors="coerce")
        if Xtr.isna().all().any():
            result["variants"][variant] = {"status": "not_trained", "reason": "One or more configured features are entirely missing in the training partition."}
            continue
        cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=config["random_state"])
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample",
                random_state=config["random_state"], n_jobs=-1,
            )),
        ])
        grid = {
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [1, 2],
        }
        search = GridSearchCV(
            pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=1,
            refit=True, error_score="raise",
        )
        try:
            search.fit(Xtr, train.label, groups=train.speaker_id)
        except Exception as exc:
            result["variants"][variant] = {"status": "not_trained", "reason": f"Grouped model selection failed: {type(exc).__name__}: {exc}"}
            continue
        best = search.best_estimator_
        predicted = best.predict(Xte)
        class_order = list(MULTICLASS_DISPLAY)
        metrics = {
            "accuracy": float(accuracy_score(test.label, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(test.label, predicted)),
            "macro_f1": float(precision_recall_fscore_support(test.label, predicted, labels=class_order, average="macro", zero_division=0)[2]),
            "weighted_f1": float(precision_recall_fscore_support(test.label, predicted, labels=class_order, average="weighted", zero_division=0)[2]),
            "confusion_matrix_labels_truth_falsehood_indeterminate": confusion_matrix(test.label, predicted, labels=class_order).tolist(),
            "classification_report": classification_report(test.label, predicted, labels=class_order, target_names=[MULTICLASS_DISPLAY[c] for c in class_order], output_dict=True, zero_division=0),
            "class_support_in_test": {label: int((test.label == label).sum()) for label in class_order},
        }
        bundle = {
            "pipeline": best,
            "variant": variant,
            "model_name": "random_forest",
            "model_type": "multiclass_random_forest",
            "feature_names": cols,
            "class_mapping": {label: MULTICLASS_DISPLAY[label] for label in class_order},
            "class_order": class_order,
            "config": config,
            "evaluation": metrics,
            "grouped_cv_macro_f1": float(search.best_score_),
            "best_params": search.best_params_,
            "test_speakers": sorted(test.speaker_id.astype(str).unique().tolist()),
            "train_speakers": sorted(train.speaker_id.astype(str).unique().tolist()),
            "warning": "Exploratory evidence-status model only. Predicted Indeterminate is a class label, not proof of uncertainty or a mental state. Outputs do not establish deception or intent.",
        }
        joblib.dump(bundle, MODELS_DIR / f"multiclass_random_forest__{variant}.joblib")
        result["variants"][variant] = {
            "status": "trained", "selected_model": "random_forest",
            "grouped_cv_macro_f1": float(search.best_score_),
            "best_params": search.best_params_, "metrics": metrics,
            "feature_count": len(cols),
        }
    if not any(v.get("status") == "trained" for v in result["variants"].values()):
        result["status"] = "not_trained"
        result["reason"] = "No three-class Random Forest modality variant could be trained. See per-variant reasons."
    return result


def train_three_class_random_forest(statements_path, features_path, min_speakers_per_class=3):
    """Standalone three-class RF training, independent of binary eligibility."""
    config = load_config()
    statements = pd.read_csv(statements_path)
    if "include_for_multiclass_training" not in statements.columns:
        statements["include_for_multiclass_training"] = False
    if "final_adjudication_status" not in statements.columns:
        statements["final_adjudication_status"] = ""
    features = pd.read_csv(features_path)
    base_issues = validate_statements(statements, require_adjudicated=False)
    if base_issues:
        raise ResearchDataError("Statement manifest validation failed:\n- " + "\n- ".join(base_issues))
    if not {"statement_id", "speaker_id"}.issubset(features.columns):
        raise ResearchDataError("Feature file must include statement_id and speaker_id.")
    if features.statement_id.duplicated().any():
        raise ResearchDataError("Feature file must contain one row per statement_id.")
    summary = _train_multiclass_random_forest(
        statements, features, config, min_speakers_per_class=min_speakers_per_class
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    if summary_path.exists():
        try:
            combined = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            combined = {}
    else:
        combined = {}
    combined["three_class_random_forest"] = summary
    summary_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return summary

def train_all(statements_path, features_path, min_speakers_per_class=3):
    config = load_config()
    statements = pd.read_csv(statements_path)
    if "include_for_multiclass_training" not in statements.columns:
        statements["include_for_multiclass_training"] = False
    if "final_adjudication_status" not in statements.columns:
        statements["final_adjudication_status"] = ""
    features = pd.read_csv(features_path)
    # Draft and pending statements may remain in the project workspace. Only
    # rows explicitly selected for supervised training must be adjudicated.
    base_issues = validate_statements(statements, require_adjudicated=False)
    if base_issues:
        raise ResearchDataError("Statement manifest validation failed:\n- " + "\n- ".join(base_issues))
    eligible = training_rows(statements)
    if eligible.empty:
        raise ResearchDataError("No statements are marked include_for_training and labelled verified_truth or verified_falsehood.")
    issues = validate_statements(eligible, require_adjudicated=True)
    if issues:
        raise ResearchDataError("Training-eligible statement validation failed:\n- " + "\n- ".join(issues))
    if not {"statement_id", "speaker_id"}.issubset(features.columns):
        raise ResearchDataError("Feature file must include statement_id and speaker_id.")
    if features.statement_id.duplicated().any():
        raise ResearchDataError("Feature file must contain one row per statement_id.")
    data = training_rows(statements).merge(features, on=["statement_id", "speaker_id"], how="inner", validate="one_to_one")
    data = data[data.label.isin([config["positive_label"], config["negative_label"]])].copy()
    if data.empty:
        raise ResearchDataError("No adjudicated, evidence-labelled truth/falsehood statements matched feature rows.")
    data["y"] = data.label.map({config["positive_label"]: 1, config["negative_label"]: 0})
    speaker_counts = data.groupby("y").speaker_id.nunique()
    if len(speaker_counts) != 2 or speaker_counts.min() < min_speakers_per_class:
        raise ResearchDataError(f"Insufficient independent speakers in each class. Found speaker counts by class: {speaker_counts.to_dict()}; need at least {min_speakers_per_class} per class before hold-out evaluation.")
    # Split by speaker, not by frame/statement row. This keeps all statements from a speaker together.
    n_splits = min(5, int(speaker_counts.min()))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config["random_state"])
    train_idx, test_idx = next(splitter.split(data, data.y, groups=data.speaker_id))
    train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
    if set(train.speaker_id) & set(test.speaker_id):
        raise ResearchDataError("Internal error: speaker leakage detected across train/test split.")
    summary = {"project": config["project_name"], "split": "StratifiedGroupKFold; speaker-independent; first fold reserved as held-out test", "train_speakers": sorted(train.speaker_id.unique().tolist()), "test_speakers": sorted(test.speaker_id.unique().tolist()), "train_statements": int(len(train)), "test_statements": int(len(test)), "class_mapping": {"0": config["negative_label"], "1": config["positive_label"]}, "indeterminate_policy": "Excluded from binary supervised training; retained in manifest for evidence insufficiency/abstention workflows.", "variants": {}}
    MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
    # Remove prior bundles before this run so a variant that cannot be retrained
    # is not accidentally offered as if it came from the current dataset.
    for variant in _feature_sets(config):
        stale_bundle = MODELS_DIR / f"{variant}.joblib"
        if stale_bundle.exists():
            stale_bundle.unlink()
    for variant, cols in _feature_sets(config).items():
        absent = [c for c in cols if c not in data.columns]
        if absent:
            summary["variants"][variant] = {"status": "not_trained", "missing_features": absent}
            continue
        Xtr, Xte = train[cols].apply(pd.to_numeric, errors="coerce"), test[cols].apply(pd.to_numeric, errors="coerce")
        if Xtr.isna().all().any():
            summary["variants"][variant] = {"status": "not_trained", "reason": "One or more configured features are entirely missing in the training partition."}
            continue
        # Model selection and all learned preprocessing happen only inside training folds.
        cv_splits = min(4, int(train.groupby("y").speaker_id.nunique().min()))
        if cv_splits < 2:
            summary["variants"][variant] = {"status": "not_trained", "reason": "Too few training speakers per class for grouped cross-validation."}
            continue
        cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=config["random_state"])
        best = None; best_name = None; best_score = -1
        for name, estimator, grid in _make_estimators(config["random_state"]):
            pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()), ("model", estimator)])
            search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True, error_score="raise")
            search.fit(Xtr, train.y, groups=train.speaker_id)
            if search.best_score_ > best_score:
                best, best_name, best_score = search.best_estimator_, name, float(search.best_score_)
        pred = best.predict(Xte)
        probs = best.predict_proba(Xte)[:, 1] if hasattr(best, "predict_proba") else None
        p, r, f, _ = precision_recall_fscore_support(test.y, pred, average="binary", zero_division=0)
        metrics = {"accuracy": float(accuracy_score(test.y, pred)), "balanced_accuracy": float(balanced_accuracy_score(test.y, pred)), "precision_truth": float(p), "recall_truth": float(r), "f1_truth": float(f), "macro_f1": float(precision_recall_fscore_support(test.y, pred, average="macro", zero_division=0)[2]), "confusion_matrix_labels_0_false_1_true": confusion_matrix(test.y, pred, labels=[0,1]).tolist(), "classification_report": classification_report(test.y, pred, labels=[0,1], target_names=[config["negative_label"], config["positive_label"]], output_dict=True, zero_division=0)}
        if probs is not None and len(np.unique(test.y)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(test.y, probs)); metrics["pr_auc"] = float(average_precision_score(test.y, probs))
        bundle = {"pipeline": best, "variant": variant, "model_name": best_name, "feature_names": cols, "class_mapping": {0: config["negative_label"], 1: config["positive_label"]}, "config": config, "evaluation": metrics, "test_speakers": sorted(test.speaker_id.unique().tolist()), "train_speakers": sorted(train.speaker_id.unique().tolist()), "warning": "Research prototype. Scores are not calibrated probabilities and must not be interpreted as proof of deception or used for consequential decisions."}
        joblib.dump(bundle, MODELS_DIR / f"{variant}.joblib")
        summary["variants"][variant] = {"status": "trained", "selected_model": best_name, "grouped_cv_macro_f1": best_score, "metrics": metrics, "feature_count": len(cols)}
    # Three-class RF is a separate experimental track and uses its own explicit
    # inclusion flag; Indeterminate rows never enter the binary model.
    summary["three_class_random_forest"] = _train_multiclass_random_forest(
        statements, features, config, min_speakers_per_class=min_speakers_per_class
    )
    (RESULTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _m2rf_benchmark_estimators(seed: int):
    """Return optional multiclass estimators; unavailable packages are reported, not fatal."""
    estimators = {
        "random_forest": (
            MotiveDrivenRandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample",
                random_state=seed, n_jobs=-1,
            ),
            {"model__max_depth": [None, 16]},
            False,
        ),
        "svm_rbf": (
            SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
            {"model__C": [1.0, 10.0], "model__gamma": ["scale"]},
            True,
        ),
    }
    optional = {
        "xgboost": ("xgboost", "XGBClassifier"),
        "catboost": ("catboost", "CatBoostClassifier"),
        "lightgbm": ("lightgbm", "LGBMClassifier"),
    }
    unavailable = {}
    for name, (module_name, class_name) in optional.items():
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            if name == "xgboost":
                estimator = cls(
                    objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                    tree_method="hist", n_estimators=160, learning_rate=0.1,
                    random_state=seed, n_jobs=1,
                )
                grid = {"model__max_depth": [3, 5]}
            elif name == "catboost":
                # The adapter avoids CatBoost's version-specific sklearn tag
                # incompatibilities while retaining its native multiclass learner.
                estimator = _CatBoostSklearnAdapter(
                    iterations=160, learning_rate=0.05, random_seed=seed, thread_count=1,
                )
                grid = {"model__depth": [4, 6]}
            else:
                estimator = cls(
                    objective="multiclass", class_weight="balanced", n_estimators=160,
                    learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=-1,
                )
                grid = {"model__num_leaves": [15, 31]}
            estimators[name] = (estimator, grid, False)
        except Exception as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"
    return estimators, unavailable


def _check_ten_fold_group_cv(data: pd.DataFrame, group_col: str, y_col: str, labels: list[int], seed: int):
    """Build and validate ten grouped folds, requiring all classes on both sides."""
    class_groups = data.groupby(y_col)[group_col].nunique().reindex(labels, fill_value=0)
    if int(class_groups.min()) < 10:
        raise ResearchDataError(
            "The requested ten-fold speaker/participant-grouped cross-validation is not feasible. "
            f"Training participant counts by class: {class_groups.to_dict()}; at least 10 distinct groups per class are required."
        )
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(splitter.split(data, data[y_col], groups=data[group_col]))
    for fold_no, (train_idx, valid_idx) in enumerate(splits, start=1):
        if set(data.iloc[train_idx][y_col].unique()) != set(labels) or set(data.iloc[valid_idx][y_col].unique()) != set(labels):
            raise ResearchDataError(
                f"Ten-fold grouped CV fold {fold_no} does not contain all three motive classes in both train and validation partitions. "
                "The participant distribution must be reviewed; do not silently revert to ordinary row-wise CV."
            )
        if set(data.iloc[train_idx][group_col]) & set(data.iloc[valid_idx][group_col]):
            raise ResearchDataError(f"Participant leakage was detected in inner CV fold {fold_no}.")
    return splitter, splits, {str(k): int(v) for k, v in class_groups.items()}


def train_m2rf_motive_benchmark(statements_path, features_path, min_groups_per_class=5):
    """Train motive-aware three-class Random Forest and four comparator algorithms.

    Target labels:
      truth -> Predicted Truth
      intentional_lie -> Predicted Lie
      uncertain_unintentional_falsehood -> Predicted Uncertain

    Only the original FACS(17)+LIWC(18) 35-feature mid-level fused set is used
    for the five-algorithm primary comparison. Other modality ablations can be
    evaluated separately. All splits require a stable participant_id; the trainer never falls back to per-interview speaker IDs.
    """
    config = load_config()
    statements = pd.read_csv(statements_path, dtype=str, keep_default_na=False)
    features = pd.read_csv(features_path)
    eligible = motive_training_rows(statements)
    base = {
        "status": "not_trained",
        "model_family": "Motive-Driven Multiclass Random Forest (M2RF) and benchmark classifiers",
        "target_classes": M2RF_DISPLAY,
        "target_definition": "Truth; verified falsehood with evidence of deliberate intent; verified falsehood with evidence supporting a non-deliberate error.",
        "unknown_motive_policy": "Motive unresolved cases are retained in the project but excluded from the supervised M2RF three-class training set.",
        "algorithms": {},
    }
    if eligible.empty:
        base["reason"] = (
            "No eligible motive-adjudicated records. Each training statement needs a resolved factual evidence status, "
            "a separately adjudicated motive label, at least two reviewers, an adjudicator, evidence-based motive rationale, "
            "a separate motive-evidence reference for non-Truth classes, and explicit M2RF training inclusion."
        )
        return base
    issues = validate_statements(eligible, require_adjudicated=True)
    if issues:
        base["reason"] = "M2RF statement validation failed: " + " | ".join(issues)
        return base
    required = ["statement_id", "speaker_id", "participant_id", "motive_label"]
    for col in required:
        if col not in eligible.columns:
            base["reason"] = f"M2RF dataset is missing required field: {col}. The original 89-participant workflow requires a stable participant_id for grouped evaluation."
            return base
    eligible["participant_id"] = eligible["participant_id"].astype(str).str.strip()
    if eligible.participant_id.eq("").any():
        missing_ids = eligible.loc[eligible.participant_id.eq(""), "statement_id"].astype(str).tolist()[:10]
        base["reason"] = "Every M2RF training statement must have a stable participant_id; missing for: " + ", ".join(missing_ids)
        return base
    if not {"statement_id", "speaker_id"}.issubset(features.columns):
        base["reason"] = "Feature file must include statement_id and speaker_id."
        return base
    if features.statement_id.duplicated().any():
        base["reason"] = "Feature file must contain one row per statement_id for the statement-level modelling unit."
        return base

    # The thesis-aligned cohort is grouped by stable participant_id, not a
    # per-interview speaker label. This prevents the same participant being
    # split across partitions when speaker IDs differ between interviews.
    eligible["participant_group"] = eligible["participant_id"].astype(str).str.strip()
    data = eligible.merge(features, on=["statement_id", "speaker_id"], how="inner", validate="one_to_one")
    data = data[data.motive_label.isin(M2RF_DISPLAY)].copy()
    if data.empty:
        base["reason"] = "No motive-adjudicated statements matched the statement-level feature table."
        return base
    # Enforce the factual-status/motive ontology, preventing false-to-truth or
    # unverifiable-to-motive label leakage.
    aligned = (
        (data.motive_label.eq("truth") & data.label.eq("verified_truth"))
        | (data.motive_label.isin(["intentional_lie", "uncertain_unintentional_falsehood"]) & data.label.eq("verified_falsehood"))
    )
    if not aligned.all():
        base["reason"] = f"{int((~aligned).sum())} selected records have a motive label inconsistent with their factual evidence status. Correct adjudication before training."
        return base
    if data.groupby("motive_label").participant_group.nunique().reindex(M2RF_DISPLAY, fill_value=0).min() < min_groups_per_class:
        counts = data.groupby("motive_label").participant_group.nunique().reindex(M2RF_DISPLAY, fill_value=0)
        base["reason"] = f"Insufficient independent participants per motive class for an approximately 80:20 grouped holdout. Counts: {counts.to_dict()}; minimum is {min_groups_per_class}."
        base["participant_counts_by_class"] = {str(k): int(v) for k, v in counts.items()}
        return base

    labels = list(M2RF_DISPLAY)
    label_to_int = {label: i for i, label in enumerate(labels)}
    int_to_display = {i: M2RF_DISPLAY[label] for label, i in label_to_int.items()}
    data["target_code"] = data.motive_label.map(label_to_int).astype(int)

    # Five grouped folds create an approximately 20% held-out group partition.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(config["random_state"]))
    train_idx, test_idx = next(outer.split(data, data.target_code, groups=data.participant_group))
    train, test = data.iloc[train_idx].copy(), data.iloc[test_idx].copy()
    if set(train.participant_group) & set(test.participant_group):
        raise ResearchDataError("Participant leakage was detected across the approximately 80:20 outer split.")
    for class_code in range(3):
        if class_code not in set(train.target_code) or class_code not in set(test.target_code):
            raise ResearchDataError("The outer 80:20 participant-grouped split failed to represent all three motive classes in both partitions. Review class-by-participant distribution.")
    inner_cv, inner_splits, train_group_counts = _check_ten_fold_group_cv(
        train, "participant_group", "target_code", [0, 1, 2], int(config["random_state"])
    )

    features_35 = list(config["au_features"]) + list(config["liwc_features"])
    if len(config["au_features"]) != 17 or len(config["liwc_features"]) != 18:
        base["reason"] = "The configured primary M2RF feature schema must contain exactly 17 AU and 18 LIWC features."
        base["configured_au_count"] = len(config["au_features"])
        base["configured_liwc_count"] = len(config["liwc_features"])
        return base
    absent = [c for c in features_35 if c not in data.columns]
    if absent:
        base["reason"] = f"The original 35-feature FACS+LIWC fused data is incomplete. Missing features: {absent}"
        return base
    X_train = train[features_35].apply(pd.to_numeric, errors="coerce")
    X_test = test[features_35].apply(pd.to_numeric, errors="coerce")
    if X_train.isna().all().any():
        base["reason"] = "At least one of the 35 primary AU/LIWC features is entirely missing in the training partition."
        return base

    estimators, unavailable = _m2rf_benchmark_estimators(int(config["random_state"]))
    base.update({
        "status": "completed_with_benchmark_results",
        "split_protocol": "StratifiedGroupKFold with five outer participant-group folds; first fold reserved as the approximately 80:20 held-out participant test partition. All statements from each participant remain together.",
        "inner_cv_protocol": "Ten-fold StratifiedGroupKFold within training participants for hyperparameter selection.",
        "inner_cv_fold_count": 10,
        "train_statement_count": int(len(train)),
        "test_statement_count": int(len(test)),
        "train_participant_count": int(train.participant_group.nunique()),
        "test_participant_count": int(test.participant_group.nunique()),
        "train_participants": sorted(train.participant_group.astype(str).unique().tolist()),
        "test_participants": sorted(test.participant_group.astype(str).unique().tolist()),
        "participant_counts_by_class_train": train.groupby("motive_label").participant_group.nunique().to_dict(),
        "participant_counts_by_class_test": test.groupby("motive_label").participant_group.nunique().to_dict(),
        "feature_count": len(features_35),
        "feature_names": features_35,
        "optional_algorithms_unavailable": unavailable,
        "algorithms": {},
        "interpretation_warning": "This model predicts independently adjudicated motive-related research categories. It does not infer intent from facial expressions, establish guilt, or prove deception in a person.",
    })
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    for name in ["random_forest", "svm_rbf", "xgboost", "catboost", "lightgbm"]:
        for old in MODELS_DIR.glob(f"m2rf_motive__{name}__*.joblib"):
            old.unlink(missing_ok=True)

    for model_name, (estimator, grid, scale) in estimators.items():
        steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        pipeline = Pipeline(steps)
        search = GridSearchCV(
            pipeline, grid, scoring="f1_macro", cv=inner_cv,
            n_jobs=1, refit=True, error_score="raise",
        )
        try:
            search.fit(X_train, train.target_code, groups=train.participant_group)
            predicted_codes = search.best_estimator_.predict(X_test)
            actual_codes = test.target_code.to_numpy()
            report = classification_report(
                actual_codes, predicted_codes, labels=[0, 1, 2],
                target_names=[M2RF_DISPLAY[x] for x in labels],
                output_dict=True, zero_division=0,
            )
            precision, recall, f1, support = precision_recall_fscore_support(
                actual_codes, predicted_codes, labels=[0, 1, 2], zero_division=0,
            )
            metrics = {
                "accuracy": float(accuracy_score(actual_codes, predicted_codes)),
                "balanced_accuracy": float(balanced_accuracy_score(actual_codes, predicted_codes)),
                "macro_precision": float(np.mean(precision)),
                "macro_recall": float(np.mean(recall)),
                "macro_f1": float(np.mean(f1)),
                "weighted_f1": float(precision_recall_fscore_support(actual_codes, predicted_codes, labels=[0,1,2], average="weighted", zero_division=0)[2]),
                "per_class": report,
                "confusion_matrix": confusion_matrix(actual_codes, predicted_codes, labels=[0,1,2]).tolist(),
                "confusion_matrix_class_order": [M2RF_DISPLAY[x] for x in labels],
                "test_support": {M2RF_DISPLAY[label]: int(support[i]) for i, label in enumerate(labels)},
            }
            bundle = {
                "pipeline": search.best_estimator_,
                "variant": "original_17_au_plus_18_liwc",
                "model_name": model_name,
                "model_type": "m2rf_motive_multiclass_benchmark",
                "feature_names": features_35,
                "class_mapping": {i: M2RF_DISPLAY[label] for i, label in enumerate(labels)},
                "class_order": list(range(3)),
                "motive_label_mapping": label_to_int,
                "config": config,
                "evaluation": metrics,
                "grouped_cv_macro_f1": float(search.best_score_),
                "best_params": search.best_params_,
                "train_participants": base["train_participants"],
                "test_participants": base["test_participants"],
                "warning": base["interpretation_warning"],
            }
            bundle_path = MODELS_DIR / f"m2rf_motive__{model_name}__original_17_au_plus_18_liwc.joblib"
            joblib.dump(bundle, bundle_path)
            base["algorithms"][model_name] = {
                "status": "trained", "best_params": search.best_params_,
                "grouped_cv_macro_f1": float(search.best_score_),
                "metrics": metrics, "model_bundle": bundle_path.name,
            }
        except Exception as exc:
            base["algorithms"][model_name] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}

    if not any(v.get("status") == "trained" for v in base["algorithms"].values()):
        base["status"] = "not_trained"
        base["reason"] = "No multiclass benchmark completed. Check package installation, feature coverage and grouped data requirements."
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    try:
        saved = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    except Exception:
        saved = {}
    saved["m2rf_motive_multiclass_benchmark"] = base
    summary_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return base


def predict(bundle_path, feature_row, abstain_margin=None):
    bundle = joblib.load(bundle_path)
    cols = bundle["feature_names"]
    missing = [c for c in cols if c not in feature_row]
    if missing:
        raise ResearchDataError(f"Missing model features: {missing}")
    X = pd.DataFrame([{c: feature_row[c] for c in cols}]).apply(pd.to_numeric, errors="coerce")
    if X.isna().all(axis=1).iloc[0]:
        raise ResearchDataError("No usable feature values were supplied.")
    model = bundle["pipeline"]
    raw_pred = model.predict(X)[0]
    raw_key = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
    mapping = bundle.get("class_mapping", {})
    predicted_class = mapping.get(raw_key, mapping.get(str(raw_key), str(raw_key)))
    class_display = predicted_class
    if predicted_class == "verified_truth":
        class_display = "Predicted Truth"
    elif predicted_class == "verified_falsehood":
        class_display = "Predicted Falsehood"
    elif predicted_class == "indeterminate":
        class_display = "Predicted Indeterminate"
    elif predicted_class in {"truth", "intentional_lie", "uncertain_unintentional_falsehood"}:
        class_display = M2RF_DISPLAY[predicted_class]
    scores = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else None
    classes = list(getattr(estimator, "classes_", []))
    score_map = None
    if scores is not None:
        score_map = {}
        for i, value in enumerate(scores):
            key = classes[i] if i < len(classes) else i
            key = key.item() if hasattr(key, "item") else key
            name = mapping.get(key, mapping.get(str(key), str(key)))
            score_map[str(name)] = float(value)
    result = {
        "model_variant": bundle["variant"],
        "model_name": bundle["model_name"],
        "model_type": bundle.get("model_type", "binary_or_legacy"),
        "predicted_class": predicted_class,
        "predicted_class_display": class_display,
        "model_scores_uncalibrated": score_map,
        "abstain": False,
        "prediction_warning": "",
        "interpretation": "Model output is an exploratory statistical association, not a determination of truth, intent, credibility, guilt, or deception.",
    }
    if scores is not None and abstain_margin is not None:
        ordered_scores = np.sort(np.asarray(scores, dtype=float))
        margin = float(ordered_scores[-1] - ordered_scores[-2]) if len(ordered_scores) >= 2 else 1.0
        result["top_two_score_margin_uncalibrated"] = margin
        if margin < float(abstain_margin):
            # Do not rewrite the three-class Indeterminate category as a synonym
            # for model uncertainty. Preserve the predicted class and flag caution.
            result["abstain"] = True
            result["prediction_warning"] = "Low uncalibrated score separation; human review is required. The predicted class is retained as a model output, not a verified evidence label."
    return result
