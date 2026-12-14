"""Read the trusted pipeline and score validated customer profiles."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "Telco-Customer-Churn.csv"
REPORT = ROOT / "Power_BI_Churn_Predictions.pbix"
BANDS = ["Below Threshold", "Moderate Risk", "High Risk", "Very High Risk"]


def load_metadata() -> dict:
    """Validate the contract before accepting any inputs."""
    meta = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf8"))
    names = meta["required_features"]
    if (len(set(names)) != len(names) or len(names) != meta["number_of_features"]
            or {"Churn", "customerID"}.intersection(names)
            or meta["target_classes"]["1"] != "Churn"
            or not 0 < meta["decision_threshold"] < 0.5):
        raise ValueError("Incompatible model metadata.")
    return meta


def positive_index(classes: np.ndarray) -> int:
    """Resolve churn by class label, including for SHAP's output axis."""
    labels = list(classes)
    if sorted(labels) != [0, 1]:
        raise ValueError("Expected two binary classes.")
    return labels.index(1)


def load_model(meta: dict) -> Pipeline:
    """Only load the existing local artifact, never a user-supplied path."""
    model = joblib.load(ROOT / "models/churn_model.joblib")
    if list(model.feature_names_in_) != meta["required_features"]:
        raise ValueError("Pipeline schema differs from metadata.")
    positive_index(model.named_steps["classifier"].classes_)
    return model


def classify(scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """Apply the optimized cutoff to unrounded probabilities."""
    flagged = scores >= threshold
    return pd.DataFrame({
        "ChurnProbability": scores,
        "Classification": np.where(flagged, "Flagged", "Below Threshold"),
        "RiskBand": np.select(
            [scores >= .75, scores >= .50, flagged],
            [BANDS[3], BANDS[2], BANDS[1]], default=BANDS[0]),
    })


def predict(model: Pipeline, features: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return scores keyed by customer ID, keeping source order for ties."""
    if features.empty or not features.index.is_unique:
        raise ValueError("Expected valid, uniquely indexed customer rows.")
    probabilities = model.predict_proba(features.loc[:, model.feature_names_in_])
    if (probabilities.shape != (len(features), 2) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Invalid probability output.")
    result = classify(probabilities[:, positive_index(model.classes_)], threshold)
    result.index = features.index.rename("customerID")
    return result.sort_values("ChurnProbability", ascending=False, kind="stable")
