"""Local Random Forest explanations on the positive probability scale."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from inference import positive_index

if TYPE_CHECKING:
    from shap import TreeExplainer


@dataclass
class Explanation:
    base: float
    contributions: pd.Series


def build_explainer(model: Pipeline) -> "TreeExplainer":
    """Import SHAP only when an explanation is requested."""
    from shap import TreeExplainer
    return TreeExplainer(model.named_steps["classifier"])


def feature_groups(pre: ColumnTransformer) -> list[str]:
    """Match each exact output name to its source, without splitting category text."""
    mapping = {}
    for block, transformer, columns in pre.transformers_:
        for i, source in enumerate(columns):
            names = [source]
            if hasattr(transformer, "categories_"):
                names = [f"{source}_{choice}" for choice in transformer.categories_[i]]
            for name in names:
                key = f"{block}__{name}"
                if key in mapping:
                    raise ValueError("Ambiguous transformed feature.")
                mapping[key] = source
    outputs = pre.get_feature_names_out()
    if (len(outputs) != len(mapping) or set(outputs) != set(mapping)
            or set(mapping.values()) != set(pre.feature_names_in_)):
        raise ValueError("Incomplete feature mapping.")
    return [mapping[name] for name in outputs]


def explain(model: Pipeline, explainer: "TreeExplainer", profile: pd.DataFrame,
            score: float) -> Explanation:
    """Explain exactly one profile and reconcile it with the displayed score."""
    if len(profile) != 1:
        raise ValueError("Select a single profile.")
    pre = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]
    target = positive_index(classifier.classes_)
    groups = feature_groups(pre)
    matrix = pre.transform(profile)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    if matrix.shape != (1, len(groups)) or classifier.n_features_in_ != len(groups):
        raise ValueError("Unexpected preprocessing dimensions.")
    values = np.asarray(explainer.shap_values(matrix))
    bases = np.asarray(explainer.expected_value)
    if values.shape != (1, len(groups), 2) or bases.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("Invalid SHAP class or feature dimensions.")
    signed = pd.Series(values[0, :, target], index=groups)
    grouped = signed.groupby(level=0, sort=False).sum().reindex(pre.feature_names_in_)
    base = float(bases[target])
    if not np.isclose(base + grouped.sum(), score, atol=1e-6, rtol=0):
        raise ValueError("SHAP contributions do not reconcile with the model score.")
    return Explanation(base, grouped)
