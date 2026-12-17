"""Run the trained model without xgboost/joblib, e.g. in the browser (Pyodide).

export(): saved bundle -> web/model.json (trees as flat arrays + everything predict_pgn needs).
load():   model.json -> a bundle that predict_game.predict_pgn accepts unchanged.
"""

import json
from pathlib import Path

import numpy as np

MODEL_JSON = Path(__file__).with_name("model.json")


class TreeModel:
    """Multi-class XGBoost (multi:softprob) evaluated from its raw trees. Tree i belongs to class i % k;
    a node goes left when x < threshold (missing -> default side); a leaf's value is its threshold slot."""

    def __init__(self, trees, base_score):
        self.trees = trees  # [[left, right, feature, threshold, default_left], ...]
        self.base = np.array(base_score, dtype=float)

    def predict_proba(self, X):
        out = []
        for x in np.asarray(X, dtype=np.float32):
            margin = self.base.copy()
            for i, (left, right, feat, thr, dleft) in enumerate(self.trees):
                n = 0
                while left[n] != -1:
                    v = x[feat[n]]
                    go_left = dleft[n] if v != v else v < thr[n]
                    n = left[n] if go_left else right[n]
                margin[i % len(self.base)] += thr[n]
            e = np.exp(margin - margin.max())
            out.append(e / e.sum())
        return np.array(out)


def export(bundle, path=MODEL_JSON):
    """Write the joblib bundle (XGBoost model) as JSON."""
    raw = json.loads(bytes(bundle["model"].get_booster().save_raw("json")))
    learner = raw["learner"]
    assert learner["objective"]["name"] == "multi:softprob", "only the XGBoost model can be exported"
    f32 = lambda xs: [float(f"{v:.9g}") for v in np.asarray(xs, dtype=np.float32)]  # noqa: E731
    trees = [
        [
            t["left_children"],
            t["right_children"],
            t["split_indices"],
            f32(t["split_conditions"]),
            t["default_left"],
        ]
        for t in learner["gradient_booster"]["model"]["trees"]
    ]
    base = json.loads(learner["learner_model_param"]["base_score"])
    doc = {
        "trees": trees,
        "base_score": base if isinstance(base, list) else [base] * len(bundle["classes"]),
        "classes": list(bundle["classes"]),
        "features": list(bundle["features"]),
        "prepare_meta": bundle["prepare_meta"],
        "profiles": {k: f32(v) for k, v in bundle["profiles"].items()},
        "importance": {k: float(v) for k, v in bundle["importance"].items()},
    }
    path.write_text(json.dumps(doc, separators=(",", ":"), default=list), encoding="utf-8")
    return path


def load(path=MODEL_JSON, text=None):
    d = json.loads(text if text is not None else Path(path).read_text(encoding="utf-8"))
    d["model"] = TreeModel(d.pop("trees"), d.pop("base_score"))
    d["profiles"] = {k: np.array(v) for k, v in d["profiles"].items()}
    return d
