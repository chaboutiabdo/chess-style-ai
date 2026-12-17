"""The three model families compared (spec section 8). Fixed seeds -> reproducible.

Every factory returns an UNFITTED estimator; fit_model() passes sample_weight
correctly (an SVM pipeline needs it routed to its last step).
Hyper-parameters are sensible defaults, not tuned yet: tuning comes after we
know which features carry signal.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 0


def random_forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED)


def xgboost():
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        eval_metric="mlogloss",
    )


def svm():
    # SVMs need scaled inputs; trees do not. probability=True gives predict_proba.
    return Pipeline(
        [("scale", StandardScaler()), ("svc", SVC(C=3, gamma="scale", probability=True, random_state=SEED))]
    )


MODELS = {"random_forest": random_forest, "xgboost": xgboost, "svm": svm}


def fit_model(model, X, y, sample_weight):
    """Fit with per-row weights (class balance)."""
    if isinstance(model, Pipeline):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)
