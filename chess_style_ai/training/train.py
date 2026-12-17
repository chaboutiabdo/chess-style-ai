"""Train and evaluate the player classifier (spec phases 5-6).

Runs, in order, on the chronological split (test = each player's newest 20%):
  1. Model comparison  : Random Forest vs XGBoost vs SVM on all style groups
                         (+ a majority-class baseline for reference).
  2. Feature ablation  : the best model on different feature groups, including
                         with / without openings (style vs repertoire), without
                         time-class normalisation, and on rapid games only.
                         Plus the best model's score inside each time class.
  3. Importance        : permutation importance (drop in macro-F1 when one
                         feature is shuffled) on the test set.
  4. Saves the best model to output/models/best_model.joblib (+ web/model.json for the website).
     With all_games=[players], that saved model is refit with those players' TEST games added
     (e.g. a player with few games). The evaluation above is unchanged: it never sees them.

Outputs: output/reports/  model_comparison.csv, ablation.csv, importance.csv,
         per_player_<model>.csv, confusion_<model>.png, report.md
"""

import csv
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from chess_style_ai import config
from chess_style_ai.features import registry
from chess_style_ai.training import evaluate as E
from chess_style_ai.training import models as M
from chess_style_ai.training import prepare as P

STYLE = registry.DEFAULT_GROUPS
STRATEGIC = ["basic", "trading", "minor_pieces", "pawn_structure", "center", "endgame"]
# label -> (groups, normalize by time class?, only these time classes)
ABLATIONS = {
    "basic only": (["basic"], True, None),
    "basic + clock": (["basic", "clock"], True, None),
    "strategic, no clock": (STRATEGIC, True, None),
    "all style (default)": (STYLE, True, None),
    "all style, NOT normalised by time class": (STYLE, False, None),
    "all style, rapid games only": (STYLE, True, {"rapid"}),
    "all style + opening": (STYLE + ["opening"], True, None),
    "opening only": (["opening"], True, None),
}
TREE_MODELS = ["xgboost", "random_forest"]


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def matrices(rows, groups, normalize=True, time_classes=None):
    """prepare() -> numpy arrays. Labels are ints in alphabetical player order.
    time_classes: keep only games of these time classes (train and test)."""
    if time_classes:
        rows = [r for r in rows if r["time_class"] in time_classes]
    train, test, meta = P.prepare(rows, groups, normalize=normalize)
    classes = sorted(meta["class_weights"], key=str.lower)
    idx = {c: i for i, c in enumerate(classes)}
    feats = meta["features"]
    return {
        "X_train": np.array([[r[f] for f in feats] for r in train], dtype=float),
        "y_train": np.array([idx[r["player"]] for r in train]),
        "w_train": np.array([r["sample_weight"] for r in train], dtype=float),
        "X_test": np.array([[r[f] for f in feats] for r in test], dtype=float),
        "y_test": np.array([idx[r["player"]] for r in test]),
        "tc_test": np.array([r["time_class"] for r in _test_rows(rows, test)]),
        "classes": classes,
        "features": feats,
        "meta": meta,
    }


def _test_rows(rows, test_out):
    """Original rows of the encoded test rows (same order), for their time class."""
    by_key = {(r["game_id"], r["player"]): r for r in rows if r["split"] == "test"}
    return [by_key[(t["game_id"], t["player"])] for t in test_out]


def profiles(d):
    """player -> mean encoded (time-class normalised) feature vector of their TRAIN games.
    Used to explain predictions: which unusual habits of a game match a player."""
    return {c: d["X_train"][d["y_train"] == i].mean(axis=0) for i, c in enumerate(d["classes"])}


def fit_predict(name, d):
    """Fit model `name` on train, return (model, test probabilities, seconds)."""
    t = time.time()
    model = M.fit_model(M.MODELS[name](), d["X_train"], d["y_train"], d["w_train"])
    return model, model.predict_proba(d["X_test"]), time.time() - t


def group_of(feature):
    base = feature.split("=")[0]  # one-hot columns look like "first4=e4 e5 ..."
    return next(g for g, cols in registry.FEATURE_GROUPS.items() if base in cols)


def md_table(df, floats=3):
    """DataFrame -> markdown table (no extra dependency)."""

    def fmt(v):
        return f"{v:.{floats}f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(model_names=None, out_dir=config.OUTPUT_DIR, all_games=()):
    model_names = model_names or list(M.MODELS)
    rep = out_dir / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)
    rows = load_rows(out_dir / "game_features.csv")
    data = matrices(rows, STYLE)
    classes = data["classes"]
    print(f"train={len(data['y_train'])} test={len(data['y_test'])} features={len(data['features'])}")

    # 1. model comparison ------------------------------------------------------
    results = [
        {
            "model": "majority baseline",
            **E.majority_baseline(data["y_train"], data["y_test"], len(classes)),
            "seconds": 0.0,
        }
    ]
    fitted = {}
    for name in model_names:
        model, proba, secs = fit_predict(name, data)
        fitted[name] = (model, proba)
        results.append({"model": name, **E.metrics(data["y_test"], proba), "seconds": round(secs, 1)})
        E.per_player(data["y_test"], proba, classes).to_csv(rep / f"per_player_{name}.csv", index=False)
        E.plot_confusion(
            data["y_test"],
            proba,
            classes,
            rep / f"confusion_{name}.png",
            f"{name}: all style features (test = newest 20%)",
        )
        print(
            f"  {name:<14} macro-F1={results[-1]['macro_f1']:.3f} "
            f"acc={results[-1]['accuracy']:.3f} ({secs:.0f}s)"
        )
    comparison = pd.DataFrame(results)
    comparison.to_csv(rep / "model_comparison.csv", index=False)
    best = max(model_names, key=lambda n: comparison.loc[comparison.model == n, "macro_f1"].item())
    print(f"best model: {best}")

    # 2. feature-group ablation with the best model ------------------------------
    ablation = []
    for label, (groups, normalize, tcs) in ABLATIONS.items():
        default = groups == STYLE and normalize and not tcs
        d = data if default else matrices(rows, groups, normalize, tcs)
        proba = fitted[best][1] if default else fit_predict(best, d)[1]
        ablation.append(
            {
                "features": label,
                "n_features": len(d["features"]),
                "test_games": len(d["y_test"]),
                **E.metrics(d["y_test"], proba),
            }
        )
        print(f"  {label:<22} macro-F1={ablation[-1]['macro_f1']:.3f}")
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(rep / "ablation.csv", index=False)

    # 2b. best model inside each time class (does it work when time control is equal?)
    proba = fitted[best][1]
    per_tc = pd.DataFrame(
        [
            {
                "time_class": tc,
                "test_games": int((data["tc_test"] == tc).sum()),
                "players_present": len(set(data["y_test"][data["tc_test"] == tc])),
                **E.metrics(data["y_test"][data["tc_test"] == tc], proba[data["tc_test"] == tc]),
            }
            for tc in sorted(set(data["tc_test"]))
        ]
    )
    per_tc.to_csv(rep / "per_time_class.csv", index=False)

    # 3. permutation importance (tree model: SVM prediction is too slow to repeat 300x)
    imp_name = (
        best
        if best in TREE_MODELS
        else max(
            (n for n in model_names if n in TREE_MODELS),
            key=lambda n: comparison.loc[comparison.model == n, "macro_f1"].item(),
            default=best,
        )
    )
    imp = permutation_importance(
        fitted[imp_name][0],
        data["X_test"],
        data["y_test"],
        scoring="f1_macro",
        n_repeats=5,
        random_state=M.SEED,
    )
    importance = pd.DataFrame(
        {
            "feature": data["features"],
            "group": [group_of(f) for f in data["features"]],
            "importance": imp.importances_mean,
            "std": imp.importances_std,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(rep / "importance.csv", index=False)
    by_group = (
        importance.groupby("group", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )

    # 4. save the best model with everything needed to use it later -------------
    final, final_model = data, fitted[best][0]
    if all_games:
        unknown = set(all_games) - set(classes)
        assert not unknown, f"unknown players: {unknown}"
        moved = [{**r, "split": "train"} if r["player"] in all_games else r for r in rows]
        final = matrices(moved, STYLE)
        final_model = M.fit_model(M.MODELS[best](), final["X_train"], final["y_train"], final["w_train"])
        print(f"saved model refit with all games of {', '.join(all_games)}: train={len(final['y_train'])}")
    bundle = {
        "model": final_model,
        "model_name": best,
        "classes": classes,
        "features": final["features"],
        "prepare_meta": {**final["meta"], "all_games": list(all_games)},
        "profiles": profiles(final),
        "importance": dict(zip(importance.feature, importance.importance, strict=False)),
    }
    joblib.dump(bundle, out_dir / "models" / "best_model.joblib")
    if best == "xgboost":  # the website runs this copy (web/model.json) without xgboost
        from chess_style_ai.web import engine

        engine.export(bundle)

    # 5. human-readable report ----------------------------------------------------
    pp = pd.read_csv(rep / f"per_player_{best}.csv")
    cols = [
        "model",
        "macro_f1",
        "accuracy",
        "top3_accuracy",
        "macro_precision",
        "macro_recall",
        "mean_conf_correct",
        "mean_conf_wrong",
        "seconds",
    ]
    report = [
        "# Player identification: model round 1",
        "",
        f"Train {len(data['y_train'])} games (capped + weighted), test {len(data['y_test'])} games "
        "(each player's newest 20%, never balanced). Headline metric: macro-F1 "
        f"(every player counts equally). {len(classes)} players -> random guessing ≈ {1 / len(classes):.3f}.",
        "",
        "## 1. Model comparison (all style features, normalised by time class, no openings)",
        "",
        md_table(comparison[cols]),
        "",
        f"Best: **{best}**. Confusion matrices: `confusion_<model>.png`.",
        "",
        f"## 2. Per player ({best})",
        "",
        md_table(pp),
        "",
        f"## 3. Inside each time class ({best}, all style features)",
        "",
        "Scores on test games of one time control only: here the time control cannot give the player away.",
        "",
        md_table(
            per_tc[["time_class", "test_games", "players_present", "macro_f1", "accuracy", "top3_accuracy"]]
        ),
        "",
        f"## 4. Feature groups ({best})",
        "",
        "If 'opening only' or '+ opening' is far above 'all style', the model leans on repertoire.",
        "",
        md_table(ablation[["features", "n_features", "test_games", "macro_f1", "accuracy", "top3_accuracy"]]),
        "",
        f"## 5. What identifies players (permutation importance, {imp_name})",
        "",
        "Drop in test macro-F1 when the feature is shuffled. Group totals:",
        "",
        md_table(by_group, 4),
        "",
        "Top 20 features:",
        "",
        md_table(importance.head(20)[["feature", "group", "importance", "std"]], 4),
        "",
    ]
    if all_games:
        report += [
            "## 6. Saved model",
            "",
            "The saved model (used by `predict` and the website) was refit with ALL games of "
            f"{', '.join(all_games)}, including their test games. "
            "The scores above come from the model that never saw those games.",
            "",
        ]
    (rep / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"report -> {rep / 'report.md'}")
    return comparison, ablation, importance
