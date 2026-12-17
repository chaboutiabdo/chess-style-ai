"""Turn output/game_features.csv into model-ready files (no model is trained here).

  output/train.csv      player, game_id, fold, sample_weight, <features>
  output/test.csv       player, game_id, <features>
  output/features.json  groups used, feature list, encoding, class weights

Rules
- Split: the chronological `split` column from dataset_builder (latest 20% per
  player = test). The test set is never balanced or changed.
- Inputs: only registry.FEATURE_GROUPS columns for the chosen groups
  (default: everything except "opening"). Labels, ids, META, SEQ never enter.
- Balance (train only): cap MAX_PER_PLAYER rows per player (deterministic, by
  sha1(game_id)), then sample_weight = n / (n_players * n_player) so every
  player has equal total weight. Score with macro-F1, not accuracy.
- Encoding (learned on train only): numeric NA -> train median;
  categorical (opening group) -> one-hot of the TOP_CATEGORIES most common + "_other".
- Time-control normalisation (default on): every numeric feature becomes
  (value - mean of its time class) / std of its time class, using train games of
  ALL players. A bullet game is then compared with other bullet games, so the
  model cannot identify someone just by the time control they like to play.
- `fold` is kept in train.csv for group-aware cross-validation (rows of one game share it).
"""

import csv
import hashlib
import json
import statistics
from collections import Counter

from chess_style_ai import config
from chess_style_ai.features import registry


def cap_per_player(rows, cap=config.MAX_PER_PLAYER):
    """Keep at most `cap` rows per player, chosen by sha1(game_id) (deterministic)."""

    def key(r):
        return hashlib.sha1(r["game_id"].encode("utf-8")).hexdigest()

    kept, taken = [], Counter()
    for r in sorted(rows, key=key):
        if taken[r["player"]] < cap:
            taken[r["player"]] += 1
            kept.append(r)
    return sorted(kept, key=lambda r: (r["player"], r["game_id"]))


def class_weights(rows):
    """player -> n / (n_players * n_player): equal total weight per player."""
    counts = Counter(r["player"] for r in rows)
    return {p: round(len(rows) / (len(counts) * n), 6) for p, n in sorted(counts.items())}


def _missing(v):
    return v is None or v == config.NA


def fit_encoding(train, columns, top=config.TOP_CATEGORIES, normalize=True):
    """Learn from TRAIN only: NA fill values, categorical vocabularies and,
    if normalize, per-time-class mean/std of every numeric column."""
    fill, vocab = {}, {}
    for c in columns:
        if c in registry.CATEGORICAL:
            vocab[c] = [v for v, _ in Counter(r[c] for r in train).most_common(top)]
        else:
            vals = [float(r[c]) for r in train if not _missing(r[c])]
            fill[c] = statistics.median(vals) if vals else 0.0
    enc = {"fill": fill, "vocab": vocab, "tc_stats": {}}
    if normalize:
        by_tc = {}
        for r in train:
            by_tc.setdefault(r["time_class"], []).append(r)
        for tc, rs in sorted(by_tc.items()):
            enc["tc_stats"][tc] = {}
            for c in fill:
                vals = [fill[c] if _missing(r[c]) else float(r[c]) for r in rs]
                sd = statistics.pstdev(vals)
                enc["tc_stats"][tc][c] = (statistics.fmean(vals), sd if sd > 0 else 1.0)
    return enc


def feature_names(columns, enc):
    names = []
    for c in columns:
        if c in registry.CATEGORICAL:
            names += [f"{c}={v}" for v in enc["vocab"][c]] + [f"{c}=_other"]
        else:
            names.append(c)
    return names


def encode(row, columns, enc):
    """One game row -> list of floats in feature_names() order.
    Values may be CSV strings ('NA' = missing) or Python values (None = missing)."""
    stats = enc["tc_stats"].get(row.get("time_class"))
    if enc["tc_stats"] and stats is None:
        raise ValueError(f"no normalisation stats for time class {row.get('time_class')!r}")
    out = []
    for c in columns:
        if c in registry.CATEGORICAL:
            vocab = enc["vocab"][c]
            out += [float(row[c] == v) for v in vocab] + [float(row[c] not in vocab)]
        else:
            v = enc["fill"][c] if _missing(row[c]) else float(row[c])
            if stats:
                mean, sd = stats[c]
                v = (v - mean) / sd
            out.append(v)
    return out


def prepare(rows, groups=None, cap=config.MAX_PER_PLAYER, top=config.TOP_CATEGORIES, normalize=True):
    """Game rows (strings, as read from CSV) -> (train_out, test_out, meta)."""
    groups = groups or registry.DEFAULT_GROUPS
    unknown = set(groups) - set(registry.FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    columns = [c for g in groups for c in registry.FEATURE_GROUPS[g]]

    train = cap_per_player([r for r in rows if r["split"] == "train"], cap)
    test = [r for r in rows if r["split"] == "test"]
    enc = fit_encoding(train, columns, top, normalize)
    weights = class_weights(train)
    names = feature_names(columns, enc)

    train_out = [
        {
            "player": r["player"],
            "game_id": r["game_id"],
            "fold": r["fold"],
            "sample_weight": weights[r["player"]],
            **dict(zip(names, encode(r, columns, enc), strict=False)),
        }
        for r in train
    ]
    test_out = [
        {
            "player": r["player"],
            "game_id": r["game_id"],
            **dict(zip(names, encode(r, columns, enc), strict=False)),
        }
        for r in test
    ]
    meta = {
        "groups": list(groups),
        "columns": columns,
        "features": names,
        "normalize": normalize,
        **enc,
        "class_weights": weights,
        "train_games": dict(Counter(r["player"] for r in train)),  # after the cap; shown on the website
        "max_per_player": cap,
        "test_fraction": config.TEST_FRACTION,
    }
    return train_out, test_out, meta


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(groups=None, out_dir=config.OUTPUT_DIR):
    with open(out_dir / "game_features.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train, test, meta = prepare(rows, groups)
    _write_csv(out_dir / "train.csv", train)
    _write_csv(out_dir / "test.csv", test)
    (out_dir / "features.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    tr, te = Counter(r["player"] for r in train), Counter(r["player"] for r in test)
    print(f"groups: {', '.join(meta['groups'])}")
    print(f"{'player':<20}{'train':>7}{'weight':>9}{'test':>7}")
    for p in sorted(tr, key=str.lower):
        print(f"{p:<20}{tr[p]:>7}{meta['class_weights'][p]:>9.3f}{te[p]:>7}")
    print(f"train={len(train)} test={len(test)} features={len(meta['features'])}")
