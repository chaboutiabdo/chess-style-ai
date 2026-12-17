# chess_style_ai: recognise chess players by their playing style

The model is trained on the public chess.com games of 11 players.
Given an unseen game, it predicts **which of them played each side**, with probabilities and the reasons behind the guess.
Names, ratings, dates and links are never model inputs (see [docs/FEATURES.md](docs/FEATURES.md)).

**Try it online:** https://chaboutiabdo.github.io/chess-style-ai/
- Paste a chess.com game link or a PGN.
- Everything runs in your browser: the same Python code runs through [Pyodide](https://pyodide.org).

## Quick start

Python 3.10+.

```bash
pip install -r requirements.txt        # pinned versions (or: pip install -e .  -> adds the `chess-style-ai` command)
python -m chess_style_ai.main download user1 user2   # optional: fetch PGNs into chess-games/
python -m chess_style_ai.main build                  # PGN -> datasets (~13 min, all cores)
python -m chess_style_ai.main train                  # compare models -> output/reports/report.md (~17 min)
python -m chess_style_ai.main partial                # accuracy on the first 10/15/20/30 moves
python -m chess_style_ai.main predict game.pgn       # who played it? (--side, --moves N)
python -m chess_style_ai.main serve                  # website on http://127.0.0.1:8000: paste a chess.com link
python -m unittest discover tests                    # test suite
```

## Modules

| Module | Purpose |
|---|---|
| `config.py` | All paths, thresholds and constants |
| `main.py` | Command-line entry point |
| `preprocessing/download_chesscom.py` | Download a player's public games from the chess.com API |
| `preprocessing/pgn_loader.py` | Split PGN files into games, parse them, filter out non-standard games, game ids, time class |
| `preprocessing/dataset_builder.py` | One pass per game, producing `game_features.csv` + `position_features.csv.gz`; removes duplicates; assigns the chronological split |
| `features/walk.py` | Replays a game once; every feature reads the same plies |
| `features/board_metrics.py` | Pure functions on one board: material, pawn structure, center, outposts, phase, capture options |
| `features/position_features.py` | Dataset 2: one row per decision |
| `features/basic_features.py` … `opening_features.py` | Feature groups A–F and H (game-level aggregates) |
| `features/registry.py` | The only place that decides which columns may be model inputs |
| `training/prepare.py` | Split, class balance (cap + weights), NA filling, time-class normalisation, one-hot encoding |
| `training/models.py` | Random Forest, XGBoost, SVM |
| `training/evaluate.py` | Macro-F1, accuracy, top-3, confidence, per-player scores, confusion matrix |
| `training/train.py` | Model comparison, feature-group ablations, permutation importance, saves the best model |
| `prediction/predict_game.py` | Predicts each side of a PGN (works on anonymised games too), with explanations |
| `prediction/predict_partial_game.py` | Scores the saved model on test games cut to their first N moves |
| `web/index.html` | The website: paste a chess.com link or PGN; shows every player's percentage for each side |
| `web/server.py` | Local backend for the website (`serve`) |
| `web/engine.py` + `web/model.json` | The trained XGBoost trees as JSON, plus a numpy evaluator, so the site runs without a server (GitHub Pages) |

## How the evaluation stays honest

- **Test set:** each player's **newest 20%** of games. The model only learns from older games.
- **Balance:** training is capped at 5,000 games per player and weighted. The test set is never changed.
- **Headline metric:** macro-F1, so every player counts equally.
- **Time control:** features are standardised within each time control, so the model can't identify someone just because they play bullet.
- **Openings:** excluded by default. A separate experiment measures how much they add.

## Results (11 players, test = newest 20% of each player's games)

| Model | Macro-F1 | Accuracy | Top-3 |
|---|---|---|---|
| **XGBoost** | **0.394** | 0.655 | 0.847 |
| Random Forest | 0.324 | | |
| SVM (RBF) | 0.322 | | |
| Majority-class baseline | 0.059 | | |

- Openings excluded. Adding them raises macro-F1 to 0.535, and openings alone reach 0.422, so repertoire is a strong signal.
- The first 15 moves already give 0.409, about the same as the full game (0.384).
- Most useful features: share of fast moves, average think time, endgame type, pawn chains.
- Full report: `output/reports/report.md`, created by `train`.

## Limitations

- **Small closed set.** The model always picks one of the known players and cannot say "none of them".
- **Overconfident.** The probabilities are not calibrated.
- **Clock features matter a lot.** Games without `%clk` comments are noticeably harder to classify.
- **Uneven players.** Players with few games, or with games mostly in one time control, are recognised much less reliably.
- **No engine.** All features are rule-based, with no Stockfish, so move quality is not measured.

## Data and privacy

- Raw games (`chess-games/`) and generated files (`output/`) are **not** in the repository; see `.gitignore`.
- Rebuild them with `download` (public chess.com API) and `build`.
- Test fixtures use a real public game (abwnwas vs weli55) as a known example.

## Development

```bash
python -m unittest discover tests      # 94 tests, about 5 s
ruff check . && ruff format --check .  # lint/format settings are in pyproject.toml
```

## Website: local and online

- **Locally:** `python -m chess_style_ai.main serve` starts the site. A link is resolved on the server: the game page gives the usernames, and their monthly archives give the PGN with clocks.
- **Online (GitHub Pages):** the site has no server.
  - The page loads Pyodide and installs `python-chess`, then runs this package to extract features.
  - The model comes from `web/model.json`. It gives the same probabilities as the XGBoost model (to within 1e-6), and `tests/test_web.py` checks this.
  - Browsers can't read chess.com's game page, so a link is matched by searching the known players' last 6 months of games, or every game of a username you type in.
  - `train` regenerates `model.json`. Each push to `main` redeploys the site (`.github/workflows/pages.yml`).
