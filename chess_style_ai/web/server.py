"""Local website: paste a chess.com game link (or a PGN) -> who played each side.

Run: python -m chess_style_ai.main serve   then open http://127.0.0.1:8000
Standard library only (http.server). Uses web/model.json, exactly like the online version.
"""

import json
import traceback
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from chess_style_ai.prediction.predict_game import predict_pgn
from chess_style_ai.preprocessing.download_chesscom import game_pgn
from chess_style_ai.web import engine

PAGE = Path(__file__).with_name("index.html")
MAX_BODY = 1_000_000  # bytes; a PGN of one game is a few kB


def analyse(text, bundle):
    """Link or PGN text -> {"source", "pgn", "games": predict_pgn(...) with every player ranked}."""
    text = text.strip()
    if not text:
        raise ValueError("paste a chess.com game link or a PGN")
    source = "pasted PGN"
    if text.startswith("http"):
        text, source = game_pgn(text), "chess.com"
    return {"source": source, "pgn": text, "games": predict_pgn(text, bundle, top=len(bundle["classes"]))}


class Handler(BaseHTTPRequestHandler):
    bundle = None  # set by serve()

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, default=float).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/api/players":
            meta = self.bundle["prepare_meta"]
            self._send(200, {"players": self.bundle["classes"], "train_games": meta.get("train_games", {})})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, {"error": "not found"})
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_BODY:
            return self._send(413, {"error": "input too large"})
        try:
            text = json.loads(self.rfile.read(size) or b"{}").get("input", "")
            self._send(200, analyse(str(text), self.bundle))
        except (ValueError, LookupError) as e:  # bad input / game not found
            self._send(400, {"error": str(e)})
        except (urllib.error.URLError, RuntimeError) as e:
            self._send(502, {"error": f"chess.com could not be reached: {e}"})
        except Exception:  # never leak a stack trace to the page
            traceback.print_exc()
            self._send(500, {"error": "internal error, see the server console"})


def serve(host="127.0.0.1", port=8000):
    Handler.bundle = engine.load()  # web/model.json: same answers as the XGBoost model, same as online
    print(f"Model loaded ({len(Handler.bundle['classes'])} players). Open http://{host}:{port}")
    # ponytail: single-threaded server, one request at a time; fine for a local tool
    HTTPServer((host, port), Handler).serve_forever()
