"""
Fake News Detector - Local API Server
Run with: python server.py
Requires: tensorflow (pip install tensorflow), numpy
"""

import json
import pickle
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH     = "fake_news_bilstm_glove.keras"
TOKENIZER_PATH = "tokenizer.pkl"
CONFIG_PATH    = "model_config.json"
PORT           = 5050

# ── Load assets at startup ───────────────────────────────────────────────────
print("Loading config...")
with open(CONFIG_PATH) as f:
    cfg = json.load(f)
THRESHOLD = cfg["threshold"]   # 0.66
MAX_LEN   = cfg["max_len"]     # 500

print("Loading tokenizer...")
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

print("Loading model...")
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
model = load_model(MODEL_PATH)
print(f"✓ Ready on http://localhost:{PORT}")


def predict(text: str) -> dict:
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prob = float(model.predict(padded, verbose=0)[0][0])
    label = "FAKE" if prob >= THRESHOLD else "REAL"
    confidence = prob if label == "FAKE" else 1 - prob
    return {"label": label, "probability": round(prob, 4), "confidence": round(confidence * 100, 1)}


# ── HTTP handler ─────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silence default logging

    def send_json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json(200, {})

    def do_POST(self):
        if urlparse(self.path).path != "/predict":
            self.send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
            text = data.get("text", "").strip()
            if not text:
                self.send_json(400, {"error": "No text provided"})
                return
            result = predict(text)
            print(f"[predict] {result['label']} ({result['confidence']}%) — {text[:60]}...")
            self.send_json(200, result)
        except Exception as e:
            self.send_json(500, {"error": str(e)})


if __name__ == "__main__":
    server = HTTPServer(("localhost", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
