"""
Learning Gap Detection System — Local Web Server
Run: python server.py  →  opens at http://localhost:5000
"""

import json
import http.server
import socketserver
import urllib.parse
import os
import webbrowser
import threading
import numpy as np
from sklearn.tree import DecisionTreeClassifier

PORT = 5000

# ── Train Decision Tree once at startup ──────────────────────────────────────
def build_model():
    X = np.array([
        [10,0],[20,1],[30,2],[45,3],[15,4],[25,0],[40,1],[35,2],[48,3],[5,4],
        [50,0],[55,1],[60,2],[65,3],[70,4],[52,0],[58,1],[63,2],[67,3],[72,4],
        [75,0],[80,1],[85,2],[90,3],[95,4],[76,0],[82,1],[88,2],[92,3],[100,4],
    ])
    y = np.array([0]*10 + [1]*10 + [2]*10)
    m = DecisionTreeClassifier(random_state=42)
    m.fit(X, y)
    return m

MODEL = build_model()

LABELS = {0: "Weak", 1: "Average", 2: "Strong"}
ADVICE = {
    0: ["Revisit textbook fundamentals from scratch",
        "Solve 10 practice problems daily",
        "Watch Khan Academy / YouTube tutorials",
        "Request extra help sessions from your teacher"],
    1: ["Attempt past-year exam papers",
        "Work on timed problem sets",
        "Find a study partner for peer revision",
        "Focus on the specific chapters you find tricky"],
    2: ["Try advanced / olympiad-level problems",
        "Help classmates — teaching reinforces your own knowledge",
        "Explore related topics to broaden understanding",
        "Aim for consistency across all subjects"],
}

def classify(mark, idx):
    feat = np.array([[mark, idx % 5]])
    return int(MODEL.predict(feat)[0])

def analyze(subjects_data):
    results = []
    for i, s in enumerate(subjects_data):
        label = classify(s["mark"], i)
        results.append({
            "subject": s["subject"],
            "mark": s["mark"],
            "label": label,
            "text": LABELS[label],
            "advice": ADVICE[label],
        })
    avg = sum(r["mark"] for r in results) / len(results)
    overall = classify(avg, 0)
    return {"results": results, "average": round(avg, 1),
            "overall_label": overall, "overall_text": LABELS[overall]}

# ── HTTP Handler ──────────────────────────────────────────────────────────────
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # silence default logging

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.serve_file("index.html", "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/analyze":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            data = json.loads(body)
            result = analyze(data["subjects"])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
        else:
            self.send_error(404)

    def serve_file(self, filename, ctype):
        path = os.path.join(os.path.dirname(__file__), filename)
        with open(path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(content)

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═"*52)
    print("     Learning Gap Detection System")
    print(f"     Running at  →  http://localhost:{PORT}")
    print("   Press Ctrl-C to stop")
    print("═"*52 + "\n")

    def open_browser():
        import time; time.sleep(0.8)
        webbrowser.open(f"http://localhost:{PORT}")

    threading.Thread(target=open_browser, daemon=True).start()

    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  Server stopped. Goodbye!\n")
