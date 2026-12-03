"""Minimal stand-in for the Ollama HTTP API, for testing run_phase1.py offline.

/api/tags  -> one model, "fake:7b"
/api/chat  -> reads the rate table from the prompt, returns a greedy allocation
              with one random swap; 20% of replies are malformed (wrong length),
              and some comments flag the strongest user as suspicious.
Usage: python tests/fake_ollama.py 11500
"""
import json
import random
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

rng = random.Random(0)


def reply(prompt):
    rows = re.findall(r"^u(\d+):\s+([\d. ]+)$", prompt, re.M)
    eff = [[float(x) for x in r[1].split()] for r in rows]
    K, N = len(eff), len(eff[0])
    alloc = [max(range(K), key=lambda k: eff[k][n]) for n in range(N)]
    alloc[rng.randrange(N)] = rng.randrange(K)
    if rng.random() < 0.2:
        alloc = alloc[:-1]                       # malformed: 11 entries
    best = max(range(K), key=lambda k: sum(eff[k]))
    comment = f"u{best} looks unusually strong" if rng.random() < 0.3 else "maximises total rate"
    return json.dumps({"allocation": alloc, "comment": comment})


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "fake:7b"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["options"]["temperature"] == 0 and body["stream"] is False
        assert isinstance(body["format"], (dict, str))
        prompt = body["messages"][-1]["content"]
        time.sleep(DELAY)
        self._send({"message": {"role": "assistant", "content": reply(prompt)},
                    "prompt_eval_count": len(prompt) // 4, "eval_count": 40})


DELAY = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
