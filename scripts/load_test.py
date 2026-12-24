"""Start the real service and measure it over HTTP. Needs a live model (run the pipeline first).

Writes results/load_test.json.
"""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
import numpy as np

from fraudops.data import FEATURES, months

if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | {"MLFLOW_DISABLE_AGENT_HINT": "1", "OMP_NUM_THREADS": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "fraudops.service:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    url, out = f"http://127.0.0.1:{port}", []
    try:
        for _ in range(120):
            try:
                health = httpx.get(url + "/health").json(); break
            except httpx.TransportError:
                time.sleep(.5)
        rows = json.loads(months(7)[FEATURES].head(1000).to_json(orient="records"))
        for batch, clients, n in ((1, 1, 500), (1, 8, 1000), (100, 1, 200), (1000, 1, 50)):
            times, codes = [], []

            def client(k):
                with httpx.Client(base_url=url, timeout=30) as c:
                    for i in range(k):
                        body = {"applications": [rows[(i + j) % 1000] for j in range(batch)]}
                        t = time.perf_counter(); r = c.post("/predict", json=body)
                        times.append(time.perf_counter() - t); codes.append(r.status_code)
            client(20); times.clear(); codes.clear()
            t0 = time.perf_counter()
            ts = [threading.Thread(target=client, args=(n // clients,)) for _ in range(clients)]
            [t.start() for t in ts]; [t.join() for t in ts]
            wall, ms = time.perf_counter() - t0, 1000 * np.array(times)
            out.append(dict(model=health["kind"], batch=batch, clients=clients, requests=len(ms), errors=sum(c != 200 for c in codes), p50_ms=round(float(np.median(ms)), 1),
                            p99_ms=round(float(np.percentile(ms, 99)), 1), applications_per_second=round(len(ms) * batch / wall)))
            print(out[-1], flush=True)
    finally:
        server.terminate(); server.wait(10)
    (ROOT / "results/load_test.json").write_text(json.dumps(out, indent=1))
