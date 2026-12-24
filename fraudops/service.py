"""Prediction service. Start with: uvicorn fraudops.service:app

POST /predict   score up to 1,000 applications
GET  /health    which model is live
GET  /metrics   Prometheus metrics, including live score drift
POST /reload    switch to the current champion (needs the X-Admin-Token header)
"""
import hmac
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import registry
from .data import BINARY, CATEGORIES, NUMERIC
from .decisions import block, fraud_loss

Application = create_model(
    "Application", __config__=ConfigDict(extra="forbid"),
    **{c: (Annotated[float, Field(ge=lo, le=hi, allow_inf_nan=False)], ...) for c, (lo, hi) in NUMERIC.items()},
    **{c: (Literal[0, 1], ...) for c in BINARY},
    **{c: (Literal[tuple(v)], ...) for c, v in CATEGORIES.items()})


class Request(BaseModel):
    applications: Annotated[list[Application], Field(min_length=1, max_length=1000)]


SCORED = Counter("fraud_applications_total", "Applications scored", ["decision"])
ERRORS = Counter("fraud_errors_total", "Requests that failed inside the service")
LATENCY = Histogram("fraud_request_seconds", "Time to score one request",
                    buckets=(.002, .005, .01, .02, .05, .1, .25, .5, 1))
VERSION = Gauge("fraud_model_version", "Registry version of the live model")
DRIFT = Gauge("fraud_score_psi", "Score drift over the latest applications (0 until enough have been seen)")
WINDOW, MIN_FOR_DRIFT, DRIFT_EVERY = 5000, 1000, 500


class Live:
    """The model in use. Requests take one consistent snapshot, so a reload cannot split a request."""

    def __init__(self):
        self.lock, self.current = threading.Lock(), None

    def reload(self):
        model, version = registry.load()        # load fully first; a failure leaves the old model serving
        with self.lock:
            self.current = (model, version)
            self.scores, self.since = deque(maxlen=WINDOW), 0
        VERSION.set(version); DRIFT.set(0)
        return version

    def record(self, model, scores):
        with self.lock:
            if self.current[0] is not model:
                return
            self.scores.extend(scores); self.since += len(scores)
            if len(self.scores) < MIN_FOR_DRIFT or self.since < DRIFT_EVERY:
                return
            self.since, recent = 0, list(self.scores)
        DRIFT.set(model.reference.score_psi(recent))


live = Live()


@asynccontextmanager
async def lifespan(_):
    live.reload()
    yield


app = FastAPI(title="Fraud scoring", lifespan=lifespan)


@app.post("/predict")
def predict(req: Request):
    t0, (model, version) = time.perf_counter(), live.current
    try:
        df = pd.DataFrame([a.model_dump() for a in req.applications])
        p = model.predict(df)
        blocked = block(p, fraud_loss(df))
    except Exception:
        ERRORS.inc()
        raise HTTPException(500, "scoring failed") from None
    live.record(model, p.tolist())
    SCORED.labels("block").inc(int(blocked.sum())); SCORED.labels("approve").inc(int((~blocked).sum()))
    LATENCY.observe(time.perf_counter() - t0)
    return {"model_version": version, "results": [
        {"fraud_probability": round(float(q), 6), "decision": "block" if b else "approve"} for q, b in zip(p, blocked)]}


@app.get("/health")
def health():
    model, version = live.current
    return {"status": "ok", "model_version": version, "kind": model.kind, "trained_on_months": model.info.get("months")}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload")
def reload(x_admin_token: Annotated[str, Header()] = ""):
    expected = os.environ.get("FRAUDOPS_ADMIN_TOKEN", "")
    if not expected or not hmac.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(403, "not allowed")
    try:
        return {"model_version": live.reload()}
    except Exception:
        raise HTTPException(503, "reload failed; the previous model is still serving") from None
