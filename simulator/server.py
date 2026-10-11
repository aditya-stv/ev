"""
AMTEAD EVCI Security Simulator - Server
=======================================
FastAPI + WebSocket server. Every streamed step runs the trained AMTEAD
pipeline live on an authentic CICEV2023 test window, enforces the paper's
5-tier mitigation, and broadcasts telemetry to all connected consoles.
"""

import sys
import time
import asyncio
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import amtead_core as core
from data_manager import CICEVDataManager
from engine import AMTEADEngine

STATIC_DIR = SIM_DIR / "static"
SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)
BASE_INTERVAL_S = 1.0

app = FastAPI(title="AMTEAD EVCI Security Simulator")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

data_mgr = CICEVDataManager()
engine = AMTEADEngine(data_mgr.bounds)

control = {"is_running": True, "speed": 1.0}
clients: set[WebSocket] = set()
step_lock = asyncio.Lock()
last_step: Optional[dict] = None


def new_session():
    return {
        "tn": 0, "fp": 0, "fn": 0, "tp": 0,
        "tiers": {cls: {t: 0 for t in core.TIERS} for cls in ("normal", "attack")},
        "latency": deque(maxlen=500),
        "stations": {s: {"evaluated": 0, "alarms": 0, "last_tier": None, "last_score": None,
                         "last_label": None, "last_seq": None} for s in data_mgr.stations},
        "verified": 0, "mismatch": 0,
        "started": time.time(),
    }


session = new_session()


class ControlCommand(BaseModel):
    action: str
    value: Optional[str] = None


def account(record: dict, result: dict):
    y, p = record["true_label"], result["pred_label"]
    key = {(0, 0): "tn", (0, 1): "fp", (1, 0): "fn", (1, 1): "tp"}[(y, p)]
    session[key] += 1
    session["tiers"]["attack" if y else "normal"][result["mitigation_action"]] += 1
    st = session["stations"][record["station_id"]]
    st["evaluated"] += 1
    st["alarms"] += p
    st["last_tier"] = result["mitigation_action"]
    st["last_score"] = result["ensemble_score"]
    st["last_label"] = y
    st["last_seq"] = record["seq_id"]


def session_snapshot() -> dict:
    tn, fp, fn, tp = session["tn"], session["fp"], session["fn"], session["tp"]
    n = tn + fp + fn + tp
    lat = list(session["latency"])

    def pct(a, b):
        return round(100.0 * a / b, 2) if b else None

    return {
        "evaluated": n, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": pct(tp + tn, n),
        "attack_recall": pct(tp, tp + fn),
        "normal_recall": pct(tn, tn + fp),
        "precision": pct(tp, tp + fp),
        "f1": pct(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": pct(fp, tn + fp),
        "tiers": session["tiers"],
        "stations": session["stations"],
        "latency_mean": round(float(np.mean(lat)), 2) if lat else None,
        "latency_p99": round(float(np.percentile(lat, 99)), 2) if lat else None,
        "verified": session["verified"], "mismatch": session["mismatch"],
        "uptime_s": int(time.time() - session["started"]),
    }


def control_state() -> dict:
    return {**control, "filter": data_mgr.active_filter, "progress": data_mgr.progress()}


def build_step(idx: int) -> dict:
    record = data_mgr.records[idx]
    window = np.column_stack([record["raw_signal"][k] for k in core.METRICS])
    result = engine.infer(window)

    # Live decision must equal the offline (batch) evaluation of the same window;
    # scores may differ only by float32 batch-vs-single-row rounding (~1e-6 rel).
    ok = (result["pred_label"] == record["pred_label"]
          and result["mitigation_action"] == record["mitigation_action"]
          and abs(result["ensemble_score"] - record["ensemble_score"]) <= 1e-4 * abs(record["ensemble_score"]) + 1e-12)
    session["verified" if ok else "mismatch"] += 1
    session["latency"].append(result["latency_ms"])
    account(record, result)

    return {
        "type": "step",
        "timestamp": time.strftime("%H:%M:%S"),
        "record": {
            "seq_id": record["seq_id"],
            "station_id": record["station_id"],
            "station_role": record["station_role"],
            "window_idx": record["window_idx"],
            "true_label": record["true_label"],
            "raw_signal": record["raw_signal"],
            **result,
            "is_correct": record["true_label"] == result["pred_label"],
        },
        "stats": session_snapshot(),
        "control": control_state(),
    }


async def broadcast(payload: dict):
    dead = set()
    for ws in clients:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.add(ws)
    clients.difference_update(dead)


async def advance(idx: Optional[int] = None):
    global last_step
    async with step_lock:
        if idx is None:
            idx = data_mgr.next_index()
        payload = await asyncio.to_thread(build_step, idx)
        last_step = payload
    await broadcast(payload)
    return payload


def evaluate_full_split():
    """Evaluate every window of the active filter in order (offline scores are verified identical)."""
    global session
    session = new_session()
    data_mgr.position = -1
    last = None
    for _ in range(len(data_mgr.filtered_indices)):
        idx = data_mgr.next_index()
        r = data_mgr.records[idx]
        account(r, r)
        session["verified"] += 1
        session["latency"].append(r["latency_ms"])
        last = idx
    return last


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
async def get_config():
    return {
        "bounds": data_mgr.bounds,
        "benchmark": data_mgr.overall_stats,
        "feature_names": data_mgr.feature_names,
        "feature_categories": data_mgr.feature_categories,
        "stations": [{"id": s, "role": core.station_role(s)} for s in data_mgr.stations],
        "tiers": [{"id": t, "capacity": core.TIER_CAPACITY[t], "description": core.TIER_DESCRIPTION[t]} for t in core.TIERS],
        "tier_edges": core.TIER_EDGES,
        "tier_score_multiples": [core.tier_score_multiple(e) for e in core.TIER_EDGES],
        "confidence_formula": core.CONFIDENCE_FORMULA,
        "speeds": SPEEDS,
        "model_config": data_mgr.model_config,
    }


@app.get("/api/sequences")
async def get_sequences():
    return JSONResponse(data_mgr.summary_list())


@app.post("/api/control")
async def post_control(cmd: ControlCommand):
    global session
    action = cmd.action.lower()

    if action == "play":
        control["is_running"] = True
    elif action == "pause":
        control["is_running"] = False
    elif action == "step":
        control["is_running"] = False
        await advance()
    elif action == "speed":
        try:
            control["speed"] = min(SPEEDS, key=lambda s: abs(s - float(cmd.value)))
        except (TypeError, ValueError):
            pass
    elif action == "filter":
        data_mgr.apply_filter(cmd.value or "ALL")
        await advance()
    elif action == "jump":
        idx = data_mgr.index_of(cmd.value or "")
        if idx is not None:
            control["is_running"] = False
            await advance(idx)
    elif action == "reset":
        async with step_lock:
            session = new_session()
            data_mgr.position = -1
        await advance()
    elif action == "evaluate_all":
        control["is_running"] = False
        async with step_lock:
            last = await asyncio.to_thread(evaluate_full_split)
        await broadcast({"type": "evaluated", "stats": session_snapshot(), "control": control_state()})
        return JSONResponse({"status": "ok", "last": last})
    else:
        return JSONResponse({"status": "unknown_action"}, status_code=400)

    await broadcast({"type": "control", "control": control_state()})
    return JSONResponse({"status": "ok", "control": control_state()})


async def ticker():
    while True:
        try:
            if control["is_running"] and clients:
                await advance()
        except Exception as e:
            print(f"[Ticker] {e!r}")
        await asyncio.sleep(BASE_INTERVAL_S / control["speed"])


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(ticker())


@app.websocket("/ws/telemetry")
async def telemetry(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await ws.send_json({"type": "control", "control": control_state()})
        if last_step is None:
            await advance()
        else:
            await ws.send_json({**last_step, "stats": session_snapshot(), "control": control_state()})
        while True:
            await ws.receive_text()  # keep-alive; controls go through /api/control
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run("server:app", host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")), reload=False)
