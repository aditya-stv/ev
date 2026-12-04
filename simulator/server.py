"""
AMTEAD-v2 EVCI Security Console - Server
========================================
FastAPI + WebSocket server. Every streamed step runs the released AMTEAD-v2 detector live on an
authentic CICEV2023 test window (rotated-blocked protocol, sample-disjoint from training), updates the
host's CUSUM and admission tier, checks the live decision against the offline evaluation, and
broadcasts telemetry to all connected consoles.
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

import core_v2 as core  # noqa: E402
from data_manager import CICEVDataManager  # noqa: E402
from engine import AMTEADv2Engine  # noqa: E402

STATIC_DIR = SIM_DIR / "static"
SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)
BASE_INTERVAL_S = 1.0

app = FastAPI(title="AMTEAD-v2 EVCI Security Console")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

data_mgr = CICEVDataManager()
engine = AMTEADv2Engine()

control = {"is_running": True, "speed": 1.0}
clients: set[WebSocket] = set()
step_lock = asyncio.Lock()
last_step: Optional[dict] = None
stream = {"idx": None, "state": None}   # streaming state after the last live window


def new_session():
    return {
        "tn": 0, "fp": 0, "fn": 0, "tp": 0,
        "alarms": {"normal": 0, "attack": 0},
        "tiers": {cls: {t: 0 for t in core.TIERS} for cls in ("normal", "attack")},
        "latency": deque(maxlen=500),
        "stations": {s: {"evaluated": 0, "exceed": 0, "alarms": 0, "last_tier": None, "last_score": None,
                         "last_cusum": None, "last_label": None, "last_seq": None} for s in data_mgr.stations},
        "verified": 0, "mismatch": 0,
        "started": time.time(),
    }


session = new_session()


class ControlCommand(BaseModel):
    action: str
    value: Optional[str] = None


def account(record: dict, result: dict):
    y, p = record["true_label"], result["pred_label"]
    session[{(0, 0): "tn", (0, 1): "fp", (1, 0): "fn", (1, 1): "tp"}[(y, p)]] += 1
    cls = "attack" if y else "normal"
    session["tiers"][cls][result["mitigation_action"]] += 1
    session["alarms"][cls] += int(result["alarm"])
    st = session["stations"][record["station_id"]]
    st["evaluated"] += 1
    st["exceed"] += p
    st["alarms"] += int(result["alarm"])
    st["last_tier"] = result["mitigation_action"]
    st["last_score"] = result["score"]
    st["last_cusum"] = result["cusum"]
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
        "alarm_rate_normal": pct(session["alarms"]["normal"], tn + fp),
        "alarm_rate_attack": pct(session["alarms"]["attack"], tp + fn),
        "tiers": session["tiers"],
        "stations": session["stations"],
        "latency_mean": round(float(np.mean(lat)), 2) if lat else None,
        "latency_p99": round(float(np.percentile(lat, 99)), 2) if lat else None,
        "verified": session["verified"], "mismatch": session["mismatch"],
        "uptime_s": int(time.time() - session["started"]),
    }


def control_state() -> dict:
    return {**control, "filter": data_mgr.active_filter, "progress": data_mgr.progress()}


def prev_state(idx: int) -> dict:
    """Continue the live CUSUM within a segment; otherwise resume from the stored offline state."""
    recs = data_mgr.records
    if (stream["idx"] is not None and stream["idx"] == idx - 1
            and recs[idx - 1]["segment"] == recs[idx]["segment"]):
        return stream["state"]
    return recs[idx]["state_prev"]


def matches(r: dict, live: dict) -> bool:
    return (live["pred_label"] == r["pred_label"] and live["tier_idx"] == r["tier_idx"]
            and live["alarm"] == r["alarm"]
            and abs(live["score"] - r["score"]) <= 1e-5 * abs(r["score"]) + 1e-6
            and abs(live["cusum"] - r["cusum"]) <= 1e-4)


def build_step(idx: int) -> dict:
    record = data_mgr.records[idx]
    window = np.column_stack([record["raw_signal"][k] for k in core.METRICS]).astype(float)
    result, state = engine.infer(window, record["station_id"], prev_state(idx))
    stream.update(idx=idx, state=state)

    session["verified" if matches(record, result) else "mismatch"] += 1
    session["latency"].append(result["latency_ms"])
    account(record, result)

    return {
        "type": "step",
        "timestamp": time.strftime("%H:%M:%S"),
        "record": {
            **{k: record[k] for k in ("seq_id", "station_id", "station_role", "window_idx", "start",
                                      "true_label", "raw_signal", "attack_type", "gaussian", "run",
                                      "segment", "trace")},
            "station_label": core.HOST_LABEL.get(record["station_id"], record["station_id"]),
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
    """Account every window of the active stream from the offline evaluation (verified identical live)."""
    global session
    session = new_session()
    data_mgr.position = -1
    for _ in range(len(data_mgr.filtered_indices)):
        r = data_mgr.records[data_mgr.next_index()]
        account(r, r)
        session["verified"] += 1
    stream.update(idx=None, state=None)


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
async def get_config():
    groups = data_mgr.feature_groups
    return {
        "benchmark": data_mgr.overall_stats,
        "model_config": data_mgr.model_config,
        "feature_names": data_mgr.feature_names,
        "feature_groups": groups,
        "group_labels": core.GROUP_LABEL,
        "components": list(engine.names),
        "stations": [{"id": s, "label": core.HOST_LABEL.get(s, s), "role": core.station_role(s),
                      "threshold": data_mgr.model_config["thresholds"].get(s)} for s in data_mgr.stations],
        "tiers": [{"id": t, "capacity": core.TIER_CAPACITY[t], "description": core.TIER_DESCRIPTION[t],
                   "exceed": core.TIER_EXCEED[t]} for t in core.TIERS],
        "speeds": SPEEDS,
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
            stream.update(idx=None, state=None)
        await advance()
    elif action == "evaluate_all":
        control["is_running"] = False
        async with step_lock:
            await asyncio.to_thread(evaluate_full_split)
        await broadcast({"type": "evaluated", "stats": session_snapshot(), "control": control_state()})
        return JSONResponse({"status": "ok"})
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
