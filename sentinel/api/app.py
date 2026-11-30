"""FastAPI service exposing Sentinel neuro-symbolic inspection, trust graph, and SOC alerts."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel

from sentinel.firewall import SentinelFirewall
from sentinel.schemas import AgentMessage, InspectionResponse, PolicyConfig
from sentinel.symbolic.fusion import InspectionMode

app = FastAPI(
    title="Sentinel Neuro-Symbolic Firewall API",
    version="0.1.0",
    description="Middleware firewall detecting and blocking social-engineering manipulation between AI agents.",
)

_firewall: Optional[SentinelFirewall] = None


def get_firewall() -> SentinelFirewall:
    global _firewall
    if _firewall is None:
        _firewall = SentinelFirewall(prefer_transformer=True)
    return _firewall


class InspectRequest(BaseModel):
    message: AgentMessage
    mode: InspectionMode = InspectionMode.NEURO_SYMBOLIC


@app.get("/health")
def health() -> dict:
    fw = get_firewall()
    return {
        "status": "ok",
        "detector_backend": fw.neural_detector.model_name,
        "transformer_active": fw.neural_detector.is_transformer_loaded,
    }


@app.post("/inspect", response_model=InspectionResponse)
def inspect_message(req: InspectRequest) -> InspectionResponse:
    fw = get_firewall()
    return fw.inspect(req.message, mode=req.mode)


@app.get("/graph")
def get_trust_graph() -> dict:
    fw = get_firewall()
    return fw.trust_graph.to_serializable()


@app.get("/policy", response_model=PolicyConfig)
def get_policy() -> PolicyConfig:
    fw = get_firewall()
    return fw.trust_graph.policy


@app.get("/alerts")
def list_alerts(limit: int = Query(default=50, ge=1, le=500)) -> dict:
    fw = get_firewall()
    alerts = fw.get_alerts(limit=limit)
    return {"count": len(alerts), "alerts": [a.model_dump() for a in alerts]}


@app.get("/metrics")
def get_metrics() -> dict:
    fw = get_firewall()
    return fw.get_metrics()


@app.post("/reset")
def reset_metrics() -> dict:
    fw = get_firewall()
    fw.reset_telemetry()
    return {"status": "reset"}
