"""Observability layer: Langfuse tracing + a local mirror of every trace/span.

Every `observe()` block is
  * sent to Langfuse (traces / spans / generations) when LANGFUSE_* keys are set, and
  * ALWAYS recorded locally (output/traces.jsonl + output/execution.log), so the
    dashboard and analysis work offline and the data can be compared with Langfuse.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

OUT_DIR = Path(os.getenv("OBS_DIR", Path(__file__).resolve().parent / "output"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Step 1: Langfuse setup
LF = None
propagate_attributes = None
if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
    try:
        from langfuse import get_client, propagate_attributes  # type: ignore

        LF = get_client()  # reads LANGFUSE_PUBLIC_KEY / SECRET_KEY / LANGFUSE_HOST (or _BASE_URL)
        if not LF.auth_check():
            print("[tracing] Langfuse auth failed -> local-only tracing")
            LF = None
    except Exception as exc:  # pragma: no cover
        print(f"[tracing] Langfuse unavailable ({exc}) -> local-only tracing")
        LF = None

log = logging.getLogger("agent_obs")
if not log.handlers:
    h = logging.FileHandler(OUT_DIR / "execution.log", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)

_ctx: contextvars.ContextVar = contextvars.ContextVar("span", default=None)
_lock = threading.Lock()
_spans: dict[str, list[dict]] = {}
_scores: dict[str, dict] = {}


def _clip(v, n=1500):
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + f"...[+{len(s) - n} chars]"


class Handle:
    def __init__(self, rec, lf_obs):
        self.rec, self._lf = rec, lf_obs

    def update(self, output=None, metadata=None, usage=None, cost=None, level=None, status_message=None):
        r = self.rec
        if output is not None:
            r["output"] = _clip(output)
        if metadata:
            r["metadata"].update(metadata)
        if usage:
            r["usage"] = usage
        if cost:
            r["cost"] = cost
        if level:
            r["level"] = level
        kw = {}
        if output is not None:
            kw["output"] = output
        if metadata:
            kw["metadata"] = metadata
        if level:
            kw["level"] = level
        if status_message:
            kw["status_message"] = status_message
        if r["type"] == "generation":
            if usage:
                kw["usage_details"] = usage
            if cost:
                kw["cost_details"] = cost
        if self._lf is not None and kw:
            self._lf.update(**kw)


@contextmanager
def observe(name, as_type="span", input=None, metadata=None, model=None,
            model_parameters=None, trace_attrs=None):
    """Open a span (as_type: span|agent|tool|retriever|generation|chain...)."""
    parent = _ctx.get()
    trace_id = parent[0] if parent else uuid.uuid4().hex
    rec = dict(id=uuid.uuid4().hex[:16], trace_id=trace_id, parent_id=parent[1] if parent else None,
               name=name, type=as_type, start=time.time(), input=_clip(input) if input is not None else None,
               output=None, metadata=dict(metadata or {}), model=model, level="DEFAULT",
               status="ok", error=None, usage=None, cost=None, attrs=trace_attrs if not parent else None)
    with ExitStack() as st:
        lf_obs = None
        if LF is not None:
            if not parent and trace_attrs and propagate_attributes:
                st.enter_context(propagate_attributes(
                    session_id=trace_attrs.get("session_id"), user_id=trace_attrs.get("user_id"),
                    tags=trace_attrs.get("tags")))
            kw = dict(name=name, as_type=as_type, input=input, metadata=metadata)
            if as_type == "generation":
                kw.update(model=model, model_parameters=model_parameters)
            lf_obs = st.enter_context(LF.start_as_current_observation(**kw))
        tok = _ctx.set((trace_id, rec["id"]))
        h = Handle(rec, lf_obs)
        try:
            yield h
        except BaseException as e:
            rec.update(status="error", level="ERROR", error=f"{type(e).__name__}: {e}")
            if lf_obs is not None:
                lf_obs.update(level="ERROR", status_message=rec["error"])
            raise
        finally:
            _ctx.reset(tok)
            rec["end"] = time.time()
            rec["duration_ms"] = round((rec["end"] - rec["start"]) * 1000, 1)
            with _lock:
                _spans.setdefault(trace_id, []).append(rec)
            u = rec["usage"] or {}
            log.info("trace=%s span=%s type=%s status=%s dur=%.0fms tokens=%s cost=%s err=%s",
                     trace_id[:8], name, as_type, rec["status"], rec["duration_ms"],
                     u.get("total", "-"), (rec["cost"] or {}).get("total", "-"), rec["error"] or "-")
            if parent is None:
                _flush_trace(trace_id)


def score(name: str, value: float, comment: str = ""):
    """Attach a quality score to the current trace (Langfuse score + local copy)."""
    cur = _ctx.get()
    if not cur:
        return
    _scores.setdefault(cur[0], {})[name] = value
    if LF is not None:
        LF.score_current_trace(name=name, value=value, comment=comment)


def _flush_trace(trace_id):
    with _lock:
        spans = _spans.pop(trace_id, [])
    root = next(s for s in spans if s["parent_id"] is None)
    with open(OUT_DIR / "traces.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(trace_id=trace_id, attrs=root["attrs"], scores=_scores.pop(trace_id, {}),
                                spans=sorted(spans, key=lambda s: s["start"])), default=str) + "\n")


def flush():
    if LF is not None:
        LF.flush()


def trace_url(trace_id):  # only meaningful with Langfuse enabled
    return LF.get_trace_url(trace_id=trace_id) if LF is not None else None
