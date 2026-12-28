
"""Multi-agent solution-design workflow, instrumented with the helpers in tracing.py.

  Step 1  Langfuse setup        tracing.py connects on import; flush()/trace_url() in main()
  Step 2  Trace integration     root trace in run(), agent and tool spans here, LLM calls in llm.py
  Step 3  Span tracking         traced_stage() wraps each workflow stage
  Step 4  Latency monitoring    report() prints per-stage time and the bottleneck
  Step 5  Token & cost tracking llm.py records them, report() totals them
  Step 6  Failure tracking      guarded() spans, stage WARNING level, scores
  Step 7  Dashboard analysis    dashboard.py builds a local page from the traces
"""
from __future__ import annotations

import argparse
import contextvars
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

import llm
# Step 1: Langfuse setup lives in tracing.py and runs on this import. With LANGFUSE_PUBLIC_KEY
# and LANGFUSE_SECRET_KEY set (plus LANGFUSE_HOST for a non-default server) traces go to
# Langfuse; without them they are only written locally to OUT_DIR (override with OBS_DIR).
from tracing import LF, OUT_DIR, flush, observe, score, trace_url


MAX_SUPERVISOR_STEPS = 12      # global bound on graph iterations
MAX_RETRIEVAL_ROUNDS = 2       # bound on retrieval refinement loop
MAX_AGENT_RETRIES = 2          # retries per agent on error/timeout
AGENT_TIMEOUT_S = 120.0        # wall-clock limit per agent call
MIN_COVERAGE = 0.6             # fraction of objectives backed by a reference


class State(TypedDict, total=False):
    user_request: str
    spec: Dict[str, Any]              # stage 1 output
    references: List[Dict[str, Any]]  # stage 2 output
    coverage: float
    design: Dict[str, Any]            # stage 3 output
    final_output: Dict[str, Any]
    next: str                         # supervisor decision
    steps: int                        # supervisor iterations
    retrieval_rounds: int
    attempts: Dict[str, int]          # failed attempts per agent
    degraded: List[str]               # agents that used fallback
    errors: List[str]
    trace: List[str]                  # audit log of routing decisions
    timeout: float                    # per-agent timeout (seconds)



KB = [
    {"id": "KB-01", "title": "REST API design guidelines", "tags": ["api", "rest", "versioning", "pagination"],
     "text": "Use resource-oriented URLs, versioned paths, cursor pagination and consistent error envelopes."},
    {"id": "KB-02", "title": "OAuth2 / OIDC authentication", "tags": ["auth", "security", "oauth", "sso", "token"],
     "text": "Use authorization-code flow with PKCE, short-lived JWT access tokens and refresh rotation."},
    {"id": "KB-03", "title": "Event-driven architecture with queues", "tags": ["async", "queue", "events", "scalability", "kafka"],
     "text": "Decouple producers and consumers with a durable broker; use idempotent consumers and dead-letter queues."},
    {"id": "KB-04", "title": "Observability: logs, metrics, traces", "tags": ["monitoring", "observability", "logging", "tracing", "alerts"],
     "text": "Emit structured logs, RED metrics and distributed traces; define SLOs and alert on burn rate."},
    {"id": "KB-05", "title": "Relational vs document data stores", "tags": ["database", "storage", "sql", "nosql", "data"],
     "text": "Choose relational for transactional integrity, document stores for flexible schemas; add read replicas for scale."},
    {"id": "KB-06", "title": "Rate limiting and resilience patterns", "tags": ["rate", "limit", "resilience", "retry", "circuit", "performance"],
     "text": "Apply token-bucket rate limits, retries with jitter, timeouts and circuit breakers."},
    {"id": "KB-07", "title": "CI/CD and infrastructure as code", "tags": ["deploy", "cicd", "kubernetes", "terraform", "pipeline"],
     "text": "Automate build/test/deploy pipelines, use blue-green releases and declarative infrastructure."},
    {"id": "KB-08", "title": "Data privacy and compliance (GDPR)", "tags": ["privacy", "gdpr", "compliance", "pii", "encryption"],
     "text": "Minimise PII, encrypt at rest and in transit, support deletion requests and audit trails."},
]

class AgentError(Exception):
    pass


def guarded(name: str, fn, state: State):
    errors: List[str] = []
    tmo = state.get("timeout", AGENT_TIMEOUT_S)
    for attempt in range(1, MAX_AGENT_RETRIES + 2):
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            # Step 6: one span per attempt, so each retry, exception and timeout shows up
            # separately. observe() marks it ERROR when an exception passes through.
            with observe(f"{name}_attempt", metadata={"attempt": attempt, "timeout_s": tmo}):
                # Step 2: a worker thread does not inherit the active span. copy_context()
                # carries it over so tool and LLM spans stay inside this trace.
                fut = ex.submit(contextvars.copy_context().run, fn, state)
                try:
                    res = fut.result(timeout=tmo)
                except FutTimeout:
                    # A timed-out thread keeps running; anything it records later may be lost.
                    raise FutTimeout(f"no result after {tmo}s") from None
            ex.shutdown(wait=False)
            return res, errors
        except FutTimeout:
            errors.append(f"{name} attempt {attempt}: timeout after {tmo}s")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name} attempt {attempt}: {type(e).__name__}: {e}")
        ex.shutdown(wait=False)
    return None, errors


def _log(state: State, msg: str) -> List[str]:
    return (state.get("trace") or []) + [msg]


TAXONOMY = sorted({t for d in KB for t in d["tags"]})


# Caps the reply. Without it llama3.2 kept listing objectives until the output limit cut the JSON off.
REQUIREMENTS_SCHEMA = {
    "type": "object",
    "properties": {
        "objectives": {"type": "array", "minItems": 1, "maxItems": 5, "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 60},
                "tags": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "string", "enum": TAXONOMY}},
            },
            "required": ["name", "tags"]}},
        "constraints": {"type": "array", "maxItems": 5, "items": {"type": "string", "maxLength": 100}},
    },
    "required": ["objectives", "constraints"],
}


def _analyze(state: State) -> Dict[str, Any]:
    req = state["user_request"].strip()
    if len(req) < 10:
        raise AgentError("request too short to analyse")
    out = llm.chat_json(
        "You are a requirements analyst. Reply with compact JSON only: "
        '{"objectives":[{"name":str,"tags":[str]}],"constraints":[str]}. '
        "Give 3-5 objectives, each name at most 6 words, 1-2 tags each, constraints only if stated. "
        "Tags MUST come from this list: " + ", ".join(TAXONOMY) + ".",
        req, timeout=state.get("timeout", 60), schema=REQUIREMENTS_SCHEMA)
    objs = [o for o in out.get("objectives", []) if isinstance(o, dict) and o.get("name")]
    if not objs:
        raise AgentError("LLM returned no objectives")
    names, tags = [], []
    for o in objs[:6]:
        t = [x for x in (o.get("tags") or []) if x in TAXONOMY] or ["general"]
        names.append(str(o["name"])[:100])
        tags.append(t)
    as_list = lambda k: [str(x) for x in (out.get(k) or []) if x][:8]  # noqa: E731
    return {"summary": req[:160], "objectives": names, "objective_tags": tags,
            "constraints": as_list("constraints"), "functional": as_list("functional") or [f"System shall: {n}" for n in names],
            "non_functional": as_list("non_functional"), "source": "llm"}


def requirements_agent(state: State) -> State:
    res, errs = guarded("requirements", _analyze, state)
    upd: State = {"errors": (state.get("errors") or []) + errs}
    if res is None:  # fallback: minimal spec so the pipeline can continue
        req = state["user_request"].strip()
        res = {"summary": req[:160], "objectives": ["Deliver the described capability"],
               "objective_tags": [["general"]], "constraints": [], "functional": [req],
               "non_functional": [], "fallback": "minimal"}
    if res.get("fallback"):
        upd["degraded"] = (state.get("degraded") or []) + ["requirements"]
    upd["spec"] = res
    upd["attempts"] = {**(state.get("attempts") or {}), "requirements": len(errs)}
    upd["trace"] = _log(state, f"requirements -> {len(res['objectives'])} objectives" + (f" [fallback:{res['fallback']}]" if res.get("fallback") else ""))
    return upd


def _retrieve(state: State) -> List[Dict[str, Any]]:
    # Step 2: the knowledge-base search is the workflow's tool execution.
    with observe("kb_search", as_type="tool", input=state["spec"]["objective_tags"],
                 metadata={"round": state.get("retrieval_rounds", 0) + 1}) as tool:
        refs = _search_kb(state)
        tool.update(output=[r["id"] for r in refs])
        return refs


def _search_kb(state: State) -> List[Dict[str, Any]]:
    rnd = state.get("retrieval_rounds", 0)
    spec = state["spec"]
    found: Dict[str, Dict[str, Any]] = {r["id"]: r for r in state.get("references", [])}
    words = set(re.findall(r"[a-z]{4,}", spec["summary"].lower()))
    for obj, tags in zip(spec["objectives"], spec["objective_tags"]):
        for doc in KB:
            hits = len(set(tags) & set(doc["tags"]))
            if rnd > 0:  # refinement round: widen to free-text overlap
                hits += len(words & set(re.findall(r"[a-z]{4,}", doc["text"].lower()))) * 0.5
            if hits > 0:
                score = round(hits / max(len(tags), 1), 2)
                if doc["id"] not in found or found[doc["id"]]["score"] < score:
                    found[doc["id"]] = {"id": doc["id"], "title": doc["title"], "snippet": doc["text"],
                                        "supports": obj, "score": score}
    return sorted(found.values(), key=lambda r: -r["score"])


def retrieval_agent(state: State) -> State:
    res, errs = guarded("retrieval", _retrieve, state)
    upd: State = {"errors": (state.get("errors") or []) + errs,
                  "retrieval_rounds": state.get("retrieval_rounds", 0) + 1}
    if res is None:
        res = state.get("references", [])
        upd["degraded"] = (state.get("degraded") or []) + ["retrieval"]
        upd["coverage"] = 0.0
        upd["trace"] = _log(state, "retrieval -> FAILED, continuing with existing references")
    else:
        objs = set(state["spec"]["objectives"])
        covered = {r["supports"] for r in res}
        upd["coverage"] = round(len(covered & objs) / len(objs), 2)
        upd["trace"] = _log(state, f"retrieval round {upd['retrieval_rounds']} -> {len(res)} refs, coverage {upd['coverage']}")
    upd["references"] = res
    return upd


def _design_llm(state: State, by_obj: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    spec = state["spec"]
    ctx = {o: [f"{r['id']}: {r['snippet']}" for r in by_obj.get(o, [])[:2]] for o in spec["objectives"]}
    out = llm.chat_json(
        "You are a solution architect. Using ONLY the reference snippets given for each objective, write one concise "
        "(max 40 words) implementation recommendation per objective. If an objective has no references, say it needs "
        'manual review. Reply JSON only: {"recommendations":[{"objective":str,"recommendation":str}]}.',
        json.dumps({"request": spec["summary"], "objectives": ctx}), timeout=state.get("timeout", 60))
    res = {}
    for r in out.get("recommendations", []):
        if isinstance(r, dict) and r.get("objective") in spec["objectives"] and r.get("recommendation"):
            res[r["objective"]] = str(r["recommendation"])[:400]
    if not res:
        raise AgentError("LLM returned no usable recommendations")
    return res


def _design(state: State) -> Dict[str, Any]:
    spec, refs = state["spec"], state.get("references", [])
    by_obj: Dict[str, List[Dict[str, Any]]] = {}
    for r in refs:
        by_obj.setdefault(r["supports"], []).append(r)
    recs = []
    llm_text = _design_llm(state, by_obj)
    for obj in spec["objectives"]:
        support = by_obj.get(obj, [])
        recs.append({
            "objective": obj,
            "recommendation": llm_text.get(obj) or (support[0]["snippet"] if support else "No supporting reference found; needs manual review."),
            "references": [s["id"] for s in support[:2]],
            "confidence": "high" if support and support[0]["score"] >= 0.6 else ("medium" if support else "low"),
        })
    return {
        "architecture": ["API gateway", "Auth service", "Core service", "Message broker", "Datastore", "Observability stack"],
        "recommendations": recs,
        "implementation_steps": [f"{i}. Implement: {r['objective']}" for i, r in enumerate(recs, 1)]
                                + [f"{len(recs)+1}. Add CI/CD, load tests and runbooks"],
    }


def design_agent(state: State) -> State:
    res, errs = guarded("design", _design, state)
    upd: State = {"errors": (state.get("errors") or []) + errs}
    if res is None:  # fallback: template design from spec only
        res = {"architecture": ["Modular monolith (safe default)"],
               "recommendations": [{"objective": o, "recommendation": "Draft only - design agent unavailable.",
                                    "references": [], "confidence": "low"} for o in state["spec"]["objectives"]],
               "implementation_steps": ["1. Re-run design stage once the agent recovers"], "fallback": True}
        upd["degraded"] = (state.get("degraded") or []) + ["design"]
    upd["design"] = res
    upd["trace"] = _log(state, "design -> " + ("FALLBACK template" if res.get("fallback") else f"{len(res['recommendations'])} recommendations"))
    return upd


def finalize(state: State) -> State:
    refs = state.get("references", [])
    cited = {i for r in state["design"]["recommendations"] for i in r["references"]}
    status = "degraded" if state.get("degraded") else "ok"
    if state.get("next") == "abort":
        status = "aborted"
    out = {
        "status": status,
        "degraded_agents": state.get("degraded", []),
        "requirement_spec": state.get("spec"),
        "proposed_solution": state.get("design"),
        "supporting_references": [r for r in refs if r["id"] in cited],
        "coverage": state.get("coverage", 0.0),
        "stats": {"supervisor_steps": state.get("steps", 0), "retrieval_rounds": state.get("retrieval_rounds", 0),
                  "errors": len(state.get("errors", []))},
    }
    return {"final_output": out, "trace": _log(state, f"finalize -> status={status}")}



def supervisor(state: State) -> State:
    steps = state.get("steps", 0) + 1
    if steps > MAX_SUPERVISOR_STEPS:
        nxt, why = "finalize", f"step bound {MAX_SUPERVISOR_STEPS} hit"
        if not state.get("design"):
            nxt, why = "design", why + "; forcing design before finalize"
    elif not state.get("spec"):
        nxt, why = "requirements", "no spec yet"
    elif not state.get("references") and state.get("retrieval_rounds", 0) == 0:
        nxt, why = "retrieval", "no references yet"
    elif (state.get("coverage", 0) < MIN_COVERAGE and state.get("retrieval_rounds", 0) < MAX_RETRIEVAL_ROUNDS
          and "retrieval" not in (state.get("degraded") or [])):
        nxt, why = "retrieval", f"coverage {state.get('coverage')} < {MIN_COVERAGE}, refine (round {state.get('retrieval_rounds', 0)+1})"
    elif not state.get("design"):
        nxt, why = "design", "spec + references ready"
    else:
        nxt, why = "finalize", "all stages complete"
    return {"next": nxt, "steps": steps, "trace": _log(state, f"supervisor[{steps}] -> {nxt} ({why})")}


def traced_stage(stage: str, name: str, agent):
    """Step 3: give a workflow stage its own span.

    Step 2: each agent hand-off (supervisor -> agent -> supervisor) appears in order in the trace.
    Step 4: the span's start and end give the stage latency, retries included.
    """
    def node(state: State) -> State:
        with observe(stage, as_type="agent", input={"step": state.get("steps", 0)}) as span:
            upd = agent(state)
            # Step 6: a stage that fell back did not raise, so flag it explicitly.
            fell_back = name in upd.get("degraded", [])
            span.update(output=upd.get("trace", [""])[-1],
                        level="WARNING" if fell_back else None,
                        status_message=f"{name} used its fallback" if fell_back else None,
                        metadata={"fallback": True} if fell_back else None)
        return upd
    return node


def build_graph():
    g = StateGraph(State)
    # Step 3: every node is wrapped, so each stage is captured as a separate span.
    g.add_node("supervisor", traced_stage("Supervisor Routing", "supervisor", supervisor))
    g.add_node("requirements", traced_stage("Requirement Analysis", "requirements", requirements_agent))
    g.add_node("retrieval", traced_stage("Knowledge Retrieval", "retrieval", retrieval_agent))
    g.add_node("design", traced_stage("Solution Design", "design", design_agent))
    g.add_node("finalize", traced_stage("Finalize", "finalize", finalize))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            {"requirements": "requirements", "retrieval": "retrieval",
                             "design": "design", "finalize": "finalize"})
    for a in ("requirements", "retrieval", "design"):
        g.add_edge(a, "supervisor")      # agents always report back to the supervisor
    g.add_edge("finalize", END)
    return g.compile()


def run(request: str, timeout: Optional[float] = None) -> State:
    app = build_graph()
    # Step 2: the outermost observe() is the trace itself; everything below nests under it.
    # trace_attrs groups and filters traces in Langfuse (session, user, tags).
    attrs = {"session_id": uuid.uuid4().hex, "user_id": os.getenv("OBS_USER_ID", "local-user"),
             "tags": ["solution-design"]}
    with observe("solution_design_workflow", as_type="chain", input=request,
                 metadata={"model": llm.MODEL}, trace_attrs=attrs) as root:
        state = app.invoke({"user_request": request,
                            "timeout": timeout if timeout is not None else AGENT_TIMEOUT_S, "steps": 0, "retrieval_rounds": 0,
                            "errors": [], "degraded": [], "trace": [], "references": []},
                           config={"recursion_limit": 50})
        out = state["final_output"]
        root.update(output=out, level="WARNING" if out["status"] != "ok" else None,
                    metadata={"errors_handled": out["stats"]["errors"]})
        # Step 6: trace-level scores make degraded or weak runs easy to filter.
        score("success", 1.0 if out["status"] == "ok" else 0.0, comment=out["status"])
        score("coverage", out["coverage"], comment="objectives backed by a reference")
        # tracing.py's local trace id differs from Langfuse's, so keep both.
        state["trace_id"] = root.rec["trace_id"]
        state["trace_url"] = trace_url(LF.get_current_trace_id()) if LF is not None else None
    return state


def report(trace_id: str) -> None:
    """Steps 4-6: summarise a finished trace from the local mirror tracing.py writes."""
    with open(OUT_DIR / "traces.jsonl", encoding="utf-8") as f:
        spans = next(t for t in map(json.loads, f) if t["trace_id"] == trace_id)["spans"]
    total_ms = next(s for s in spans if s["parent_id"] is None)["duration_ms"]

    # Step 4: add up time per stage (a stage can run more than once) and name the slowest.
    stages: Dict[str, List[float]] = {}
    for s in spans:
        if s["type"] == "agent":
            stages.setdefault(s["name"], []).append(s["duration_ms"])
    print(f"-- latency (total {total_ms:.0f} ms) --")
    for stage, ms in sorted(stages.items(), key=lambda kv: -sum(kv[1])):
        print(f"  {stage:<22} runs={len(ms)} {sum(ms):>9.1f} ms {sum(ms) / max(total_ms, 0.1):>6.1%}")
    print("  bottleneck:", max(stages, key=lambda k: sum(stages[k])))

    # Step 5: totals over every LLM call in this trace.
    gens = [s for s in spans if s["type"] == "generation"]
    tokens = {k: sum((g["usage"] or {}).get(k, 0) for g in gens) for k in ("input", "output", "total")}
    cost = sum((g["cost"] or {}).get("total", 0) for g in gens)
    print(f"-- usage: llm_calls={len(gens)} tokens={tokens} est_cost=${cost:.6f}")

    # Step 6: every span that raised, with the error tracing.py captured.
    failed = [s for s in spans if s["status"] == "error"]
    print(f"-- failed spans: {len(failed)}")
    for s in failed:
        print(f"  {s['name']} [{s['type']}] after {s['duration_ms']:.0f} ms: {s['error']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--req", required=True, help="what to design")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--timeout", type=float, help="per-agent timeout seconds")
    a = ap.parse_args()
    if not llm.is_available():
        raise SystemExit(f"Ollama model '{llm.MODEL}' not reachable at {llm.HOST}")
    t0 = time.time()
    s = run(a.req, a.timeout)
    print("=" * 78, f"\nREQUEST: {a.req}")
    print("\n-- routing trace --")
    print("\n".join("  " + t for t in s["trace"]))
    if s["errors"]:
        print("-- errors handled --")
        print("\n".join("  " + e for e in s["errors"]))
    f = s["final_output"]
    print(f"\n-- FINAL: status={f['status']} degraded={f['degraded_agents']} coverage={f['coverage']} "
          f"time={time.time()-t0:.1f}s stats={f['stats']}")
    report(s["trace_id"])
    if s["trace_url"]:
        print("Langfuse trace:", s["trace_url"])
    for r in f["proposed_solution"]["recommendations"]:
        print(f"  * {r['objective']} [{r['confidence']}] refs={r['references']}\n      {r['recommendation']}")
    print("  Steps:", *f["proposed_solution"]["implementation_steps"], sep="\n    ")
    print("  References:", *[f"{r['id']} {r['title']}" for r in f["supporting_references"]], sep="\n    ")
    if a.json:
        print(json.dumps(f, indent=2))
    # Step 1: Langfuse sends in the background; flush before the script exits.
    flush()


if __name__ == "__main__":
    main()
