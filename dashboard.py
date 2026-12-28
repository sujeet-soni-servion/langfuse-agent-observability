"""Simple local dashboard (Step 7): reads the traces tracing.py saved and writes an HTML page.

    python workflow.py     # records traces
    python dashboard.py    # builds and opens dashboard.html
"""
import json
import webbrowser
from html import escape

from tracing import OUT_DIR  # the folder tracing.py writes to

# 1. Read the traces (one JSON object per line).
traces_file = OUT_DIR / "traces.jsonl"
if not traces_file.exists():
    raise SystemExit("No traces yet. Run workflow.py first.")
with open(traces_file, encoding="utf-8") as f:
    traces = [json.loads(line) for line in f]

# 2. Add up the numbers.
stage_ms = {}   # latency per stage
errors = []     # failed spans
tokens = 0      # LLM token usage
cost = 0        # estimated LLM cost

for trace in traces:
    for span in trace["spans"]:
        if span["type"] == "agent":  # "agent" spans are the workflow stages
            stage_ms[span["name"]] = stage_ms.get(span["name"], 0) + span["duration_ms"]
        if span["type"] == "generation":  # "generation" spans are LLM calls
            tokens += (span["usage"] or {}).get("total", 0)
            cost += (span["cost"] or {}).get("total", 0)
        if span["status"] == "error":
            errors.append(span)

# 3. Build the page.
page = f"""<!doctype html>
<meta charset="utf-8">
<title>Agent dashboard</title>
<style>
  body {{ font-family: sans-serif; margin: 30px; }}
  table {{ border-collapse: collapse; }}
  td, th {{ border: 1px solid #ccc; padding: 6px 12px; text-align: left; }}
  .bar {{ background: steelblue; height: 14px; }}
</style>
<h1>Agent dashboard</h1>
<p>Traces: <b>{len(traces)}</b> | Tokens: <b>{tokens}</b> | Cost: <b>${cost:.4f}</b> | Errors: <b>{len(errors)}</b></p>

<h2>Time per stage</h2>
<table><tr><th>Stage</th><th>Seconds</th><th style="width:300px">Chart</th></tr>
"""

slowest = max(stage_ms.values(), default=0) or 1
for name, ms in sorted(stage_ms.items(), key=lambda item: -item[1]):
    page += (f"<tr><td>{escape(name)}</td><td>{ms / 1000:.3f}</td>"
             f'<td><div class="bar" style="width:{ms / slowest * 100}%"></div></td></tr>')

page += "</table><h2>Traces</h2><table><tr><th>Request</th><th>Seconds</th><th>Success</th><th>Coverage</th></tr>"
for trace in traces:
    root = next(s for s in trace["spans"] if s["parent_id"] is None)  # the whole run
    scores = trace["scores"]
    page += (f"<tr><td>{escape(root['input'] or '')}</td><td>{root['duration_ms'] / 1000:.3f}</td>"
             f"<td>{'yes' if scores.get('success') else 'no'}</td><td>{scores.get('coverage', '-')}</td></tr>")

page += "</table><h2>Errors</h2><table><tr><th>Step</th><th>Error</th></tr>"
for span in errors:
    page += f"<tr><td>{escape(span['name'])}</td><td>{escape(span['error'])}</td></tr>"
page += "</table>"

# 4. Save and open it.
output = OUT_DIR / "dashboard.html"
output.write_text(page, encoding="utf-8")
print("Dashboard saved to", output)
webbrowser.open(output.resolve().as_uri())
