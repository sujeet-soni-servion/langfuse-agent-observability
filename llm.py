from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List

from tracing import observe

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

# Step 5: Ollama runs locally and bills nothing, so prices default to 0. Set these (USD per
# 1M tokens) to estimate what the same token volume would cost on a paid model.
INPUT_COST_PER_1M = float(os.environ.get("LLM_INPUT_COST_PER_1M", "0"))
OUTPUT_COST_PER_1M = float(os.environ.get("LLM_OUTPUT_COST_PER_1M", "0"))


class LLMError(Exception):
    pass


def chat_json(system: str, user: str, timeout: float = 60.0, model: str | None = None,
              schema: Dict[str, Any] | None = None) -> Dict[str, Any]:
    print("Reached")
    body = {
        "model": model or MODEL,
        "stream": False,
        "format": schema or "json",  # a JSON schema also limits the size of the reply
        "options": {"temperature": 0, "num_predict": 700},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    req = urllib.request.Request(f"{HOST}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    # Step 2: every LLM call is a "generation" observation, which records the prompt, model
    # and parameters. It nests under whichever agent span is active when chat_json is called.
    # Step 6: any exception leaving this block is recorded on the generation as an ERROR
    # (connection failure, timeout, invalid JSON) and then re-raised to the caller.
    with observe("ollama_chat", as_type="generation", input=body["messages"],
                 model=body["model"], model_parameters=body["options"]) as gen:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                print("data")
                payload = json.loads(r.read())
                content = payload["message"]["content"]
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"ollama call failed: {e}") from e

        # Step 5: token counts come from Ollama's response; cost is estimated from them.
        # Recorded before JSON parsing so a rejected reply still counts its tokens.
        tokens_in = payload.get("prompt_eval_count", 0)
        tokens_out = payload.get("eval_count", 0)
        cost_in = tokens_in * INPUT_COST_PER_1M / 1_000_000
        cost_out = tokens_out * OUTPUT_COST_PER_1M / 1_000_000
        gen.update(output=content,
                   usage={"input": tokens_in, "output": tokens_out, "total": tokens_in + tokens_out},
                   cost={"input": cost_in, "output": cost_out, "total": cost_in + cost_out})
        try:
            out = json.loads(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"model returned invalid JSON: {content[:120]!r}") from e
        if not isinstance(out, dict):
            raise LLMError("model returned non-object JSON")
        return out


def is_available(model: str | None = None) -> bool:
    try:
        with urllib.request.urlopen(f"{HOST}/api/tags", timeout=2) as r:
            names: List[str] = [m["name"] for m in json.loads(r.read())["models"]]
        want = model or MODEL
        return any(n == want or n.startswith(want + ":") for n in names)
    except Exception:  # noqa: BLE001
        return False
