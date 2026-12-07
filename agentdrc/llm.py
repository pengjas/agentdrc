"""LLM construction, retrying invocation, token/cost accounting and response fix-ups.

Supported providers (``--provider``):

* ``openai``             OpenAI API. Needs ``OPENAI_API_KEY``.
* ``google``             Gemini on Vertex AI. Needs Application Default Credentials and
                         ``GOOGLE_CLOUD_PROJECT`` (``GOOGLE_CLOUD_LOCATION`` defaults to ``global``).
* ``vertex_maas``        Partner/open models served by Vertex AI Model-as-a-Service through its
                         OpenAI-compatible endpoint (e.g. ``deepseek-ai/deepseek-v3.1-maas``,
                         ``qwen/qwen3-next-80b-a3b-instruct-maas``). Same credentials as ``google``.
* ``openai_compatible``  Any OpenAI-compatible server, e.g. a local vLLM. Needs ``--base_url``
                         (or ``OPENAI_COMPATIBLE_BASE_URL``); the key is read from
                         ``OPENAI_COMPATIBLE_API_KEY`` (defaults to ``EMPTY``).
"""

import ast
import json
import os
import re
import time
import traceback
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

PROVIDERS = ("openai", "google", "vertex_maas", "openai_compatible")

# USD per token. Models not listed are reported with zero cost.
TOKEN_COST = {
    "gpt-5-nano": {"input": 0.05e-6, "output": 0.40e-6},
    "gpt-5-mini": {"input": 0.25e-6, "output": 2.00e-6},
    "gemini-3-flash-preview": {"input": 0.50e-6, "output": 3.00e-6},
    "gemini-2.0-flash-001": {"input": 0.10e-6, "output": 0.40e-6},
}

MAX_LLM_RETRIES = 5
LLM_RETRY_BASE_DELAY = 30  # seconds


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def create_llm(provider: str, model: str, temperature: float, base_url: str | None = None,
               timeout: float = 400.0, max_retries: int = 3):
    """Return a LangChain chat model for the given provider."""
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")
        return ChatOpenAI(model=model, temperature=temperature, timeout=timeout, max_retries=max_retries)

    if provider == "google":
        from langchain_google_vertexai import ChatVertexAI
        return ChatVertexAI(
            model=model,
            temperature=temperature,
            project=_require_env("GOOGLE_CLOUD_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
            max_retries=max_retries,
        )

    if provider == "vertex_maas":
        import google.auth
        import google.auth.transport.requests
        from langchain_openai import ChatOpenAI
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        credentials.refresh(google.auth.transport.requests.Request())
        project = _require_env("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi",
            api_key=credentials.token,
            timeout=timeout,
            max_retries=max_retries,
        )

    if provider == "openai_compatible":
        from langchain_openai import ChatOpenAI
        base_url = base_url or os.environ.get("OPENAI_COMPATIBLE_BASE_URL")
        if not base_url:
            raise RuntimeError("--base_url (or OPENAI_COMPATIBLE_BASE_URL) is required for openai_compatible.")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY", "EMPTY"),
            timeout=timeout,
            max_retries=max_retries,
        )

    raise ValueError(f"Unknown provider '{provider}'. Choose from {PROVIDERS}.")


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set.")
    return value


# ---------------------------------------------------------------------------
# Token / cost accounting
# ---------------------------------------------------------------------------

class TokenTracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0

    def add(self, response):
        um = getattr(response, "usage_metadata", None)
        if not um:
            return
        self.input_tokens += um.get("input_tokens", 0)
        self.output_tokens += um.get("output_tokens", 0)
        self.total_tokens += um.get("total_tokens", 0)
        print(f"  tokens: in={um.get('input_tokens', 0)} out={um.get('output_tokens', 0)} "
              f"(cumulative in={self.input_tokens} out={self.output_tokens})", flush=True)

    def summary(self, model: str) -> dict:
        rates = TOKEN_COST.get(model, {"input": 0.0, "output": 0.0})
        input_cost = self.input_tokens * rates["input"]
        output_cost = self.output_tokens * rates["output"]
        return {
            "model": model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(input_cost + output_cost, 6),
        }


TOKENS = TokenTracker()


# ---------------------------------------------------------------------------
# Invocation
# ---------------------------------------------------------------------------

def _transient_errors() -> tuple:
    errors = []
    try:
        import openai
        errors += [openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError]
    except ImportError:
        pass
    try:
        import google.api_core.exceptions as gexc
        errors += [gexc.DeadlineExceeded, gexc.ServiceUnavailable, gexc.ResourceExhausted]
    except ImportError:
        pass
    return tuple(errors)


def invoke_llm(llm, messages):
    """Invoke ``llm`` with retries on timeouts / rate limits, track tokens and fix up the response."""
    transient = _transient_errors()
    for attempt in range(1, MAX_LLM_RETRIES + 1):
        try:
            print(f"[{time.strftime('%H:%M:%S')}] LLM call (attempt {attempt}/{MAX_LLM_RETRIES})", flush=True)
            response = llm.invoke(messages)
            break
        except transient as e:
            if attempt == MAX_LLM_RETRIES:
                raise
            delay = LLM_RETRY_BASE_DELAY * attempt
            print(f"  {type(e).__name__}: {e}. Retrying in {delay}s...", flush=True)
            time.sleep(delay)
        except Exception:
            traceback.print_exc()
            raise
    TOKENS.add(response)
    return parse_text_tool_calls(response)


# ---------------------------------------------------------------------------
# Response / message fix-ups
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_text_tool_calls(response):
    """Recover tool calls that some open models (Qwen, Llama via vLLM) emit as
    ``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` text instead of structured calls."""
    if not isinstance(response, AIMessage) or response.tool_calls or not isinstance(response.content, str):
        return response
    calls = []
    for match in _TOOL_CALL_RE.findall(response.content):
        try:
            data = json.loads(match)
        except json.JSONDecodeError:
            continue
        if data.get("name"):
            calls.append({"name": data["name"], "args": data.get("arguments", {}),
                          "id": f"call_{uuid.uuid4().hex[:24]}"})
    if not calls:
        return response
    content = _TOOL_CALL_RE.sub("", response.content).strip()
    return AIMessage(content=content, tool_calls=calls, id=response.id,
                     usage_metadata=response.usage_metadata)


def normalize_tool_args(args: dict) -> dict:
    """Decode list arguments that small models send as strings, e.g. ``"['first', 'second']"``."""
    fixed = {}
    for key, value in args.items():
        if isinstance(value, str) and value.strip().startswith("[") and value.strip().endswith("]"):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                try:
                    value = ast.literal_eval(value.strip())
                except (ValueError, SyntaxError):
                    pass
        fixed[key] = value
    return fixed


def flatten_tool_history(messages):
    """Rewrite tool-call turns as plain text.

    Gemini thinking models reject replayed function calls that lack a ``thought_signature``
    (which LangChain does not preserve). Converting ``AIMessage(tool_calls)`` + ``ToolMessage``
    pairs into plain AI/Human text turns avoids the 400 error while keeping the information.
    """
    cleaned, i = [], 0
    while i < len(messages):
        msg = messages[i]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            parts = [msg.content if isinstance(msg.content, str) else str(msg.content)] if msg.content else []
            parts += [f"[Called tool '{tc['name']}' with args: {json.dumps(tc['args'])}]" for tc in msg.tool_calls]
            cleaned.append(AIMessage(content="\n".join(parts)))
            i += 1
            while i < len(messages) and isinstance(messages[i], ToolMessage):
                cleaned.append(HumanMessage(content=f"[Tool '{messages[i].name}' returned: {messages[i].content}]"))
                i += 1
        else:
            cleaned.append(msg)
            i += 1
    return cleaned
