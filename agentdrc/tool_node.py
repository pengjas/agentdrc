"""LangGraph node that executes the tool calls of the last AIMessage.

Each tool runs in its own process so that a hung KLayout job can be killed after
``timeout`` seconds. Results come back as ``ToolMessage``s; for the vision tool, the
rendered images are appended as an extra ``HumanMessage`` (tool messages cannot carry
images for every provider).
"""

import json
import multiprocessing
import traceback

from langchain_core.messages import HumanMessage, ToolMessage

from .llm import normalize_tool_args

# Global counter so the number of tool calls survives exceptions (e.g. recursion limit).
TOOL_CALLS = {"count": 0}


def _run_tool(tool, args, return_dict):
    try:
        return_dict["result"] = tool.invoke(args)
    except Exception:
        return_dict["error"] = traceback.format_exc()


def _image_block(block: dict, provider: str) -> dict:
    """Convert a ``{"type": "image", "base64", "mime_type"}`` block to the provider's format."""
    if provider == "google":
        return block
    return {"type": "image_url", "image_url": {"url": f"data:{block['mime_type']};base64,{block['base64']}"}}


class ToolNode:
    def __init__(self, tools: list, provider: str, timeout: int = 1200):
        self.tools_by_name = {t.name: t for t in tools}
        self.provider = provider
        self.timeout = timeout

    def __call__(self, state: dict) -> dict:
        message = state["messages"][-1]
        outputs, observation = [], []
        last_tool, timed_out = None, False

        for call in message.tool_calls:
            name, args = call["name"], normalize_tool_args(call["args"])
            last_tool = name
            print(f"\n--- TOOL CALL: {name}({args}) ---", flush=True)

            text, images = self._execute(name, args)
            if text is None:
                timed_out = True
                text = f"Error: Tool '{name}' timed out after {self.timeout} seconds and was terminated."
            print(f"--- TOOL RESULT ({name}) ---\n{text}", flush=True)

            outputs.append(ToolMessage(content=text, name=name, tool_call_id=call["id"]))
            observation.append(text)
            if images:
                outputs.append(HumanMessage(content=[
                    {"type": "text", "text": f"Rendered layout images from `{name}` "
                                             "(error marker and related shapes highlighted in bold black):"},
                    *[_image_block(b, self.provider) for b in images],
                ]))

        TOOL_CALLS["count"] = state.get("tool_call_count", 0) + len(message.tool_calls)
        return {
            "messages": outputs,
            "tool_call_count": TOOL_CALLS["count"],
            "last_tool_name": last_tool,
            "tool_timeout": timed_out,
            "agent_observation": "\n".join(observation),
        }

    def _execute(self, name: str, args: dict):
        """Return ``(text, image_blocks)``; ``text`` is None on timeout."""
        tool = self.tools_by_name.get(name)
        if tool is None:
            return f"Error: Unknown tool '{name}'. Available: {list(self.tools_by_name)}", []

        manager = multiprocessing.Manager()
        return_dict = manager.dict()
        p = multiprocessing.Process(target=_run_tool, args=(tool, args, return_dict))
        p.start()
        p.join(timeout=self.timeout)
        if p.is_alive():
            p.terminate()
            p.join()
            return None, []
        if "error" in return_dict:
            return f"Error: Tool '{name}' failed. Exception traceback:\n{return_dict['error']}", []

        result = return_dict.get("result")
        if isinstance(result, list):  # vision tool: text + image blocks
            text = "\n".join(b.get("text", "") for b in result if b.get("type") == "text").strip()
            images = [b for b in result if b.get("type") == "image"]
            return text or f"{name} executed successfully.", images
        if isinstance(result, str):
            return result, []
        return json.dumps(result), []
