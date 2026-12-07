"""Shared helpers for the KLayout-backed DRC tools.

Every tool renders a small KLayout Python script, writes it to disk and runs it
with ``klayout -b -r <script>``. Scripts are written to ``$AGENT_RESULT_DIR``
(set by the evaluation harness) or to the current working directory.
"""

import os
import subprocess

KLAYOUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "klayout")
LYP_FILE = os.path.join(KLAYOUT_DIR, "asap7.lyp")          # layer properties (names / colors)
DRC_RULE_FILE = os.path.join(KLAYOUT_DIR, "asap7.lydrc")   # ASAP7 DRC runset


def script_path(name: str) -> str:
    """Where to write a generated KLayout script."""
    return os.path.join(os.environ.get("AGENT_RESULT_DIR") or os.getcwd(), name)


def get_ignore_case(d, key, default=None):
    """Get a value from a dictionary with case-insensitive key matching."""
    for k, v in d.items():
        if k.lower() == key.lower():
            return v
    return default


def run_local_code(code: str = None, local_path: str = None, command: str = None, display_output: bool = True) -> str:
    """Optionally write ``code`` to ``local_path``, then run ``command``.

    Returns stderr if the command wrote anything to it, otherwise stdout.
    """
    if code and local_path:
        try:
            dir_name = os.path.dirname(local_path)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            with open(local_path, "w", encoding="utf-8") as f:
                f.write(code)
        except IOError as e:
            error_message = f"Error writing to file {local_path}: {e}"
            if display_output:
                print(error_message)
            return error_message

    output = ""
    if command:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, cwd=".")
        output, errors = result.stdout, result.stderr
        if display_output:
            if errors:
                print(f"Errors:\n{errors}")
            if output.strip():
                print(f"Output:\n{output}")
        if errors:
            return errors
    return output
