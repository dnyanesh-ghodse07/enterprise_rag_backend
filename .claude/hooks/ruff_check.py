"""PostToolUse hook: run CI's lint check on the edited file and report failures to Claude."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    event = json.load(sys.stdin)
    file_path = event.get("tool_input", {}).get("file_path")
    if not file_path:
        return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event["cwd"]).resolve()
    path = (root / file_path).resolve()
    if path.suffix != ".py" or not path.is_file():
        return 0
    if not any(path.is_relative_to(root / folder) for folder in ("app", "tests", "alembic")):
        return 0

    result = subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "ruff",
            "check",
            "--select",
            "F",
            "--output-format",
            "concise",
            "--quiet",
            str(path),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        print(f"ruff (enforced by CI):\n{result.stdout}{result.stderr}", file=sys.stderr)
        return 2  # sends stderr to Claude
    return 0


sys.exit(main())
