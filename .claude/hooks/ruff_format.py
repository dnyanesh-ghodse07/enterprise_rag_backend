"""PostToolUse hook: format the edited Python file with ruff, as `make format` does."""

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
    if path.suffix != ".py" or not path.is_file() or not path.is_relative_to(root):
        return 0

    result = subprocess.run(
        ["uv", "run", "--locked", "ruff", "format", "--quiet", str(path)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        # A syntax error stops formatting; the ruff check hook reports it to Claude
        print(f"ruff format failed:\n{result.stdout}{result.stderr}", file=sys.stderr)
    return 0


sys.exit(main())
