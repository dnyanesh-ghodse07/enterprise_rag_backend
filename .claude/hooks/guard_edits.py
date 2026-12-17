"""PreToolUse hook: protect the lockfile, secret env files, and committed migrations."""

import json
import os
import subprocess
import sys
from pathlib import Path


def check(path: Path, root: Path) -> tuple[str, str] | None:
    if not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    if relative.as_posix() == "uv.lock":
        return "deny", "uv.lock is generated. Use `uv add`, `uv remove` or `uv lock`."
    if path.name.startswith(".env") and not path.name.endswith(".example"):
        return "ask", f"{relative} holds real credentials and is not in git."
    if relative.parent.as_posix() == "alembic/versions" and path.suffix == ".py":
        committed = (
            subprocess.run(
                ["git", "cat-file", "-e", f"HEAD:./{relative.as_posix()}"],
                cwd=root,
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        if committed:
            return "ask", (
                "This migration is committed and may already be applied. "
                "Databases that ran it will not pick up the edit; add a new migration instead."
            )
    return None


def main() -> None:
    event = json.load(sys.stdin)
    file_path = event.get("tool_input", {}).get("file_path")
    if not file_path:
        return
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event["cwd"]).resolve()
    if result := check((root / file_path).resolve(), root):
        decision, reason = result
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": decision,
                        "permissionDecisionReason": reason,
                    }
                }
            )
        )


main()
