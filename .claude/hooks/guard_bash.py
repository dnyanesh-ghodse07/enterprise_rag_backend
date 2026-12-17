"""PreToolUse hook: ask before commands that destroy data or change a possibly remote system."""

import json
import re
import shlex
import sys


def reason_to_ask(words: list[str]) -> str | None:
    # Skip leading VAR=value assignments and the `uv run [flags]` wrapper.
    while words and re.match(r"[A-Za-z_]\w*=", words[0]):
        words = words[1:]
    if words[:2] == ["uv", "run"]:
        words = words[2:]
        while words and words[0].startswith("-"):
            words = words[1:]
    if not words:
        return None

    tool, args = words[0].rsplit("/", 1)[-1], words[1:]
    if tool == "make":
        if {"clean", "reset"} & set(args):
            return "This deletes the local PostgreSQL and Qdrant volumes."
        if {"db-migrate", "db-rollback"} & set(args):
            return "This changes the schema of the configured database, which may be remote."
    if tool == "alembic" and {"upgrade", "downgrade", "stamp"} & set(args):
        if "local_only=true" not in args and "--sql" not in args:
            return (
                "This changes the configured database, which may be remote. "
                "Add `-x local_only=true` before the subcommand to restrict it to localhost."
            )
    if tool in ("docker", "docker-compose"):
        compose = tool == "docker-compose" or "compose" in args
        if compose and "down" in args and {"-v", "--volumes"} & set(args):
            return "This deletes the local PostgreSQL and Qdrant volumes."
        if args[:1] == ["volume"] and {"rm", "remove", "prune"} & set(args):
            return "This deletes Docker volumes."
    if tool == "fastapi" and "deploy" in args:
        return "This deploys the API."
    return None


def main() -> None:
    command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    for segment in re.split(r"&&|\|\||[;|&\n()]", command):
        try:
            words = shlex.split(segment, comments=True)
        except ValueError:  # the split landed inside a quoted string
            words = segment.split()
        if reason := reason_to_ask(words):
            print(
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "ask",
                            "permissionDecisionReason": reason,
                        }
                    }
                )
            )
            return


main()
