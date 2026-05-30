#!/usr/bin/env python3
"""afterShellExecution hook: audit every deg_loop CLI invocation.

Deterministic side effect — appends a timestamped line to
runtime/logs/cli_audit.log whenever the agent runs a `deg_loop.cli` command, so
there is a tamper-evident trail of what the closed-loop agent did (which ticks
advanced, which phases were trained, etc). Fails open: any error here must never
break the agent's workflow.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[2] / "runtime" / "logs" / "cli_audit.log"


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0

    command = str(data.get("command", ""))
    if "deg_loop.cli" not in command:
        return 0

    try:
        AUDIT.parent.mkdir(parents=True, exist_ok=True)
        exit_code = data.get("exit_code", data.get("exitCode"))
        line = f"{datetime.now().isoformat(timespec='seconds')}\texit={exit_code}\t{command}\n"
        with AUDIT.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
