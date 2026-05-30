#!/usr/bin/env python3
"""beforeShellExecution hook: guard destructive closed-loop commands.

Deterministic safety gate. If the agent tries to wipe all runtime state
(`deg_loop.cli reset-all`) or delete the runtime/ folder, require explicit
user confirmation instead of letting it run silently. Everything else is
allowed. Fails closed (configured in hooks.json) so a crash blocks rather than
silently permits a destructive command.
"""

import json
import re
import sys

DESTRUCTIVE = [
    r"deg_loop\.cli\s+reset-all",
    r"rm\s+-rf?\s+.*runtime",
]


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        # malformed input -> let the platform decide (failClosed will block)
        print(json.dumps({"permission": "ask",
                          "user_message": "无法解析命令, 请人工确认。"}))
        return 0

    command = str(data.get("command", ""))
    for pat in DESTRUCTIVE:
        if re.search(pat, command):
            print(json.dumps({
                "permission": "ask",
                "user_message": "该命令会清空闭环运行时状态(样本库/模型/日志)，请确认后再执行。",
                "agent_message": "destructive closed-loop command flagged by guard_destructive hook",
            }))
            return 0

    print(json.dumps({"permission": "allow"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
