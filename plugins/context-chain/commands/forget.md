---
description: Retire a pinned or detected instruction by its #id or by matching text
argument-hint: "<#id | text>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" forget "$ARGUMENTS"`

Confirm the result above to the user in one short sentence. Stop following the retired instruction.
