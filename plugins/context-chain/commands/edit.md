---
description: Reword a stored memory by its #id
argument-hint: "<#id> <new text>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" edit "$ARGUMENTS"`

Confirm the result above to the user in one short sentence, and follow the updated memory from now on.
