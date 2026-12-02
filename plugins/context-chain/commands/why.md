---
description: Show what context-chain injected recently, why each item was chosen, and the token cost
argument-hint: "[number of injections]"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" why "$ARGUMENTS"`

Show the output above to the user as-is. If something looks wrong or stale, offer /context-chain:edit or /context-chain:forget.
