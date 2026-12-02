---
description: Pin a standing instruction so it survives compaction (add --global for every project)
argument-hint: "[--global] <instruction>"
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" pin "$ARGUMENTS"`

Confirm the result above to the user in one short sentence, and follow that instruction from now on.
