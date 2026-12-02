---
description: One-time, opt-in install of local semantic search (private venv + fastembed + ~30 MB model, about 200 MB on disk)
allowed-tools: Bash(python3:*)
---
!`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/cc.py" setup 2>&1 | tail -5`

Tell the user in one or two sentences whether semantic search is now ready, based on the output above. If it failed, say context-chain keeps working with keyword search and point them to ~/.context-chain/setup.log.
