#!/usr/bin/env bash
# The whole reconstruction: SfM, pseudo-stereo depth, fusion and parsing for each row,
# then the three row clouds registered into one block cloud.
#
# Usage:
#   scripts/run_all.sh          # row1, row2, row3 and the block
#   scripts/run_all.sh row1     # one row, no block
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${IMG2SIM_PYTHON:-python}
CLI="$PY -m img2sim.cli"
ROWS=("$@"); [ ${#ROWS[@]} -eq 0 ] && ROWS=(row1 row2 row3)
log() { echo "[$(date +%H:%M:%S)] $*"; }
for row in "${ROWS[@]}"; do
  for stage in sfm stereo fuse parse; do
    log "$row: $stage"; $CLI $stage --row "$row" || { log "ERROR in $row $stage"; exit 1; }
  done
done
if [ ${#ROWS[@]} -eq 3 ]; then log "block cloud"; $CLI block || { log "ERROR in block"; exit 1; }; fi
log "ALL DONE"
