#!/bin/bash
# Stop the run-1 smoke trainer right AFTER it writes a fresh checkpoint (so run 2 warm-starts from the newest weights and nothing is lost).
OLD=4042976; F=ckpt/jumble_v1/last.pt; M0=$(stat -c %Y "$F"); echo "$(date +%T) waiting for a new $F (current mtime $M0)"
while kill -0 $OLD 2>/dev/null && [ "$(stat -c %Y "$F")" = "$M0" ]; do sleep 2; done
sleep 3                                  # the checkpoint is written to .tmp and renamed, so it is already complete; small margin
if kill -0 $OLD 2>/dev/null; then echo "$(date +%T) fresh checkpoint $(stat -c '%y' "$F"); stopping run 1 (pid $OLD)"; kill -TERM $OLD; fi
echo "$(date +%T) handoff done"
