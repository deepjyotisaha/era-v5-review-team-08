#!/usr/bin/env bash
# First command of every v5prod container: the quick self check (CPU, about 7 s, mostly imports), then the requested command. A failed check stops the container (exit 2).
set -u
T0=$(date +%s)
python -m v5.selfcheck --quick || { echo "SELFCHECK FAILED" >&2; exit 2; }
echo "selfcheck ok in $(( $(date +%s) - T0 )) s"
exec "$@"
