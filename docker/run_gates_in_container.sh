#!/usr/bin/env bash
# Runs the v5prod CPU gates inside the image (no GPU needed). The corpus-v1 gate needs the shards mounted at $V5_CORPUS_V1 (read only); without them it is skipped.
#   docker run --rm -v <shards dir>:/data/corpus-v1/shards:ro IMAGE bash docker/run_gates_in_container.sh
set -u
cd /root/v5prod
if [ ! -d "${V5_CORPUS_V1:-/nonexistent}" ]; then echo "corpus-v1 shards not mounted at ${V5_CORPUS_V1:-}: test_corpus_v1 will fail (expected when not mounted)"; fi
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} bash tests/run_cpu_gates.sh | tee /workspace/run/cpu_gates.log
grep -v -E "_PASS$|PARITY_PASS" /workspace/run/cpu_gates.log && { echo "SOME GATES DID NOT PASS"; exit 1; } || echo "ALL CPU GATES PASS"
