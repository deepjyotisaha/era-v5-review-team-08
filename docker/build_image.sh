#!/usr/bin/env bash
# v5prod image build. NOT RUN (the lead 30 Nov: prepare only, no AWS call, no push, no cost). Run it on ONE node of the target GPU type when the lead says go.
# The warm step fills the Triton / Inductor caches for that GPU arch only (H100/H200 sm_90, B200/B300 sm_100); a different type compiles cold.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TAG=${TAG:-v5prod-train:dev}
CTX=$(mktemp -d)
rsync -a --exclude "__pycache__" --exclude "*.bak*" --exclude "cache/" --exclude "_v4_ref/" "$HERE/../" "$CTX/v5prod/"      # the v5prod tree (code + tests + STAGES.md)
cp "$HERE/Dockerfile" "$HERE/requirements-pinned.txt" "$HERE/entrypoint.sh" "$CTX/"
docker build -t "$TAG" "$CTX"
docker run --rm "$TAG" python -m v5.selfcheck --quick                       # CPU check of the built image
docker run --gpus all --name v5warm "$TAG" python -m v5.selfcheck --gpu --warm
docker commit v5warm "$TAG-warm" && docker rm v5warm
echo "built $TAG and $TAG-warm (not pushed)"
