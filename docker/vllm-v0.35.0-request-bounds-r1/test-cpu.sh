#!/usr/bin/env bash
# CPU-only checks for this image. Stops at the first failure.
set -euo pipefail
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$RECIPE_DIR/tests"
SITE=/usr/local/lib/python3.14/dist-packages
export CUDA_VISIBLE_DEVICES=

step() { echo "== $1"; }

step "1 patched files match PATCHED-FILES.sha256"
(cd "$SITE" && sha256sum --check --strict --quiet "$RECIPE_DIR/PATCHED-FILES.sha256")
echo ok

step "2 multimodal hash domain and uuid opt-in checks (tests/test_mm_hash_domain.py)"
python3 "$T/test_mm_hash_domain.py" -v

step "3 request-bound checks (tests/test_request_bounds.py)"
(cd /tmp && python3 -m pytest -q -p no:cacheprovider -p no:warnings "$T/test_request_bounds.py")

echo "vLLM v0.35.0 image CPU checks passed"
