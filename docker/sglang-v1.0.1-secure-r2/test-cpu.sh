#!/usr/bin/env bash
# CPU checks, run inside the built image (RECIPE_DIR defaults to this script's directory,
# SGLANG_ROOT to the image's checkout). No GPU is used. Some upstream tests fetch Hugging Face
# configs over the network.
set -euo pipefail

RECIPE_DIR=${RECIPE_DIR:-$(cd "$(dirname "$0")" && pwd)}
ROOT=${SGLANG_ROOT:-/sgl-workspace/sglang}
T=$RECIPE_DIR/tests
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export CUDA_VISIBLE_DEVICES=9
cd "$ROOT"

# The checkout is patched; put it first so the editable install cannot name another tree.
export PYTHONPATH="$T:$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
PYTEST=(python3 -m pytest -q -p no:cacheprovider -p no:warnings -p near_stub_plugin)

echo "== 1. credential redaction"
python3 "$T/test_credential_redaction.py" --root "$ROOT/python/sglang/srt" --live | tail -n 1
echo "== 2. request-content and object representation redaction"
python3 "$T/test_request_content_log_redaction.py" --root "$ROOT/python/sglang/srt" | tail -n 1
echo "== 3. admin routes, request validation and diffusion rules"
SGLANG_USE_CPU_ENGINE=1 "${PYTEST[@]}" "$T/test_admin_routes.py" "$T/test_request_validation.py" \
    "$T/test_diffusion_media_and_request_fields.py"

# 4. Upstream unit tests, compared with the same tests on an unpatched copy of the checkout.
# A test that fails on the patched tree and not on the unpatched one fails the script; a test
# that fails on both does not, so read the unpatched count.
U=test/registered/unit
M=python/sglang/multimodal_gen/test/unit
UPSTREAM=(
    $U/server_args/test_server_args.py
    $U/beam_search/test_beam_search_core.py
    $U/sampling/test_sampling_params.py
    $U/model_executor/model_runner_components/test_weight_exporter.py
    $U/mem_cache
    $U/managers
    $U/entrypoints
    $U/constrained
    $U/multimodal
    $U/function_call
    $M/test_openai_security.py
    $M/test_runtime_utils_regressions.py
    $M/test_openai_image_api.py
    $M/test_video_api_profiling.py
    $M/test_perf_dump_write.py
    $M/test_hf_diffusers_utils.py
    $M/test_multiple_task_types.py
    $M/test_http_server_auth.py
    $M/test_server_args.py
    $M/test_output_saving.py
)

git -C "$ROOT" rev-parse HEAD >/dev/null
cp -a "$ROOT" "$WORK/stock"
mapfile -t SERIES < <(awk '!/^#/ && NF == 2 {print $2}' "$RECIPE_DIR/SERIES" | sort -r)
for patch in "${SERIES[@]}"; do
    git -C "$WORK/stock" apply -R "$RECIPE_DIR/patches/$patch"
done

run_upstream() { # tree, output name, then pytest paths; the caller's environment selects the opt-ins
    local tree=$1 name=$2 rc=0
    shift 2
    (cd "$tree" && env PYTHONPATH="$T:$tree/python" SGLANG_USE_CPU_ENGINE=1 \
        "${PYTEST[@]}" --tb=long --junitxml="$WORK/$name.xml" --continue-on-collection-errors \
        --ignore="$U/multimodal/test_audio_container_decode.py" "$@") \
        > "$WORK/$name.log" 2>&1 || rc=$?
    # Exit handlers can log after pytest's summary, so it is searched for, not taken from the end.
    local summary
    summary=$(grep -E '[0-9]+ passed.* in [0-9.]+s' "$WORK/$name.log" | tail -n 1 || true)
    if [[ $rc -gt 1 || -z "$summary" ]]; then
        tail -n 30 "$WORK/$name.log"
        echo "upstream tests did not complete: $name (exit $rc)" >&2
        exit 1
    fi
    echo "$name: $summary"
}

status=0
echo "== 4. upstream unit tests with every opt-in set, unpatched and patched"
# The opt-ins let upstream tests use local files, mocked video decoding and request debug fields.
OPTINS=(SGLANG_ALLOW_LOCAL_MEDIA_PATHS=1 SGLANG_ALLOW_VIDEO_INPUTS=1
    SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS=1)
(export "${OPTINS[@]}" && run_upstream "$WORK/stock" unpatched "${UPSTREAM[@]}")
(export "${OPTINS[@]}" && run_upstream "$ROOT" patched "${UPSTREAM[@]}")
# The one expected difference: the test turns local files off in the server settings, which the
# opt-in variable set above overrides.
L=registered.unit.multimodal
python3 "$T/compare_upstream.py" "$WORK/unpatched.xml" "$WORK/patched.xml" \
    --expect "$L.test_media_input_errors.TestLocalMediaFiles::test_disallowed_rejects_every_path_alike" ||
    status=1

echo "== 5. upstream multimodal and serving tests with the image's defaults (no opt-in)"
unset SGLANG_ALLOW_LOCAL_MEDIA_PATHS SGLANG_ALLOW_VIDEO_INPUTS SGLANG_DIFFUSION_ALLOW_REQUEST_DEBUG_FIELDS
run_upstream "$WORK/stock" unpatched-defaults $U/multimodal $U/entrypoints
run_upstream "$ROOT" patched-defaults $U/multimodal $U/entrypoints
# The two named tests load a local path, which the defaults refuse; their reports do not say so.
python3 "$T/compare_upstream.py" --refusals "$WORK/unpatched-defaults.xml" "$WORK/patched-defaults.xml" \
    --expect "$L.test_media_budget::test_request_budget_spans_threads_and_source_forms" \
    --expect "$L.test_processor_trainer_import::test_trainer_uses_shared_pools_without_inference_imports" ||
    status=1

[[ $status -eq 0 ]] && echo "all checks passed"
exit $status
