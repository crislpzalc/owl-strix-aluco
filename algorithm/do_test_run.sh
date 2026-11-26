#!/usr/bin/env bash
# Local offline container test. --smoke uses 8 patches; normal inference uses 4096.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
DOCKER_IMAGE_TAG="owl_algorithm"
MODEL_DIR="${OWL_TEST_MODEL_DIR:-$SCRIPT_DIR/model}"
MODE="full"
CASE_FILTER=""
SKIP_BUILD=false
INVOKE_TIMEOUT_SECONDS="${OWL_INVOKE_TIMEOUT_SECONDS:-14400}"

usage() {
    cat <<'HELP'
Usage: ./do_test_run.sh [--smoke] [--case NAME] [--timeout SECONDS] [--skip-build]
  --smoke       Run the real encoder and MIL on at most 8 clean patches (CPU smoke test).
                These predictions are only for checking the container, not evaluation.
  --case NAME   Run only this folder in test/input (e.g. real-0466).
  --timeout N   Invoke timeout in seconds (default: 14400, or OWL_INVOKE_TIMEOUT_SECONDS).
  --skip-build  Use the existing owl_algorithm image after building the current code once.
The starter's 1x1 MHA example is skipped: the real WSI predictor requires TIFF.
Each run keeps its logs and outputs in test/output/<mode>-<timestamp>-<pid>/.
HELP
}

while (($#)); do
    case "$1" in
        --smoke) MODE="smoke"; shift ;;
        --case|--timeout)
            [[ $# -ge 2 ]] || { usage >&2; exit 2; }
            if [[ "$1" == "--case" ]]; then CASE_FILTER="$2"; else INVOKE_TIMEOUT_SECONDS="$2"; fi
            shift 2 ;;
        --skip-build) SKIP_BUILD=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$INVOKE_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || { echo 'Timeout must be positive seconds' >&2; exit 2; }
[[ -z "$CASE_FILTER" || "$CASE_FILTER" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid case folder name' >&2; exit 2; }

RUN_ID="${MODE}-$(date +%Y%m%d-%H%M%S)-$$"
RUN_DIR="$SCRIPT_DIR/test/output/$RUN_ID"
RUN_LOG="$RUN_DIR/container.log"
STAGING_ROOT="$SCRIPT_DIR/test/.staging_$RUN_ID"
STAGING_INPUT_DIR="$STAGING_ROOT/input"
STAGING_OUTPUT_DIR="$STAGING_ROOT/output"
CONTAINER_NAME="owl-$RUN_ID"
TESTER_NAME="owl-tester-$RUN_ID"
NETWORK_NAME="owl-net-$RUN_ID"
VOLUME_NAME="owl-tmp-$RUN_ID"
LOG_PID=""
CONTAINER_CREATED=false
TESTER_CREATED=false
NETWORK_CREATED=false
VOLUME_CREATED=false
GPU_ARGS=()
CASES=()
export DOCKER_CLI_HINTS=false

log() {
    printf '> %s\n' "$*"
    printf '> %s\n' "$*" >> "$RUN_LOG"
}

cleanup() {
    local code=$?
    trap - EXIT
    set +e
    if [[ -n "$LOG_PID" ]]; then kill "$LOG_PID" 2>/dev/null; wait "$LOG_PID" 2>/dev/null; fi
    if $CONTAINER_CREATED; then
        docker inspect --format 'ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}' "$CONTAINER_NAME" >> "$RUN_LOG" 2>&1
        docker logs --timestamps "$CONTAINER_NAME" >> "$RUN_LOG" 2>&1
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1
    fi
    if $TESTER_CREATED; then docker rm -f "$TESTER_NAME" >/dev/null 2>&1; fi
    if $VOLUME_CREATED; then docker volume rm "$VOLUME_NAME" >/dev/null 2>&1; fi
    if $NETWORK_CREATED; then docker network rm "$NETWORK_NAME" >/dev/null 2>&1; fi
    # Only remove this run's generated staging directory, after checking its absolute path.
    if [[ -d "$STAGING_ROOT" && ! -L "$STAGING_ROOT" && "$(realpath -m -- "$STAGING_ROOT")" == "$SCRIPT_DIR/test/.staging_$RUN_ID" ]]; then
        rm -rf -- "$STAGING_ROOT"
    fi
    log "Log saved: $RUN_LOG"
    exit "$code"
}

http_status() {
    local result
    # curl already writes 000 on a timeout; do not append another 000.
    result=$(docker exec "$TESTER_NAME" curl -sS -o /dev/null -w '%{http_code}' \
        --max-time "$2" -X "$1" "http://$CONTAINER_NAME:4743/$3") || true
    printf '%s\n' "${result:-000}"
}

validate_outputs() {
    docker exec -i "$CONTAINER_NAME" python - <<'PY'
import json
import math
from pathlib import Path
import pyvips
from owl import gc_io
out = Path('/output')
years = json.loads((out / gc_io.SURVIVAL_JSON).read_text())
group = json.loads((out / gc_io.RISK_JSON).read_text())
assert isinstance(years, (int, float)) and math.isfinite(years) and years >= 0, years
assert group in gc_io.RISK_GROUPS, group
assert (out / gc_io.REPORT_PDF).read_bytes().startswith(b'%PDF')
mask = gc_io.load_mask(gc_io.find_image('/input/images/prostatectomy-tissue-mask'))
heat = pyvips.Image.new_from_file(str(out / gc_io.HEATMAP_DIR / 'output.tif'))
assert (heat.width, heat.height) == (mask.width, mask.height)
assert heat.bands == 1 and heat.format == 'uchar'
assert abs(heat.xres - mask.xres) <= max(mask.xres * 0.001, 1e-6)
assert abs(heat.yres - mask.yres) <= max(mask.yres * 0.001, 1e-6)
assert ((mask == 0).ifthenelse(heat, 0)).max() == 0
assert heat.max() > 0, 'empty heat map'
print(f'Outputs validated: {years:.4f} years, {group}, heatmap {heat.width}x{heat.height}')
PY
}

main() {
    mkdir -p "$RUN_DIR"
    trap cleanup EXIT
    log "Mode: $MODE; invoke timeout: ${INVOKE_TIMEOUT_SECONDS}s"
    for name in owl_model.json final.pt calibration.json; do
        [[ -f "$MODEL_DIR/$name" ]] || { log "Missing $MODEL_DIR/$name: copy container_model here first"; return 1; }
    done
    shopt -s nullglob
    for case_dir in "$SCRIPT_DIR/test/input"/*/; do
        local name
        name=$(basename "$case_dir")
        [[ -z "$CASE_FILTER" || "$CASE_FILTER" == "$name" ]] || continue
        if [[ -d "$case_dir/images/prostatectomy-wsi" ]] && [[ -n "$(find "$case_dir/images/prostatectomy-wsi" -maxdepth 1 -type f \( -iname '*.tif' -o -iname '*.tiff' \) -print -quit)" ]]; then
            [[ -f "$case_dir/inputs.json" ]] || { log "Missing inputs.json for $name"; return 1; }
            CASES+=("$name")
        else
            log "Skipping $name: the starter MHA is a format example, not a TIFF WSI test"
        fi
    done
    ((${#CASES[@]})) || { log 'No TIFF case selected. Add a real-<name> case in test/input or choose an existing one with --case.'; return 1; }

    docker info >/dev/null
    if ! $SKIP_BUILD; then
        log 'Building the current code'
        bash "$SCRIPT_DIR/do_build.sh"
    fi
    [[ "$(docker image inspect --format '{{index .Config.Labels "org.grand-challenge.api-method"}}' "$DOCKER_IMAGE_TAG")" == invoke ]] || { log 'Image is missing the invoke API label'; return 1; }
    if docker info --format '{{json .Runtimes}}' | grep nvidia >/dev/null && nvidia-smi >/dev/null 2>&1; then
        GPU_ARGS=(--gpus all)
        log 'NVIDIA GPU available'
    else
        log 'Running on CPU'
        if [[ "$MODE" == full ]]; then log '4096-patch CPU inference can take hours. Use --smoke for a short container check.'; fi
    fi
    if [[ "$MODE" == smoke ]]; then log 'SMOKE: at most 8 patches; this does not validate 4096-patch predictions or T4 timing'; fi

    mkdir -p -m 777 "$STAGING_INPUT_DIR" "$STAGING_OUTPUT_DIR"
    chmod -R -f o+rX "$SCRIPT_DIR/test/input" "$MODEL_DIR"
    docker volume create "$VOLUME_NAME" >/dev/null
    VOLUME_CREATED=true
    docker network create --internal "$NETWORK_NAME" >/dev/null
    NETWORK_CREATED=true
    docker run --detach --name "$TESTER_NAME" --network "$NETWORK_NAME" \
        curlimages/curl:latest sleep infinity >/dev/null
    TESTER_CREATED=true
    local test_env=(--env OWL_STRICT_INFERENCE=1)
    if [[ "$MODE" == smoke ]]; then test_env+=(--env OWL_TEST_MAX_PATCHES=8); fi
    docker run --detach --name "$CONTAINER_NAME" --platform linux/amd64 \
        "${GPU_ARGS[@]}" "${test_env[@]}" \
        --volume "$MODEL_DIR":/opt/ml/model:ro \
        --volume "$STAGING_INPUT_DIR":/input:ro --volume "$STAGING_OUTPUT_DIR":/output \
        --volume "$VOLUME_NAME":/tmp --network "$NETWORK_NAME" "$DOCKER_IMAGE_TAG" >/dev/null
    CONTAINER_CREATED=true
    # Follow immediately: CPU feature extraction can take minutes between batches.
    docker logs --follow --timestamps "$CONTAINER_NAME" &
    LOG_PID=$!
    local ready=false status
    for ((i=1; i<=30; i++)); do
        status=$(http_status GET 10 health)
        log "Health check attempt $i/30 returned $status"
        if [[ "$status" == 200 ]]; then ready=true; break; fi
        if [[ "$(docker inspect --format '{{.State.Running}}' "$CONTAINER_NAME")" != true ]]; then
            log 'Container stopped during model loading (see saved log)'; return 1
        fi
        sleep 5
    done
    $ready || { log 'Health endpoint never returned 200'; return 1; }

    for name in "${CASES[@]}"; do
        log "Provisioning $name"
        # Both paths belong to this run's staging directory; links never delete original inputs.
        [[ "$(realpath -m -- "$STAGING_ROOT")" == "$SCRIPT_DIR/test/.staging_$RUN_ID" ]] || return 1
        find "$STAGING_INPUT_DIR" -mindepth 1 -delete
        docker exec --user root "$CONTAINER_NAME" find /output -mindepth 1 -delete
        cp -rl "$SCRIPT_DIR/test/input/$name/." "$STAGING_INPUT_DIR/"
        log "Calling invoke; live progress follows (timeout ${INVOKE_TIMEOUT_SECONDS}s)"
        status=$(http_status POST "$INVOKE_TIMEOUT_SECONDS" invoke)
        if [[ "$status" != 201 ]]; then
            log "Invoke failed: expected 201, got $status. 000 means connection/timeout, not a model prediction."
            return 1
        fi
        validate_outputs
        docker exec --user root "$CONTAINER_NAME" chmod -R o+rX /output
        mkdir -p "$RUN_DIR/$name"
        cp -r "$STAGING_OUTPUT_DIR/." "$RUN_DIR/$name/"
        log "Validated outputs: $RUN_DIR/$name"
    done
    if [[ "$MODE" == smoke ]]; then
        log 'Smoke test passed. Run the full test on GPU before submission.'
    else
        log 'Full container test passed. Save the image and model with ./do_save.sh.'
    fi
}

main
