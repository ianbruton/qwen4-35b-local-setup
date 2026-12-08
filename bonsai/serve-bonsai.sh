#!/bin/sh
# Standalone launcher for PrismML Ternary Bonsai 2.5 27B on llama.cpp.
#
# Defaults follow PrismML's Bonsai-demo and presets/llama.cpp/mtp-cuda.json:
#   - Thinking mode: temp 1.0, top_p 0.95, top_k 20, min_p 0.05, presence_penalty 0.0
#   - Non-thinking (--effort off): temp 0.7, top_p 0.80, top_k 20, min_p 0.0, presence_penalty 1.5
#   - Native reasoning_effort=medium by default (avoids hard mid-thought cutoffs;
#     "low" is intentionally rejected because Bonsai 2.5 does not support it).
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

usage() {
    cat <<'EOF'
Usage: ./bonsai/serve-bonsai.sh --profile NAME [options]

Profiles (in ./bonsai/profiles/*.env):
  24gb-32k-f16   RTX 3090/4090 (24 GB): 32K ctx, f16 KV, MTP n_max=3, effort=medium
  24gb-64k-q8    RTX 3090/4090 (24 GB): 64K ctx, q8_0 KV, MTP n_max=3, effort=medium
  12gb-16k-q8    12-16 GB GPU: 16K ctx, q8_0 KV, -np 1, MTP n_max=3, effort=medium

Options:
  --profile NAME        Profile name (required; also via BONSAI_PROFILE)
  --server PATH         Path to PrismML (or stock >= b11556 for Q2_0) llama-server
  --model PATH          Path to Bonsai 2.5 GGUF (default: $BONSAI_MODEL)
  --host ADDR           Bind host (default: 127.0.0.1)
  --port PORT           Bind port (default: 8003)
  --slots N             Parallel slots -np (default from profile, usually 1)
  --effort LEVEL        medium | xhigh | off (default from profile; "low" is unsupported)
  --reasoning-budget N  Optional hard thinking-token cap (e.g., 2048 or 8192)
  --no-mtp              Disable MTP drafting (recommended for long-prompt / short-answer)
  --dry-run             Print the resolved llama-server command without executing it
  -h, --help            Show this help text
EOF
}

die() {
    printf 'serve-bonsai.sh: %s\n' "$1" >&2
    exit 2
}

is_pos_int() {
    case $1 in "" | 0* | *[!0-9]*) return 1 ;; esac
}

is_nonneg_int() {
    case $1 in "" | *[!0-9]*) return 1 ;; esac
}

PROFILE=${BONSAI_PROFILE:-}
SERVER=${BONSAI_SERVER:-llama-server}
MODEL=${BONSAI_MODEL:-}
HOST=127.0.0.1
PORT=8003
SLOTS_OVERRIDE=
EFFORT_OVERRIDE=
BUDGET=
NO_MTP=0
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case $1 in
        --profile)
            [ "$#" -ge 2 ] || die "--profile requires a value"
            PROFILE=$2
            shift 2
            ;;
        --server)
            [ "$#" -ge 2 ] || die "--server requires a value"
            SERVER=$2
            shift 2
            ;;
        --model)
            [ "$#" -ge 2 ] || die "--model requires a value"
            MODEL=$2
            shift 2
            ;;
        --host)
            [ "$#" -ge 2 ] || die "--host requires a value"
            HOST=$2
            shift 2
            ;;
        --port)
            [ "$#" -ge 2 ] || die "--port requires a value"
            PORT=$2
            shift 2
            ;;
        --slots)
            [ "$#" -ge 2 ] || die "--slots requires a value"
            SLOTS_OVERRIDE=$2
            shift 2
            ;;
        --effort)
            [ "$#" -ge 2 ] || die "--effort requires a value"
            EFFORT_OVERRIDE=$2
            shift 2
            ;;
        --reasoning-budget)
            [ "$#" -ge 2 ] || die "--reasoning-budget requires a value"
            BUDGET=$2
            shift 2
            ;;
        --no-mtp)
            NO_MTP=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

[ -n "$PROFILE" ] || die "missing --profile (try --help)"
case $PROFILE in
    *[!a-zA-Z0-9_-]*) die "invalid profile name: '$PROFILE'" ;;
esac

PROFILE_FILE="$SCRIPT_DIR/profiles/$PROFILE.env"
[ -f "$PROFILE_FILE" ] || die "unknown profile '$PROFILE' (expected $PROFILE_FILE)"

BONSAI_CONTEXT=32768
BONSAI_KV=f16
BONSAI_SLOTS=1
BONSAI_MTP_N_MAX=3
BONSAI_MTP_P_MIN=0
BONSAI_EFFORT=medium
BONSAI_ALIAS=bonsai-2.5-27b

# shellcheck disable=SC1090
. "$PROFILE_FILE"

SLOTS=${SLOTS_OVERRIDE:-$BONSAI_SLOTS}
EFFORT=${EFFORT_OVERRIDE:-$BONSAI_EFFORT}

is_pos_int "$BONSAI_CONTEXT" || die "invalid BONSAI_CONTEXT: '$BONSAI_CONTEXT'"
[ "$BONSAI_CONTEXT" -ge 4096 ] && [ "$BONSAI_CONTEXT" -le 262144 ] || die "BONSAI_CONTEXT out of range 4096..262144"

case $BONSAI_KV in
    f16 | q8_0 | q4_0) ;;
    *) die "invalid BONSAI_KV: '$BONSAI_KV'" ;;
esac

case $EFFORT in
    medium | xhigh | off) ;;
    low) die "Bonsai 2.5 does not support reasoning_effort=low (use medium, xhigh, or off)" ;;
    *) die "invalid --effort: '$EFFORT' (expected medium, xhigh, or off)" ;;
esac

is_pos_int "$SLOTS" || die "invalid --slots: '$SLOTS'"
is_pos_int "$PORT" && [ "$PORT" -le 65535 ] || die "invalid --port: '$PORT'"
if [ -n "$BUDGET" ]; then
    is_nonneg_int "$BUDGET" || die "invalid --reasoning-budget: '$BUDGET'"
fi

if [ "$DRY_RUN" -eq 0 ]; then
    [ -n "$MODEL" ] || die "missing --model (or set BONSAI_MODEL)"
    [ -f "$MODEL" ] || die "model file not found: '$MODEL'"
    if [ "${SERVER#*/}" != "$SERVER" ]; then
        [ -x "$SERVER" ] || die "llama-server not executable: '$SERVER'"
    else
        command -v "$SERVER" >/dev/null 2>&1 || die "llama-server not found in PATH"
    fi
else
    [ -n "$MODEL" ] || MODEL="./models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
fi

set -- \
    "$SERVER" \
    -m "$MODEL" \
    --host "$HOST" --port "$PORT" --alias "$BONSAI_ALIAS" \
    -np "$SLOTS" -ngl 99 -fa on -c "$BONSAI_CONTEXT" --jinja \
    -ctk "$BONSAI_KV" -ctv "$BONSAI_KV" \
    --cache-ram 0 --ctx-checkpoints 4

if [ "$EFFORT" = "off" ]; then
    set -- "$@" \
        --temp 0.7 --top-p 0.80 --top-k 20 --min-p 0 \
        --presence-penalty 1.5 --repeat-penalty 1.0 \
        --reasoning-budget 0 \
        --chat-template-kwargs '{"enable_thinking":false}'
else
    set -- "$@" \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 \
        --presence-penalty 0.0 --repeat-penalty 1.0 \
        --chat-template-kwargs "{\"enable_thinking\":true,\"reasoning_effort\":\"$EFFORT\"}"
    if [ -n "$BUDGET" ]; then
        set -- "$@" --reasoning-budget "$BUDGET"
    fi
fi

if [ "$NO_MTP" -eq 1 ] || [ "$BONSAI_MTP_N_MAX" = "0" ]; then
    set -- "$@" --spec-type none
else
    set -- "$@" \
        --spec-type draft-mtp \
        --spec-draft-n-min 0 \
        --spec-draft-n-max "$BONSAI_MTP_N_MAX" \
        --spec-draft-p-min "$BONSAI_MTP_P_MIN"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf '%s\n' "# Profile: $PROFILE (effort=$EFFORT)"
    first=1
    for arg in "$@"; do
        if [ "$first" -eq 1 ]; then
            printf '%s' "$arg"
            first=0
        else
            printf ' %s' "$arg"
        fi
    done
    printf '\n'
    exit 0
fi

exec "$@"
