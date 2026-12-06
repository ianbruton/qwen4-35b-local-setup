#!/bin/sh
# Standalone launcher for Qwen4-35B-A3B (UD-IQ4_XS) on llama.cpp >= b13024.
#
# Safety invariants enforced for all profiles:
#   - Always passes -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on
#     (NEVER --load-mode none, which eagerly loads the ~32 GB shards into RAM).
#   - Validates numeric and enum parameters before execing llama-server.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

usage() {
    cat <<'EOF'
Usage: ./serve.sh --profile NAME [options]

Profiles (in ./profiles/*.env):
  24gb-49k-fast        RTX 3090/4090 (24 GB): 49K ctx, f16 KV, full GPU, MTP=2  [measured on 3090]
  24gb-128k-balanced   RTX 3090/4090 (24 GB): 128K ctx, q8_0 KV, full GPU, MTP=2 [measured on 3090]
  24gb-256k-long       RTX 3090/4090 (24 GB): 256K ctx, q8_0 KV, 12 GiB MoE cache, MTP=2 [measured on 3090]
  32gb-128k-f16        RTX 5090 (32 GB): 128K ctx, f16 KV, full GPU, MTP=2       [estimated]
  32gb-256k-full-gpu   RTX 5090 (32 GB): 256K ctx, q8_0 KV, full GPU, MTP=2      [estimated]
  32gb-256k-f16-cached RTX 5090 (32 GB): 256K ctx, f16 KV, 14 GiB MoE cache, MTP=2 [estimated]

Options:
  --profile NAME       Profile name (required; also via QWEN4_PROFILE)
  --server PATH        Path to llama-server binary (default: $LLAMA_SERVER or llama-server in PATH)
  --model PATH         Path to shard 1 GGUF (default: $QWEN4_MODEL)
  --host ADDR          Bind host (default: 127.0.0.1)
  --port PORT          Bind port (default: 8002)
  --slots N            Parallel slots -np (default from profile, usually 1)
  --threads N          Optional CPU thread count (-t N, helpful with --cpu-moe)
  --dry-run            Print the resolved llama-server command without executing it
  -h, --help           Show this help text
EOF
}

die() {
    printf 'serve.sh: %s\n' "$1" >&2
    exit 2
}

is_pos_int() {
    case $1 in "" | 0* | *[!0-9]*) return 1 ;; esac
}

is_nonneg_int() {
    case $1 in "" | *[!0-9]*) return 1 ;; esac
}

PROFILE=${QWEN4_PROFILE:-}
SERVER=${LLAMA_SERVER:-llama-server}
MODEL=${QWEN4_MODEL:-}
HOST=127.0.0.1
PORT=8002
SLOTS_OVERRIDE=
THREADS=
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
        --threads)
            [ "$#" -ge 2 ] || die "--threads requires a value"
            THREADS=$2
            shift 2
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

# Defaults overridden by the profile file
QWEN4_CONTEXT=
QWEN4_KV=
QWEN4_MTP=2
QWEN4_MOE_CACHE_MIB=0
QWEN4_SLOTS=1
QWEN4_ALIAS=qwen4-35b-a3b

# shellcheck disable=SC1090
. "$PROFILE_FILE"

SLOTS=${SLOTS_OVERRIDE:-$QWEN4_SLOTS}

is_pos_int "$QWEN4_CONTEXT" || die "invalid QWEN4_CONTEXT: '$QWEN4_CONTEXT'"
[ "$QWEN4_CONTEXT" -ge 4096 ] && [ "$QWEN4_CONTEXT" -le 262144 ] || die "QWEN4_CONTEXT out of range 4096..262144"

case $QWEN4_KV in
    f16 | q8_0 | q4_0) ;;
    *) die "invalid QWEN4_KV: '$QWEN4_KV' (expected f16, q8_0, or q4_0)" ;;
esac

case $QWEN4_MTP in
    0 | 1 | 2 | 3) ;;
    *) die "invalid QWEN4_MTP: '$QWEN4_MTP' (expected 0..3)" ;;
esac

is_nonneg_int "$QWEN4_MOE_CACHE_MIB" || die "invalid QWEN4_MOE_CACHE_MIB: '$QWEN4_MOE_CACHE_MIB'"
is_pos_int "$SLOTS" || die "invalid --slots: '$SLOTS'"
is_pos_int "$PORT" && [ "$PORT" -le 65535 ] || die "invalid --port: '$PORT'"

if [ -n "$THREADS" ]; then
    is_pos_int "$THREADS" || die "invalid --threads: '$THREADS'"
fi

if [ "$DRY_RUN" -eq 0 ]; then
    [ -n "$MODEL" ] || die "missing --model (or set QWEN4_MODEL)"
    [ -f "$MODEL" ] || die "model file not found: '$MODEL'"
    case $MODEL in
        *-00001-of-00002.gguf)
            SHARD2="${MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf"
            [ -f "$SHARD2" ] || die "missing shard 2: '$SHARD2'"
            ;;
    esac
    if [ "${SERVER#*/}" != "$SERVER" ]; then
        [ -x "$SERVER" ] || die "llama-server not executable: '$SERVER'"
    else
        command -v "$SERVER" >/dev/null 2>&1 || die "llama-server not found in PATH (pass --server /path/to/llama-server)"
    fi
else
    [ -n "$MODEL" ] || MODEL="./models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
fi

set -- \
    "$SERVER" \
    -m "$MODEL" \
    --host "$HOST" --port "$PORT" --alias "$QWEN4_ALIAS" \
    -np "$SLOTS" -ngl 99 -fa on -c "$QWEN4_CONTEXT" --jinja \
    -ctk "$QWEN4_KV" -ctv "$QWEN4_KV" \
    -ot per_layer_token_embd=CPU \
    --load-mode mmap --lazy-mode on \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0

if [ "$QWEN4_MTP" = "0" ]; then
    set -- "$@" --spec-type none
else
    set -- "$@" --spec-type draft-mtp --spec-draft-n-max "$QWEN4_MTP"
fi

if [ "$QWEN4_MOE_CACHE_MIB" -gt 0 ]; then
    set -- "$@" --cpu-moe --moe-cache-mib "$QWEN4_MOE_CACHE_MIB" --fit off
fi

if [ -n "$THREADS" ]; then
    set -- "$@" -t "$THREADS"
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf '%s\n' "# Profile: $PROFILE"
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
