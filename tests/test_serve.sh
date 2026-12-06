#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

sh -n "$ROOT/serve.sh"
sh -n "$ROOT/examples/request.sh"

for profile in \
    24gb-49k-fast \
    24gb-128k-balanced \
    24gb-256k-long \
    32gb-128k-f16 \
    32gb-256k-full-gpu \
    32gb-256k-f16-cached; do
    out=$("$ROOT/serve.sh" --profile "$profile" --dry-run)
    printf '%s\n' "$out" | grep -q -- "-ot per_layer_token_embd=CPU"
    printf '%s\n' "$out" | grep -q -- "--load-mode mmap --lazy-mode on"
    printf '%s\n' "$out" | grep -q -- "--spec-type draft-mtp --spec-draft-n-max 2"
    if printf '%s\n' "$out" | grep -q -- "--load-mode none"; then
        printf 'FAIL: %s emitted forbidden --load-mode none\n' "$profile" >&2
        exit 1
    fi
done

# Verify MoE cache flags appear ONLY on cached profiles
"$ROOT/serve.sh" --profile 24gb-256k-long --dry-run | grep -q -- "--cpu-moe --moe-cache-mib 12288 --fit off"
"$ROOT/serve.sh" --profile 32gb-256k-f16-cached --dry-run | grep -q -- "--cpu-moe --moe-cache-mib 14336 --fit off"
if "$ROOT/serve.sh" --profile 32gb-256k-full-gpu --dry-run | grep -q -- "--cpu-moe"; then
    printf 'FAIL: 32gb-256k-full-gpu should stay full GPU\n' >&2
    exit 1
fi

# Verify invalid profile is rejected
if "$ROOT/serve.sh" --profile ../etc/passwd --dry-run >/dev/null 2>&1; then
    printf 'FAIL: path traversal profile name should be rejected\n' >&2
    exit 1
fi

# Verify Python compaction example compiles and preserves prefix + fallback rules
python3 -B - "$ROOT/compaction/samesum_example.py" <<'PY'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("samesum_example", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
tools = [{"type": "function", "function": {"name": "read"}}]
req = mod.build_compaction_request(model="qwen4-35b-a3b", messages=msgs, tools=tools)
assert req["messages"][:2] == msgs
assert req["tools"] == tools
assert req["reasoning_effort"] in {"low", "high", "xhigh"}
assert mod.extract_valid_summary({"choices": [{"finish_reason": "stop", "message": {"content": "## Goal\nOK"}}]}) == "## Goal\nOK"
assert mod.extract_valid_summary({"choices": [{"finish_reason": "length", "message": {"content": "cut"}}]}) is None
assert mod.extract_valid_summary({"choices": [{"finish_reason": "stop", "message": {"content": "", "tool_calls": [{}]}}]}) is None
PY

printf 'OK: all 6 Qwen4 profiles, compaction helper, and safety checks passed\n'
