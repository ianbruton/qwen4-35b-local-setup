#!/bin/sh
# Minimal OpenAI-compatible smoke test against a running serve.sh instance.
set -eu

URL=${QWEN4_URL:-http://127.0.0.1:8002/v1/chat/completions}

curl -fsS "$URL" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [
      {"role": "user", "content": "Write a 3-line Python function to compute a running median."}
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0,
    "max_tokens": 512,
    "reasoning_effort": "high"
  }'
printf '\n'
