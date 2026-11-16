#!/usr/bin/env bash
# Smoke test for the served Qwen3.8-Flash-Next endpoint.
#
#   ./smoke-test.sh [PORT]     waits for readiness, sends one completion,
#                              prints prefill/decode timing
set -euo pipefail

PORT="${1:-8000}"
URL="http://127.0.0.1:${PORT}/v1"
MODEL="${MODEL:-qwen3.8-flash-next}"

echo ">> waiting for $URL/models (this can take 10-15 min on first boot)..."
until curl -sf -o /dev/null "$URL/models"; do sleep 15; done
echo ">> engine up. sending completion..."
curl -sf "$URL/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",
       \"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: ok\"}],
       \"max_tokens\":50,
       \"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  | python3 -c "
import json, sys, time
d = json.load(sys.stdin)
u = d['usage']
msg = d['choices'][0]['message']['content']
tok = u['completion_tokens']
print(f\">> answer: {msg!r}  ({tok} tokens, {u['prompt_tokens']} prompt)\")"
echo ">> SMOKE OK"
