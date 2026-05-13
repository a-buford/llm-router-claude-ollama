#!/usr/bin/env bash
# Smoke-test the router with curl. Requires the router to be running.
set -e
BASE="${BASE:-http://localhost:11435}"

echo "=== /health ==="
curl -s "$BASE/health" | python3 -m json.tool
echo

echo "=== /routes ==="
curl -s "$BASE/routes" | python3 -m json.tool
echo

echo "=== Explain: a coding request ==="
curl -s -X POST "$BASE/explain" \
    -H "content-type: application/json" \
    -d '{"messages":[{"role":"user","content":"Why is my Python list iteration slow?"}]}' \
    | python3 -m json.tool
echo

echo "=== Explain: an agentic request (tools defined) ==="
curl -s -X POST "$BASE/explain" \
    -H "content-type: application/json" \
    -d '{
        "messages":[{"role":"user","content":"help"}],
        "tools":[{"name":"bash","description":"run shell","input_schema":{}}]
    }' \
    | python3 -m json.tool
echo

echo "=== Explain: a vision request ==="
curl -s -X POST "$BASE/explain" \
    -H "content-type: application/json" \
    -d '{
        "messages":[{"role":"user","content":[
            {"type":"text","text":"what is this"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"x"}}
        ]}]
    }' \
    | python3 -m json.tool
echo

echo "=== Live call: general question ==="
curl -s -X POST "$BASE/v1/messages" \
    -H "content-type: application/json" \
    -H "anthropic-version: 2023-06-01" \
    -d '{
        "model":"claude-anything",
        "messages":[{"role":"user","content":"Say hi in one word."}],
        "max_tokens":20
    }' \
    | python3 -m json.tool
