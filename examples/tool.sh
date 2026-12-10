#!/bin/sh
# example tool runner for q4e-chat --tool-cmd: the tool name is in Q4E_TOOL_NAME, the arguments are JSON on standard input
args=$(cat)
case "$Q4E_TOOL_NAME" in
  get_weather)
    city=$(printf '%s' "$args" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("city",""))')
    case "$city" in
      Paris)    echo '{"city": "Paris", "temperature": 7, "unit": "celsius", "condition": "light rain"}' ;;
      Belgrade) echo '{"city": "Belgrade", "temperature": -2, "unit": "celsius", "condition": "snow"}' ;;
      *)        echo "{\"city\": \"$city\", \"temperature\": 15, \"unit\": \"celsius\", \"condition\": \"clear\"}" ;;
    esac ;;
  multiply)
    printf '%s' "$args" | python3 -c 'import json,sys; a=json.load(sys.stdin); print(a["a"]*a["b"])' ;;
  *) echo "unknown tool $Q4E_TOOL_NAME" ;;
esac
