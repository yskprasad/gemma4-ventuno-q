#!/usr/bin/env bash
# Starts a private SearXNG on this board (http://127.0.0.1:8888, not reachable from the network). Needs Docker. Safe to run again.
set -euo pipefail; D="$(cd "$(dirname "$0")" && pwd)/searxng"; mkdir -p "$D"
[ -f "$D/settings.yml" ] || cat > "$D/settings.yml" <<Y
use_default_settings: true
general: {instance_name: "ventuno"}
search: {safe_search: 1, formats: [html, json]}
server: {secret_key: "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')", limiter: false, image_proxy: false}
outgoing: {request_timeout: 5.0, max_request_timeout: 8.0}
engines:      # besides the two that are on by default (Google, DuckDuckGo); an engine that refuses is left out for a while and the others carry on
  - {name: brave, disabled: false}
  - {name: qwant, disabled: false}
  - {name: yahoo, disabled: false}
Y
docker rm -f gemma-searxng >/dev/null 2>&1 || true
docker run -d --name gemma-searxng --restart unless-stopped --memory 512m -p 127.0.0.1:8888:8080 -v "$D/settings.yml:/etc/searxng/settings.yml:ro" searxng/searxng:latest >/dev/null
for i in $(seq 40); do curl -fs "http://127.0.0.1:8888/healthz" >/dev/null 2>&1 && { echo "SearXNG is running"; exit 0; }; sleep 1; done
echo "SearXNG did not start; see: docker logs gemma-searxng"; exit 1
