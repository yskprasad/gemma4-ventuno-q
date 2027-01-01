#!/usr/bin/env bash
# Starts Open WebUI, connected only to the local Gemma server.   webui.sh [listen address] [port]
# Chats are kept in the Docker volume "gemma-webui". To remove the app but keep them: docker rm -f gemma-webui
set -euo pipefail; HERE="$(cd "$(dirname "$0")" && pwd)"; HOST=${1:-127.0.0.1}; PORT=${2:-3000}; API=${API:-http://127.0.0.1:8010/v1}; AUTH=${AUTH:-False}; ORIGIN=${ORIGIN:-http://127.0.0.1:$PORT;http://localhost:$PORT}
if [ "$HOST" != 127.0.0.1 ] && [ "$AUTH" != True ]; then echo "Set AUTH=True (accounts with passwords) before opening the app to the network."; exit 1; fi
[ -f "$HERE/.webui_key" ] || (umask 077; head -c 32 /dev/urandom | base64 > "$HERE/.webui_key")      # keeps people signed in across restarts
docker rm -f gemma-webui >/dev/null 2>&1 || true
docker run -d --name gemma-webui --network host --restart unless-stopped -v gemma-webui:/app/backend/data \
  -e HOST="$HOST" -e PORT="$PORT" -e WEBUI_AUTH="$AUTH" -e CORS_ALLOW_ORIGIN="$ORIGIN" -e WEBUI_SECRET_KEY="$(cat "$HERE/.webui_key")" -e WEBUI_NAME="Gemma" -e ENABLE_PERSISTENT_CONFIG=False -e ENABLE_SIGNUP=False -e ENABLE_API_KEYS="$AUTH" -e WEBUI_AUTH_COOKIE_SECURE="$AUTH" \
  -e OPENAI_API_CONFIGS='{"0":{"enable":true,"headers":{"X-OpenWebUI-Message-Id":"{{MESSAGE_ID}}"}}}' -v "$HERE/voice.js:/app/backend/open_webui/static/loader.js:ro" -e ENABLE_OLLAMA_API=False -e OPENAI_API_BASE_URL="$API" -e OPENAI_API_KEY=local -e DEFAULT_MODELS=gemma-4-12b \
  -e AUDIO_STT_ENGINE=openai -e AUDIO_STT_OPENAI_API_BASE_URL="$API" -e AUDIO_STT_OPENAI_API_KEY=local -e AUDIO_STT_MODEL=tinyasr \
  -e AUDIO_TTS_ENGINE=openai -e AUDIO_TTS_OPENAI_API_BASE_URL="$API" -e AUDIO_TTS_OPENAI_API_KEY=local -e AUDIO_TTS_MODEL=supertonic-3 -e AUDIO_TTS_VOICE=3 -e AUDIO_TTS_SPLIT_ON=punctuation \
  -e ENABLE_TITLE_GENERATION=False -e ENABLE_TAGS_GENERATION=False -e ENABLE_FOLLOW_UP_GENERATION=False -e ENABLE_AUTOCOMPLETE_GENERATION=False -e ENABLE_SEARCH_QUERY_GENERATION=False -e ENABLE_RETRIEVAL_QUERY_GENERATION=False \
  -e ENABLE_WEB_SEARCH=False -e ENABLE_IMAGE_GENERATION=False -e ENABLE_CODE_INTERPRETER=False -e ENABLE_EVALUATION_ARENA_MODELS=False -e ENABLE_MEMORIES=False \
  -e BYPASS_EMBEDDING_AND_RETRIEVAL=True -e OFFLINE_MODE=True -e HF_HUB_OFFLINE=1 -e ENABLE_VERSION_UPDATE_CHECK=False -e ENABLE_COMMUNITY_SHARING=False -e ANONYMIZED_TELEMETRY=False -e DO_NOT_TRACK=true \
  ${IMAGE:-ghcr.io/open-webui/open-webui:main-slim} >/dev/null
for i in $(seq 90); do curl -fs "http://$HOST:$PORT/health" >/dev/null 2>&1 && { echo "Open WebUI is running: http://$HOST:$PORT"; exit 0; }; sleep 1; done
echo "Open WebUI did not start; see: docker logs gemma-webui"; exit 1
