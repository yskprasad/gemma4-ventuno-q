#!/usr/bin/env bash
# Runs the web app and voice assistant on the Ventuno Q:  board.sh start | stop | status | autostart | no-autostart
# The web app is reachable from the network (HTTPS, with accounts) only once the first account exists: the first one is the administrator.
cd "$(dirname "$0")" || exit 1; mkdir -p logs; S='server.py config.json'; K='wake.py wake.json'; PY='^[^ ]*python[^ ]* '      # PY: match only running programs, not other command lines that mention them
export AUTH=True
export IMAGE=ghcr.io/open-webui/open-webui@sha256:2fd7822caace87f6280511ac393ad943eef17abfdf6951b86b39f75c91fdf0c2
if [ "${1:-}" = boot ]; then      # right after power-on: wait for the network, the clock (it starts in the past), Docker, sound and the USB microphone
  w() { local n=$1; shift; for i in $(seq "$n"); do "$@" >/dev/null 2>&1 && return; sleep 1; done; echo "gave up waiting for: $*"; }
  w 90 ip -4 route get 1.1.1.1; w 90 sh -c 'timedatectl show -p NTPSynchronized | grep -q yes'; w 90 docker info; w 30 wpctl status; w 30 sh -c 'arecord -l | grep -qi usb'; BOOT=1; set -- start
fi
IP=$(ip -4 route get 1.1.1.1 2>/dev/null | grep -oP 'src \K\S+'); N=$(hostname).local; HTTPS_PORT=${HTTPS_PORT:-8443}; A="https://$IP:$HTTPS_PORT"; M="https://$N:$HTTPS_PORT"; L="http://localhost:3000;http://127.0.0.1:3000;https://localhost:$HTTPS_PORT;https://127.0.0.1:$HTTPS_PORT"; export ORIGIN="$A;$M;$L"      # L: the browser on the board itself
case "${1:-}" in
start)
  if pgrep -f "$PY[^ ]*gemma_chat.py" >/dev/null; then echo "The command-line chat is using the NPU. Leave it with /quit first."; exit 1; fi
  if ! pgrep -f "$PY$S" >/dev/null; then nohup setsid ../venv/bin/python $S > logs/server.log 2>&1 < /dev/null & for i in $(seq 180); do grep -qs "ready on" logs/server.log && break; pgrep -f "$PY$S" >/dev/null || [ "$i" -lt 5 ] || break; sleep 1; done; fi
  grep "ready on" logs/server.log || { tail -8 logs/server.log; exit 1; }
  [ "$(docker inspect -f '{{.State.Running}}' gemma-webui 2>/dev/null)" = true ] && docker inspect -f '{{.Config.Env}}' gemma-webui | grep -qF "$ORIGIN" || bash webui.sh || exit 1
  if curl -s http://127.0.0.1:3000/api/config | grep -q '"onboarding": *true'; then echo "No account yet: the web app stays on this board only."; exit 0; fi
  sed "s/@IP@/$IP/g; s/@NAME@/$N/g; s/@PORT@/$HTTPS_PORT/g" Caddyfile.in > Caddyfile; docker rm -f gemma-https >/dev/null 2>&1
  docker run -d --name gemma-https --network host --restart unless-stopped -v "$PWD/Caddyfile:/etc/caddy/Caddyfile:ro" -v gemma-https:/data caddy:2-alpine >/dev/null && echo "Web app: $A"
  python3 - "$A" "$M" ${L//;/ } <<'P'      # the address can change
import json, os, sys
c = json.load(open("wake.json")) if os.path.exists("wake.json") else {}
if c.get("origins") != sys.argv[1:]:
    c["origins"] = sys.argv[1:]
    with open(os.open("wake.json", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f: json.dump(c, f, indent=1)
P
  # sound devices that were busy at power-on (the login screen uses them too) stay unusable until they are detected again; the system then picks its default
  [ -n "${BOOT:-}" ] && systemctl --user restart wireplumber && sleep 5
  if ! grep -qs '"api_key": *"sk-' wake.json; then echo "Hey Dysk: not signed in yet, run: ../venv/bin/python link_voice.py"
  elif ! arecord -l | grep -qi usb; then echo "Hey Dysk: no USB microphone found"
  elif ! pgrep -f "$PY$K" >/dev/null; then nohup setsid ../venv/bin/python $K > logs/wake.log 2>&1 < /dev/null & sleep 3; tail -1 logs/wake.log; fi ;;
stop)  # ask nicely and wait: killing the engine hard can leave the NPU stuck until a reboot
  pkill -TERM -f "$PY$K"; docker rm -f gemma-https gemma-webui >/dev/null 2>&1; pkill -TERM -f "$PY$S"; for i in $(seq 60); do pgrep -f "$PY$S" >/dev/null || { echo stopped; exit 0; }; sleep 1; done; echo "still stopping"; exit 1 ;;
autostart) mkdir -p ~/.config/systemd/user; sed "s|@DIR@|$PWD|g" gemma-assistant.service.in > ~/.config/systemd/user/gemma-assistant.service
  loginctl enable-linger && systemctl --user daemon-reload && systemctl --user enable gemma-assistant.service && echo "The assistant now starts with the board." ;;
no-autostart) systemctl --user disable gemma-assistant.service; loginctl disable-linger; echo "The assistant no longer starts with the board." ;;
status) systemctl --user is-enabled gemma-assistant.service 2>/dev/null | sed 's/^/auto-start: /'; docker ps --format '{{.Names}} {{.Status}}' | grep -E "gemma-"; pgrep -af "$PY$S" || echo "server not running"; pgrep -af "$PY$K" || echo "listener not running"; free -m | sed -n 2p ;;
*) echo "usage: board.sh start | stop | status | autostart | no-autostart"; exit 2 ;;
esac
