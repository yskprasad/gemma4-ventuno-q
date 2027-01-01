#!/usr/bin/env bash
# Installs the model, the loader and (optionally) the web app and voice assistant on an Arduino Ventuno Q.
#   install.sh [--chat-only] [--accept-license]       Safe to run again; finished downloads are kept.
# Never uses sudo. It tells you what to install if something is missing.
set -euo pipefail; cd "$(dirname "$0")"
MODEL_REPO=${MODEL_REPO:-yskprasad/gemma-4-12B-it-qat-ventuno-q-npu}; RELEASE=${RELEASE:-https://github.com/yskprasad/gemma4-ventuno-q/releases/download/v1.0.0}
SHERPA=https://github.com/k2-fsa/sherpa-onnx/releases/download; TINYASR=https://raw.githubusercontent.com/dkaraush/tinyasr/388ffb2/models
CHAT=; LIC=; for a in "$@"; do case $a in --chat-only) CHAT=1 ;; --accept-license) LIC=--accept-license ;; *) sed -n 2,4p "$0"; exit 2 ;; esac; done
say() { printf '\n== %s\n' "$*"; }; get() { [ -s "$2" ] || { curl -fL --retry 3 -sS -o "$2.part" "$1" && mv "$2.part" "$2"; }; }

[ "$(uname -m)" = aarch64 ] || { echo "This is for the Ventuno Q (64-bit ARM)."; exit 1; }
miss=(); python3 -c 'import ensurepip' 2>/dev/null || miss+=(python3-venv); [ -e /usr/lib/aarch64-linux-gnu/libatomic.so.1 ] || miss+=(libatomic1)
command -v curl >/dev/null || miss+=(curl); [ -n "$CHAT" ] || { command -v arecord >/dev/null || miss+=(alsa-utils); }
[ ${#miss[@]} = 0 ] || { echo "Please install these first:  sudo apt install ${miss[*]}"; exit 1; }

say "Python packages"; [ -x venv/bin/python ] || python3 -m venv venv
venv/bin/pip install -q --disable-pip-version-check -r requirements.txt; [ -n "$CHAT" ] || venv/bin/pip install -q --disable-pip-version-check -r assistant/requirements.txt

say "Loader"; get "$RELEASE/gemma-npu" loader/gemma-npu; chmod +x loader/gemma-npu
say "Model (8.8 GB, $MODEL_REPO)"; HF_HUB_DISABLE_TELEMETRY=1 venv/bin/hf download "$MODEL_REPO" --local-dir model >/dev/null
say "Qualcomm runtime"; venv/bin/python loader/get_runtime.py model $LIC

if [ -z "$CHAT" ]; then
  say "Speech models"; A=assistant/models; mkdir -p $A/asr $A/tts $A/wake
  get "$RELEASE/libtinyasr.so" $A/asr/libtinyasr.so
  for f in en-es-it-pt.tzf silero_vad.onnx tinylid.bin tinypar.tpar; do [ -s $A/asr/$f ] || { get $TINYASR/$f.gz $A/asr/$f.gz; gunzip -f $A/asr/$f.gz; }; done
  T=sherpa-onnx-supertonic-3-tts-int8-2026-05-11; [ -s $A/tts/supertonic/voice.bin ] || { get $SHERPA/tts-models/$T.tar.bz2 $A/tts/$T.tar.bz2; python3 -m tarfile --filter data -e $A/tts/$T.tar.bz2 $A/tts; rm -rf $A/tts/supertonic $A/tts/$T.tar.bz2; mv $A/tts/$T $A/tts/supertonic; }
  K=sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20; if [ ! -s $A/wake/en.phone ]; then
    get $SHERPA/kws-models/$K.tar.bz2 $A/$K.tar.bz2; python3 -m tarfile --filter data -e $A/$K.tar.bz2 $A; e=epoch-13-avg-2-chunk-16-left-64
    cp $A/$K/encoder-$e.int8.onnx $A/wake/encoder.onnx; cp $A/$K/decoder-$e.onnx $A/wake/decoder.onnx; cp $A/$K/joiner-$e.int8.onnx $A/wake/joiner.onnx; cp $A/$K/{tokens.txt,en.phone} $A/wake/; rm -rf "${A:?}/$K" $A/$K.tar.bz2; fi
fi
say "Done"; echo "Try it:   venv/bin/python loader/gemma_chat.py -p \"What is the capital of France?\""
echo "Search:   bash loader/setup_search.sh      (private web search, needs Docker)"; [ -n "$CHAT" ] || echo "Web app:  bash assistant/board.sh start     (see docs/assistant.md)"
