#!/bin/sh
# Download the two pinned artifacts once. Ctrl-C stops the loopback inference server.
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" != 'Darwin x86_64' ]; then
  echo 'Use llama-server for your platform with the README model command.' >&2
  exit 1
fi
mkdir -p .runtime
fetch_verified() {
  dest=$1 url=$2 digest=$3
  if [ -f "$dest" ] && echo "$digest  $dest" | shasum -a 256 -c - >/dev/null; then return; fi
  curl --fail --location --retry 2 "$url" -o "$dest.part"
  echo "$digest  $dest.part" | shasum -a 256 -c -
  mv "$dest.part" "$dest"
}
fetch_verified .runtime/llama.tar.gz 'https://github.com/ggml-org/llama.cpp/releases/download/b12823/llama-b12823-bin-macos-x64.tar.gz' ba5ca91d1017e620e1725f86fe713038ddec8cc377c57325017e129bbb732df8
if [ ! -x .runtime/llama-b12823/llama-server ]; then tar -xzf .runtime/llama.tar.gz -C .runtime; fi
fetch_verified .runtime/qwen.gguf 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf' 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
exec .runtime/llama-b12823/llama-server -m .runtime/qwen.gguf --alias forge-qwen --host 127.0.0.1 --port 8973 -c 16384 -np 2 -t 6 -ngl 0
