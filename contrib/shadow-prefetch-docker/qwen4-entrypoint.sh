#!/bin/sh
# Qwen4-35B-A3B comparison service. Its engine is a separate copy of
# Flash-Next's and does not stream experts, so this uses core flags only and
# Qwen4's embedded MTP head (no --mtp-model).
set -eu

: "${MODEL_PATH_QWEN4:?set MODEL_PATH_QWEN4 to serve Qwen4}"

exec /opt/gufo/bin/gufo serve llm \
  --model "$MODEL_PATH_QWEN4" \
  --speculative mtp \
  --host 0.0.0.0 --port 8080 \
  --context "${QWEN4_CTX:-16384}" \
  --cache-ram-bytes off --cache-disk /cache \
  --cache-disk-bytes "${CACHE_DISK_BYTES:-17179869184}"
