#!/bin/sh
# Injects the selected draft backend only for `gufo serve llm`.
#
# Every other invocation (--version, model, diagnose, extension, chat, bench,
# ...) passes through untouched, so `docker run --rm IMAGE --version` and
# `docker compose run --rm serve model list` keep working. The benchmark
# service selects the same draft flags itself in bench-compare.sh.
set -eu

if [ "$#" -ge 2 ] && [ "$1" = "serve" ] && [ "$2" = "llm" ]; then
  mode="${SPECULATIVE:-mtp}"
  case "$mode" in
    mtp)
      if [ -z "${MTP_MODEL_PATH:-}" ]; then
        echo "gufo-entrypoint: MTP_MODEL_PATH is required for SPECULATIVE=mtp" >&2
        exit 2
      fi
      exec /opt/gufo/bin/gufo "$@" \
        --speculative mtp \
        --mtp-model "$MTP_MODEL_PATH" \
        --mtp-verify-acceptance-floor "${MTP_VERIFY_ACCEPTANCE_FLOOR:-0.15}"
      ;;
    dflash2)
      if [ -z "${DFLASH_MODEL_PATH:-}" ]; then
        echo "gufo-entrypoint: DFLASH_MODEL_PATH is required for SPECULATIVE=dflash2" >&2
        exit 2
      fi
      exec /opt/gufo/bin/gufo "$@" \
        --speculative dflash2 \
        --dflash-model "$DFLASH_MODEL_PATH"
      ;;
    off)
      exec /opt/gufo/bin/gufo "$@" --speculative off
      ;;
    *)
      echo "gufo-entrypoint: unknown SPECULATIVE=$mode (use mtp, dflash2 or off)" >&2
      exit 2
      ;;
  esac
fi

exec /opt/gufo/bin/gufo "$@"
