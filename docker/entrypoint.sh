#!/bin/sh
# Supports both:
#   1. Explicit binary calls (Lemonade / gufo-org/toolboxes contract):
#        docker run ... IMAGE gufo serve llm ...
#        docker run ... IMAGE sh -c "..."
#   2. Direct gufo subcommand calls (Docker Compose / CLI shorthand):
#        docker run ... IMAGE --version
#        docker compose up   (injects SPECULATIVE when not passed in args)
set -eu

if [ "$#" -eq 0 ]; then
  exec /opt/gufo/bin/gufo --help
fi

# Pass explicit `gufo` invocations or shell/utility commands straight through.
case "$1" in
  gufo|/opt/gufo/bin/gufo|/usr/local/bin/gufo)
    exec "$@"
    ;;
  /*|sh|bash|env)
    exec "$@"
    ;;
esac

# For Compose shorthand (`serve llm ...`), inject draft flags only if
# SPECULATIVE is set and --speculative was not already passed explicitly.
if [ "$#" -ge 2 ] && [ "$1" = "serve" ] && [ "$2" = "llm" ] && [ -n "${SPECULATIVE:-}" ]; then
  has_spec=0
  for arg in "$@"; do
    case "$arg" in
      --speculative|--speculative=*) has_spec=1 ;;
    esac
  done

  if [ "$has_spec" -eq 0 ]; then
    case "$SPECULATIVE" in
      dflash2)
        if [ -z "${DFLASH_MODEL_PATH:-}" ]; then
          echo "entrypoint: DFLASH_MODEL_PATH is required for SPECULATIVE=dflash2" >&2
          exit 2
        fi
        exec /opt/gufo/bin/gufo "$@" \
          --speculative dflash2 \
          --dflash-model "$DFLASH_MODEL_PATH"
        ;;
      mtp)
        if [ -z "${MTP_MODEL_PATH:-}" ]; then
          echo "entrypoint: MTP_MODEL_PATH is required for SPECULATIVE=mtp" >&2
          exit 2
        fi
        exec /opt/gufo/bin/gufo "$@" \
          --speculative mtp \
          --mtp-model "$MTP_MODEL_PATH" \
          --mtp-verify-acceptance-floor "${MTP_VERIFY_ACCEPTANCE_FLOOR:-0.15}"
        ;;
      off)
        exec /opt/gufo/bin/gufo "$@" --speculative off
        ;;
      *)
        echo "entrypoint: unknown SPECULATIVE=$SPECULATIVE (use dflash2, mtp, or off)" >&2
        exit 2
        ;;
    esac
  fi
fi

exec /opt/gufo/bin/gufo "$@"
