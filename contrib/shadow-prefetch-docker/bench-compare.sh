#!/usr/bin/env bash
# A/B benchmark for Qwen3.8 Flash-Next out-of-core expert streaming.
#
# Host use (after `docker compose ... build`):
#   ./bench-compare.sh
#
# Inside the compose `bench` service this runs four `gufo bench` passes:
# 44 GiB off/on and 36 GiB off/on, compares the greedy hashes per budget,
# and writes a Markdown/TSV summary under results/.
set -euo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" != "--in-container" ]]; then
  command -v docker >/dev/null 2>&1 || {
    echo "bench-compare.sh: docker is required on the host" >&2
    exit 1
  }
  compose=(docker compose --project-directory "$ROOT" -f "$ROOT/compose.yaml"
           --profile bench)
  if [[ -f "$ROOT/.env" ]]; then
    compose+=(--env-file "$ROOT/.env")
  fi
  mkdir -p "$ROOT/results"
  "${compose[@]}" build
  exec "${compose[@]}" run --rm bench
fi

fail() {
  echo "bench-compare.sh: $*" >&2
  exit 1
}

trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

metric() {
  local file="$1" want="$2"
  awk -F'|' -v want="$want" '
    function t(s) {
      gsub(/^[ \t]+|[ \t]+$/, "", s)
      return s
    }
    {
      name = t($5)
      if (name != want)
        next
      value = t($6)
      sub(/ ±.*/, "", value)
      print value
      exit
    }' "$file"
}

stat_value() {
  local file="$1" key="$2"
  awk -F: -v key="$key" '
    $1 ~ "^[ \t]*" key "[ \t]*$" {
      value = $2
      gsub(/[ \t%]/, "", value)
      print value
      exit
    }' "$file"
}

unique_hash() {
  local file="$1"
  grep -oE 'output_sha256=[0-9a-f]+' "$file" | cut -d= -f2 | sort -u
}

[[ -n "${MODEL_PATH:-}" ]] || fail "MODEL_PATH is empty"
[[ -r "$MODEL_PATH" ]] || fail "model is not readable: $MODEL_PATH"
command -v gufo >/dev/null 2>&1 || fail "gufo is not on PATH"

SPECULATIVE="${SPECULATIVE:-mtp}"
DRAFT_ARGS=()
case "$SPECULATIVE" in
  mtp)
    [[ -n "${MTP_MODEL_PATH:-}" ]] || fail "MTP_MODEL_PATH is empty"
    [[ -r "$MTP_MODEL_PATH" ]] || fail "MTP model is not readable: $MTP_MODEL_PATH"
    DRAFT_ARGS=(--speculative mtp --mtp-model "$MTP_MODEL_PATH"
                --mtp-verify-acceptance-floor "${MTP_VERIFY_ACCEPTANCE_FLOOR:-0.15}")
    ;;
  dflash2)
    [[ -n "${DFLASH_MODEL_PATH:-}" ]] || fail "DFLASH_MODEL_PATH is empty"
    [[ -r "$DFLASH_MODEL_PATH" ]] || fail "DFlash2 model is not readable: $DFLASH_MODEL_PATH"
    DRAFT_ARGS=(--speculative dflash2 --dflash-model "$DFLASH_MODEL_PATH")
    ;;
  off)
    DRAFT_ARGS=(--speculative off)
    ;;
  *)
    fail "unknown SPECULATIVE=$SPECULATIVE (use mtp, dflash2 or off)"
    ;;
esac

N_PROMPT="${N_PROMPT:-4096}"
N_GEN="${N_GEN:-128}"
N_DEPTH_53="${N_DEPTH_53:-32768}"
N_DEPTH_36="${N_DEPTH_36:-16384}"
REPETITIONS="${REPETITIONS:-3}"
BUDGET_HIGH="${BUDGET_HIGH:-44}"
BUDGET_LOW="${BUDGET_LOW:-36}"
CTX_SIZE="${CTX_SIZE:-65536}"
CTX_SIZE_36="${CTX_SIZE_36:-32768}"
SHADOW_PREFETCH_STREAK="${SHADOW_PREFETCH_STREAK:-3}"
SHADOW_PREFETCH_STREAK_36="${SHADOW_PREFETCH_STREAK_36:-3}"
SHADOW_PREFETCH_MAX_RANK="${SHADOW_PREFETCH_MAX_RANK:-1}"
SHADOW_PREFETCH_ACCEPTED_ONLY="${SHADOW_PREFETCH_ACCEPTED_ONLY:-0}"
STRICT_ARGS=()
if [[ "$SHADOW_PREFETCH_ACCEPTED_ONLY" != 0 ]]; then
  STRICT_ARGS=(--shadow-prefetch-accepted-only)
fi
CACHE_ROUTER_BONUS="${CACHE_ROUTER_BONUS:-0.75}"
if awk -v b="$CACHE_ROUTER_BONUS" 'BEGIN { exit !(b + 0) }'; then
  BONUS_ENABLED=1
else
  BONUS_ENABLED=0
fi
CACHE_PRIOR_BIAS="${CACHE_PRIOR_BIAS:-0.5}"
CACHE_SLOT_PROFILE="${CACHE_SLOT_PROFILE:-skewed}"
RESULTS_DIR="${RESULTS_DIR:-/results}"

for pair in "$BUDGET_HIGH:$CTX_SIZE:$N_DEPTH_53" \
            "$BUDGET_LOW:$CTX_SIZE_36:$N_DEPTH_36"; do
  IFS=: read -r budget context depth <<<"$pair"
  awk -v budget="$budget" -v context="$context" -v depth="$depth" \
      -v prompt="$N_PROMPT" -v gen="$N_GEN" 'BEGIN {
        if (depth + prompt + gen >= context) {
          printf "workload does not fit: depth=%d prompt=%d gen=%d context=%d\n",
                 depth, prompt, gen, context > "/dev/stderr"
          exit 1
        }
      }' || fail "invalid benchmark workload for budget ${budget} GiB"
done

mkdir -p "$RESULTS_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
markdown="$RESULTS_DIR/bench-${stamp}.md"
tsv="$RESULTS_DIR/bench-${stamp}.tsv"

rows=()
hashes=()

run_case() {
  local label="$1" budget="$2" depth="$3" streak="$4"
  local stdout stderr pp tg hash cache_hit in_time stall shadow_queued shadow_submitted
  stdout="$(mktemp)"
  stderr="$(mktemp)"

  if ! gufo bench \
      -m "$MODEL_PATH" \
      "${DRAFT_ARGS[@]}" \
      --n-prompt "$N_PROMPT" --n-gen "$N_GEN" --n-depth "$depth" \
      --repetitions "$REPETITIONS" --temperature 0 --verbose \
      --memory-budget-gb "$budget" \
      --cache-slot-profile "$CACHE_SLOT_PROFILE" \
      --cache-router-bonus "$CACHE_ROUTER_BONUS" \
      --cache-prior-bias "$CACHE_PRIOR_BIAS" \
      --shadow-prefetch-streak "$streak" \
      --shadow-prefetch-max-rank "$SHADOW_PREFETCH_MAX_RANK" \
      "${STRICT_ARGS[@]}" \
      --ssd-stats >"$stdout" 2>"$stderr"; then
    cat "$stdout" >&2
    cat "$stderr" >&2
    fail "gufo bench failed for ${label}"
  fi

  pp="$(metric "$stdout" "pp${N_PROMPT} @ d${depth}")"
  tg="$(metric "$stdout" "tg${N_GEN} @ d${depth}")"
  [[ -n "$pp" && -n "$tg" ]] || {
    cat "$stdout" >&2
    fail "could not parse pp/tg for ${label}"
  }

  hash="$(unique_hash "$stderr" | head -1)"
  [[ -n "$hash" ]] || {
    cat "$stderr" >&2
    fail "no greedy output hash for ${label}"
  }
  local hash_count
  hash_count="$(unique_hash "$stderr" | wc -l)"
  if [[ "$hash_count" -gt 1 ]]; then
    if [[ "$BONUS_ENABLED" -eq 0 ]]; then
      cat "$stderr" >&2
      fail "greedy output changed across repetitions for ${label}"
    fi
    echo "  ${label}: warm-cache repetitions changed routing (residency bonus); using the first hash for equivalence" >&2
  fi

  cache_hit="$(stat_value "$stderr" cache_hit_pct)"
  in_time="$(stat_value "$stderr" prefetched_in_time_pct)"
  stall="$(stat_value "$stderr" hard_stall_ms)"
  shadow_queued="$(stat_value "$stderr" shadow_queued)"
  shadow_submitted="$(stat_value "$stderr" shadow_submitted)"

  rows+=("$(printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
    "$budget GiB" "$label" "$pp" "$tg" "${cache_hit:--}" "${in_time:--}" \
    "${stall:--}" "${shadow_queued:--}" "${shadow_submitted:--}" "$hash")")
  hashes+=("$(printf '%s|%s' "$budget" "$hash")")
  echo "  ${label}: pp=${pp} tg=${tg} cache_hit=${cache_hit}% stall=${stall}ms"
  rm -f "$stdout" "$stderr"
}

echo "Benchmark: pp${N_PROMPT}/tg${N_GEN}, ${REPETITIONS} repetitions, greedy"
run_case "off" "$BUDGET_HIGH" "$N_DEPTH_53" 0
run_case "streak ${SHADOW_PREFETCH_STREAK}" "$BUDGET_HIGH" "$N_DEPTH_53" \
  "$SHADOW_PREFETCH_STREAK"
run_case "off" "$BUDGET_LOW" "$N_DEPTH_36" 0
run_case "streak ${SHADOW_PREFETCH_STREAK_36}" "$BUDGET_LOW" "$N_DEPTH_36" \
  "$SHADOW_PREFETCH_STREAK_36"

check_pair() {
  local budget="$1" off="$2" on="$3"
  [[ "$off" == "$on" ]] || fail \
    "greedy output differs at ${budget} GiB: off=${off} on=${on}"
}

check_pair "$BUDGET_HIGH" "${hashes[0]#*|}" "${hashes[1]#*|}"
check_pair "$BUDGET_LOW" "${hashes[2]#*|}" "${hashes[3]#*|}"

{
  echo "# Qwen3.8 Flash-Next out-of-core A/B"
  echo
  echo "Generated: ${stamp}"
  echo
  echo "| Budget | Prefetch | pp${N_PROMPT} (t/s) | tg${N_GEN} (t/s) | Expert cache hit | Prefetch in time | Hard stall (ms) | Shadow queued | Shadow submitted | Greedy SHA-256 |"
  echo "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
  for row in "${rows[@]}"; do
    IFS='|' read -r budget prefetch pp tg hit in_time stall shadow_q shadow_s hash <<<"$row"
    echo "| ${budget} | ${prefetch} | ${pp} | ${tg} | ${hit}% | ${in_time}% | ${stall} | ${shadow_q} | ${shadow_s} | ${hash} |"
  done
  echo
  echo "Greedy output is identical with prefetch off and on in each budget; prefix depths are ${N_DEPTH_53} and ${N_DEPTH_36} tokens. The hash column is the first repetition; later warm-cache repetitions may route differently under the residency bonus."
} | tee "$markdown"

{
  printf 'budget_gib\tprefetch\tpp_tps\ttg_tps\tcache_hit_pct\tprefetch_in_time_pct\thard_stall_ms\tshadow_queued\tshadow_submitted\tgreedy_sha256\n'
  for row in "${rows[@]}"; do
    IFS='|' read -r budget prefetch pp tg hit in_time stall shadow_q shadow_s hash <<<"$row"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${budget% GiB}" "$prefetch" "$pp" "$tg" "$hit" "$in_time" "$stall" \
      "$shadow_q" "$shadow_s" "$hash"
  done
} >"$tsv"

echo "Wrote ${markdown} and ${tsv}"
