# Shadow-prefetch Docker harness

Reproducible A/B harness for Qwen3.8 Flash-Next out-of-core MoE streaming on a
64 GiB Strix Halo (`gfx1151`). It builds the checkout with the pinned Nix
toolchain (ROCm 10.1 and XRT included), so the image does not reuse a
host-built `gufo` or hardcoded `/opt` path.

## Quickstart

```sh
cp .env.example .env      # set MODELS_DIR, CACHE_DIR and the two model paths
docker compose build
./bench-compare.sh
```

Pass values in the shell instead of a file if you prefer:

```sh
docker compose build
MODELS_DIR=/mnt/models MODEL_PATH=/models/...gguf \
MTP_MODEL_PATH=/models/...gguf ./bench-compare.sh
```

## Profiles

`.env.example` holds the 64 GiB profile:

| Setting | Value |
| --- | --- |
| `MEMORY_BUDGET_GB` | `53.5` |
| `CTX_SIZE` | `65536` |
| `SHADOW_PREFETCH_STREAK` | `3` |
| `CACHE_ROUTER_BONUS` | `0.75` |
| `CACHE_PRIOR_BIAS` | `0.5` |
| `CACHE_SLOT_PROFILE` | `skewed` |

The A/B run always compares `BUDGET_HIGH` (default `53.5`) and `BUDGET_LOW`
(default `36`). Each budget runs with prefetch off (`--shadow-prefetch-streak
0`) and enabled (`SHADOW_PREFETCH_STREAK` / `SHADOW_PREFETCH_STREAK_36`).

## Running the server

```sh
docker compose up serve
```

The container listens on `127.0.0.1:${GUFO_PORT:-8080}` and mounts
`MODELS_DIR` read-only at `/models` and `CACHE_DIR` at `/cache`.

## What `bench-compare.sh` does

- Runs `gufo bench` four times with `--temperature 0`, `--ssd-stats` and
  `--repetitions ${REPETITIONS:-3}`.
- Uses prefix depths `N_DEPTH_53` (default `32768`) and `N_DEPTH_36` (default
  `16384`); override `N_PROMPT`, `N_GEN`, or both depths in `.env`.
- Reports prefill (`pp`) and generation (`tg`) tokens/s, expert-cache hit
  percentage, prefetch-in-time percentage, hard-stall milliseconds, and the
  shadow-prefetch queued/submitted counters.
- Compares the greedy `output_sha256` **per budget**: prefetch off must equal
  prefetch on at 53.5 GiB, and separately at 36 GiB. Prefix depths differ
  between the budgets, so hashes are not compared across budgets.
- With `CACHE_ROUTER_BONUS=0`, every repetition in a run must return the same
  greedy hash; a mismatch fails the run. With a positive bonus, warm-cache
  repetitions may route differently, so the script warns and compares the
  first repetition's hash across prefetch off/on.
- Writes `results/bench-<UTC timestamp>.md` and `.tsv`.

The script exits non-zero on a benchmark failure, a missing hash, a greedy
hash mismatch across repetitions when the residency bonus is disabled, or a
per-budget off/on mismatch.
