# Shadow-prefetch Docker harness

Reproducible A/B harness and daily-driver server for Qwen3.8 Flash-Next
out-of-core MoE streaming on a 64 GiB Strix Halo (`gfx1151`). It builds the
checkout with the pinned Nix toolchain (ROCm 10.1 and XRT included), so the
image does not reuse a host-built `gufo` or hardcoded `/opt` path.

## Quickstart

```sh
cp .env.example .env      # set MODELS_DIR, MODEL_PATH and MTP_MODEL_PATH
mkdir -p "${GUFO_DATA_DIR:-$HOME/.local/share/gufo}"
GUFO_REVISION=$(git rev-parse --short HEAD) docker compose build
docker compose up serve
```

Pass values in the shell instead of a file if you prefer:

```sh
mkdir -p "${GUFO_DATA_DIR:-$HOME/.local/share/gufo}"
MODELS_DIR=/mnt/models \
MODEL_PATH=/models/...gguf \
MTP_MODEL_PATH=/models/...gguf \
GUFO_REVISION=$(git rev-parse --short HEAD) \
docker compose build
docker compose up serve
```

All optional flags have compose-side defaults, so the shell-only form needs
only the three paths above; it does not need a `.env` file.

## Profiles

`.env.example` holds the validated 44 GiB daily profile:

| Setting | Value |
| --- | --- |
| `MEMORY_BUDGET_GB` | `44` |
| `CTX_SIZE` | `65536` |
| `SHADOW_PREFETCH_STREAK` | `3` |
| `CACHE_ROUTER_BONUS` | `0.75` |
| `CACHE_PRIOR_BIAS` | `0.5` |
| `CACHE_SLOT_PROFILE` | `skewed` |

For an optional high-RAM run, set `MEMORY_BUDGET_GB=53.5`. The planner clamps
to the host’s safe expert cache (roughly 31.1 GiB on this host) and the run
swaps during C++ compilation; 44 GiB remains the daily default.

The A/B run compares `BUDGET_HIGH` (default `44`) and `BUDGET_LOW` (default
`36`). Each budget runs with prefetch off (`--shadow-prefetch-streak 0`) and
enabled (`SHADOW_PREFETCH_STREAK` / `SHADOW_PREFETCH_STREAK_36`).

## Running the server

```sh
docker compose up serve
```

The container listens on `127.0.0.1:${GUFO_PORT:-8080}` and mounts
`MODELS_DIR` read-only at `/models` and `CACHE_DIR` at `/cache`. The host
`GUFO_DATA_DIR` (default `${HOME}/.local/share/gufo`) is mounted at `/data/gufo`
and exported as `XDG_DATA_HOME`, so `gufo model install` keeps downloaded
models on the host.

### Device groups

The compose file passes `video` and `render` by name. If the Docker daemon
cannot resolve them on your host, use the numeric IDs:

```sh
getent group video render
```

Uncomment `GUFO_VIDEO_GID` and `GUFO_RENDER_GID` in `.env` and set the printed
IDs (for example `983` and `987`). These values are host-specific and are not
hardcoded in the tracked files.

## Build provenance

The image reports the revision passed at build time. A path flake has no Git
metadata, so set:

```sh
GUFO_REVISION=$(git rev-parse --short HEAD) docker compose build
docker run --rm gufo-shadow-prefetch:local --version
```

The output should read `gufo version 0.39.0 (<revision>)`, never `(dirty)`.
The builder pins `nixos/nix:2.36.0`.

## What `bench-compare.sh` does

- Runs `gufo bench` four times with `--temperature 0`, `--ssd-stats` and
  `--repetitions ${REPETITIONS:-3}`.
- Uses prefix depths `N_DEPTH_53` (default `32768`) and `N_DEPTH_36` (default
  `16384`); override `N_PROMPT`, `N_GEN`, or both depths in `.env`.
- Reports prefill (`pp`) and generation (`tg`) tokens/s, expert-cache hit
  percentage, prefetch-in-time percentage, hard-stall milliseconds, and the
  shadow-prefetch queued/submitted counters.
- Compares the greedy `output_sha256` **per budget**: prefetch off must equal
  prefetch on at 44 GiB, and separately at 36 GiB. Prefix depths differ
  between the budgets, so hashes are not compared across budgets.
- With `CACHE_ROUTER_BONUS=0`, every repetition in a run must return the same
  greedy hash; a mismatch fails the run. With a positive bonus, warm-cache
  repetitions may route differently, so the script warns and compares the
  first repetition's hash across prefetch off/on.
- Writes `results/bench-<UTC timestamp>.md` and `.tsv`.

The script exits non-zero on a benchmark failure, a missing hash, a greedy
hash mismatch across repetitions when the residency bonus is disabled, or a
per-budget off/on mismatch.
