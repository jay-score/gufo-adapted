# Gufo Fork Maintenance Guide (`ssd-streaming`)

Production fork of Gufo maintained on `github.com:jay-score/gufo-adapted.git` (default branch: `ssd-streaming`) for a **64 GiB AMD Strix Halo APU** (`gfx1151`, CachyOS/ROCm).

This fork ports out-of-core MoE SSD expert streaming and shadow prefetch onto upstream Gufo `v0.42.0` for running large quantized MoE models (`Qwen3.8-Flash-Next` IQ4_XS + DFlash2 speculative decoding) natively on local NVMe storage.

---

## 1. Repository & Two-Worktree Layout

| Directory | Branch | Remote Tracking | Purpose |
|---|---|---|---|
| `/home/chubbd/Projects/gufo/gufo-adapted` | `main` | `upstream/main` | Clean upstream mirror, shared `.git` object store + `rr-cache`, and untracked local tooling |
| `/home/chubbd/Projects/gufo/gufo-pr-shadow-prefetch-v040` | `ssd-streaming` | `origin/ssd-streaming` | Active fork checkout and native build directory |

**Remotes**
* `origin` — `git@github.com:jay-score/gufo-adapted.git` (default branch: `ssd-streaming`)
* `upstream` — Upstream Gufo repository

**Local-only files in `gufo-adapted` (not tracked in Git)**
* `gufo-serve` — Profile launcher for native daily use
* `gufo-eval` — Evaluation runner
* `benchmark_logs/` — Historical logs, including `v037-docker-archive/` (archived `.env` and benchmark results from the `v0.37` Docker harness)
* `gufo_moe_tuning_guide.md`, `Dockerfile.rocm-10.0-gufo` — Reference notes and legacy ROCm build file

**Rebase conflict memory**
* `git rerere` resolutions from the `v0.42.0` rebase are stored in `/home/chubbd/Projects/gufo/gufo-adapted/.git/rr-cache` and apply automatically to future rebases.

---

## 2. `v0.42.0` Patch Stack (`ssd-streaming`)

The branch is kept intentionally flat on top of upstream `v0.42.0` (`a0694759`) to minimize rebase friction:

| Commit | Scope | Upstream File Overlap |
|---|---|---|
| `75eff562` | `feat(qwen38-flash-next): port SSD streaming and shadow prefetch onto the shared engine` | Core fork patch (only commit touching upstream engine code) |
| `fc8e391b` | `chore(fork): restore shadow-prefetch docker harness and Strix Halo run guide` | None (`contrib/shadow-prefetch-docker/`, `strix_halo_build_and_run_guide.md`) |
| `HEAD` | `docs(fork): add FORK.md maintenance and rebase guide` | None (`FORK.md`) |

---

## 3. Native Build & Docker Policy

* **Daily driver (native binary):** `/home/chubbd/Projects/gufo/gufo-pr-shadow-prefetch-v040/build/gpu-test/gufo`
* **Why native:** Direct access to `/dev/kfd`, `/dev/dri/renderD128`, host ROCm/Nix toolchain, and NVMe I/O without multi-GB image rebuilds after rebases.
* **Docker harness (`contrib/shadow-prefetch-docker/`):** Reserved for repeatable A/B benchmarking (`bench-compare.sh`). Copy `gufo-adapted/benchmark_logs/v037-docker-archive/.env` into `contrib/shadow-prefetch-docker/.env` (gitignored) before running Compose benchmarks. Note: Aider evaluation uses the separate `aider-bench` container (`aider-benchmark:latest`).

### Rebuilding After Code Changes or Rebase

Run from `/home/chubbd/Projects/gufo/gufo-pr-shadow-prefetch-v040` inside the Nix dev shell:

```fish
nix develop --command cmake --build build/gpu-test -j (nproc)
./build/gpu-test/gufo --version
```

Verify that `provider flash-next-q4: available` appears first under `shared key gguf:qwen4exp`.

---

## 4. `gufo-serve` Profiles & Runtime Defaults

Launcher: `/home/chubbd/Projects/gufo/gufo-adapted/gufo-serve [profile] [extra flags...]`

| Profile | Memory Budget | Context | NVMe Disk Cache | Shadow Prefetch | Intended Use |
|---|---|---|---|---|---|
| `daily` *(default)* | `53.5 GiB` | `65536` (64K) | `16 GiB` | streak `3`, max-rank `1` | Everyday coding / long sessions |
| `128k` | `53.5 GiB` | `131072` (128K) | `32 GiB` | streak `3`, max-rank `1` | Full-repo / very long contexts |
| `db` | `44.0 GiB` | `32768` (32K) | `16 GiB` | streak `3`, max-rank `1` | Dev alongside Postgres / Docker / browsers |
| `light` | `36.0 GiB` | `32768` (32K) | `16 GiB` | streak `5`, max-rank `1` | Heavy background workload / max RAM headroom |

**Standard `v0.42.0` runtime flags**
* **Model:** `/home/chubbd/Projects/gufo/models/swift-1.5-qwen38-flash-next-iq4-xs/IQ4_XS/Swift-1.5-Qwen3.8-Flash-Next-IQ4_XS-00001-of-00003.gguf`
* **DFlash2 drafter:** `/home/chubbd/Projects/gufo/models/dflash2/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` (`--speculative dflash2`)
* **Endpoint:** `http://127.0.0.1:18082` (`--served-model-name gufo-flash-next-q4`)
* **Cache & routing:** `--cache-ram-bytes off`, `--cache-disk ~/.cache/gufo-cache`, `--cache-slot-profile skewed`, `--cache-router-bonus 0.75`, `--cache-prior-bias 0.5`, `--ssd-stats`
* **Host-RAM guard:** `v0.42.0` enforces a `4.5 GiB` host reserve at load time and automatically clamps resident expert cache capacity if other host apps are using RAM (e.g., `db` reserves ~12.5 GiB fixed allocations and assigns up to ~27.8–31.5 GiB to routed experts depending on free host RAM).

### Quick Smoke Test

```fish
# Wait until weights finish loading
while curl -s [http://127.0.0.1:18082/v1/models](http://127.0.0.1:18082/v1/models) | grep -q '"code":"loading"'
  sleep 2
end

# Verify DFlash2 decode and NVMe checkpoint persistence
curl -s [http://127.0.0.1:18082/v1/chat/completions](http://127.0.0.1:18082/v1/chat/completions) \
  -H "Content-Type: application/json" \
  -d '{"model":"gufo-flash-next-q4","messages":[{"role":"user","content":"Reply with OK and nothing else."}],"max_tokens":64}'
```

---

## 5. Milestone & Benchmark Tags

All milestone tags are pushed to `origin`. Historical branches were deleted after verification; use tags to check out any prior baseline.

| Tag | Commit | Purpose |
|---|---|---|
| `working-v040` | `f23f85be` | Last verified `v0.40` working stack before the `v0.42.0` rebase |
| `bench/v0.39.0-90728bc4` | `90728bc4` | `v0.39.0` benchmark baseline |
| `bench/v0.37.0-f079451b` | `f079451b` | `v0.37.0` benchmark baseline (archived results in `benchmark_logs/v037-docker-archive/`) |
| `research/cache-redesign-2026-10-08` | `912aa42b` | Cache-policy and Belady trace-replay research snapshot |
| `verified/linux-upstream-sync-v1` | `b094a414` | Verified Linux upstream sync checkpoint |
| `backup/pre-linux-upstream-sync` | `7fdff303` | Pre-sync safety snapshot |

### Recreating a Historical Baseline for Regression Testing

```fish
git worktree add /home/chubbd/Projects/gufo/bench-v040 working-v040
# ...build & benchmark inside nix develop, then remove when done:
git worktree remove --force /home/chubbd/Projects/gufo/bench-v040
```

---

## 6. Upstream Rebase Workflow (`v0.43.0`+)

Follow this sequence whenever pulling a new upstream Gufo release:

```fish
# 1. Tag the current known-good state before touching history
cd /home/chubbd/Projects/gufo/gufo-pr-shadow-prefetch-v040
git tag -a working-v042 -m "Verified v0.42.0 ssd-streaming + DFlash2 baseline"
git push origin working-v042

# 2. Fetch upstream and fast-forward the clean mirror worktree
git fetch upstream --tags
git -C /home/chubbd/Projects/gufo/gufo-adapted merge --ff-only upstream/main

# 3. Rebase ssd-streaming onto upstream/main (git rerere replays known resolutions)
git rebase upstream/main

# 4. Rebuild and verify extension registration
nix develop --command cmake --build build/gpu-test -j (nproc)
./build/gpu-test/gufo --version

# 5. Smoke-test with gufo-serve db + curl (Section 4), then force-push safely
git push --force-with-lease origin ssd-streaming
```

If a rebase fails badly, abort cleanly with `git rebase --abort` or restore from the `working-v042` tag.

## Acknowledgments & Prior Work

Several SSD-streaming design ideas in this fork were inspired by
[`skeggsguy/Flash-next-ssd`](https://github.com/skeggsguy/Flash-next-ssd)
and its Apple Silicon Qwen3.8-Flash-Next streaming work, including:

- **Decoupled staging / "reading room" carousel:** separating the SSD
  prefetch ring buffer from the resident expert cache so NVMe reads
  overlap with GPU compute instead of running in serial waves.
- **Lookahead expert prefetching:** predicting and prefetching experts
  ahead of the active layer to hide storage latency during decode.
- **Bounded 64 GiB memory-budget profiles & disk-backed prompt caching:**
  keeping resident weights within strict RAM budgets while persisting
  prefix/KV checkpoints on NVMe.
