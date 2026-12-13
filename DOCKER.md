# Gufo SSD-Streaming Container (`ssd-streaming`)

Self-contained OCI image for running `gufo` with out-of-core MoE SSD streaming, shadow prefetch, and DFlash2 speculative decoding on AMD Strix Halo (`gfx1151`) and Strix Point (`gfx1150`) APUs.

No host ROCm, XRT, or Nix installation is required—the multi-stage `Dockerfile` builds from the repository's pinned Nix flake (pulling prebuilt ROCm 10.1 / XRT closures from `gufo.cachix.org`) and copies only the runtime closure into `ubuntu:24.04` as non-root `gufo` (`1000:1000`).

---

## 1. Prerequisites

* Linux host with AMD RDNA 3.5 GPU (`/dev/kfd` and `/dev/dri/renderD*`)
* Docker (native Linux engine, not Docker Desktop) **or** rootless Podman with `crun`
* Models stored on a fast local NVMe SSD

Check your host's `video` and `render` group IDs (needed for Docker):

```bash
getent group video render
```

---

## 2. Build the Image

Run from the repository root:

```bash
GUFO_REVISION=$(git rev-parse --short HEAD) \
  docker build --build-arg GUFO_REVISION -t gufo-ssd-streaming:local .
```

Verify the build, non-root UID, and `flash-next-q4` registration:

```bash
docker run --rm gufo-ssd-streaming:local sh -c 'id && gufo --version'
```

---

## 3. Quickstart with Docker Compose

```bash
cp .env.example .env
# Edit MODELS_DIR, CACHE_DIR, MODEL_PATH, DFLASH_MODEL_PATH, and GUFO_VIDEO_GID/GUFO_RENDER_GID
```

Ensure `CACHE_DIR` is writable by UID `1000` (or matches `GUFO_UID:GUFO_GID`), then start the server:

```bash
docker compose up -d serve
docker compose logs -f serve
```

### Smoke Test

```bash
# Wait for model weights to finish loading
while curl -s [http://127.0.0.1:18082/v1/models](http://127.0.0.1:18082/v1/models) | grep -q '"code":"loading"'; do
  sleep 2
done

# Verify OpenAI endpoint + DFlash2 + NVMe disk cache
curl -s [http://127.0.0.1:18082/v1/chat/completions](http://127.0.0.1:18082/v1/chat/completions) \
  -H "Content-Type: application/json" \
  -d '{"model":"gufo-flash-next-q4","messages":[{"role":"user","content":"Reply with OK and nothing else."}],"max_tokens":64}'
```

### Recommended 64 GiB Strix Halo Profiles (via `.env`)

| Profile | `MEMORY_BUDGET_GB` | `CTX_SIZE` | `CACHE_DISK_BYTES` | `SHADOW_PREFETCH_STREAK` |
|---|---|---|---|---|
| `db` *(default)* | `44` | `32768` | `17179869184` (16 GiB) | `3` |
| `daily` | `53.5` | `65536` | `17179869184` (16 GiB) | `3` |
| `128k` | `53.5` | `131072` | `34359738368` (32 GiB) | `3` |
| `light` | `36` | `32768` | `17179869184` (16 GiB) | `5` |

---

## 4. Standalone `docker run` / Rootless `podman run`

The image honors the same `gufo <subcommand>` contract as `ghcr.io/gufo-org/toolboxes/gufo-runtime`.

### Docker

Replace `<VIDEO_GID>` and `<RENDER_GID>` with the numeric IDs from `getent group video render`:

```bash
docker run --rm -it --init \
  --device /dev/kfd --device /dev/dri \
  --group-add <VIDEO_GID> --group-add <RENDER_GID> \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  -p 127.0.0.1:18082:18082 \
  -v /path/to/models:/mnt/models:ro \
  -v /path/to/gufo-cache:/cache:rw \
  gufo-ssd-streaming:local \
  gufo serve llm \
    --model /mnt/models/swift-1.5-qwen38-flash-next-iq4-xs/IQ4_XS/Swift-1.5-Qwen3.8-Flash-Next-IQ4_XS-00001-of-00003.gguf \
    --served-model-name gufo-flash-next-q4 \
    --speculative dflash2 \
    --dflash-model /mnt/models/dflash2/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
    --host 0.0.0.0 --port 18082 \
    --memory-budget-gb 44 -c 32768 \
    --cache-ram-bytes off --cache-disk /cache --cache-disk-bytes 17179869184 \
    --cache-slot-profile skewed --cache-router-bonus 0.75 --cache-prior-bias 0.5 \
    --shadow-prefetch-streak 3 --shadow-prefetch-max-rank 1 --ssd-stats
```

### Rootless Podman (`crun`)

```bash
podman run --rm -it --init \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --userns=keep-id:uid=1000,gid=1000 \
  --group-add keep-groups \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  -p 127.0.0.1:18082:18082 \
  -v /path/to/models:/mnt/models:ro \
  -v /path/to/gufo-cache:/cache:rw \
  gufo-ssd-streaming:local \
  gufo serve llm --model /mnt/models/... --host 0.0.0.0 --port 18082 --memory-budget-gb 44 --ssd-stats
```

---

## 5. Using with Lemonade Server

This image matches Lemonade's `gufo:rocm` container contract (`UID/GID 1000:1000`, `gufo` on `PATH`, read-only `/mnt/models` support).

### Option A: OpenAI-Compatible External Provider (Recommended for SSD Cache Persistence)

Run the container with `docker compose up -d serve` on `http://127.0.0.1:18082`, then register `http://127.0.0.1:18082/v1` as an external OpenAI-compatible provider in Lemonade. This needs zero changes to Lemonade's `backend_versions.json` and keeps your host NVMe `--cache-disk` mount persistent across restarts.

### Option B: Direct Lemonade `gufo:rocm` Container Backend

1. Push the image to a registry (e.g. `ghcr.io/jay-score/gufo-ssd-streaming:v0.42.0`) and grab its `sha256` digest:
   ```bash
   docker push ghcr.io/jay-score/gufo-ssd-streaming:v0.42.0
   docker inspect --format='{{index .RepoDigests 0}}' ghcr.io/jay-score/gufo-ssd-streaming:v0.42.0
   ```
2. Point Lemonade's `gufo:rocm` backend entry in `backend_versions.json` (and `BackendDescriptor` if building Lemonade from source) at your image digest, then restart `lemond`.
3. Pass the SSD-streaming flags via Lemonade's `--gufo-args`:
   ```text
   --memory-budget-gb 44 --cache-slot-profile skewed --cache-router-bonus 0.75 --cache-prior-bias 0.5 --shadow-prefetch-streak 3 --shadow-prefetch-max-rank 1 --ssd-stats
   ```
