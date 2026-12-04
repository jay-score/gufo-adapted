# syntax=docker/dockerfile:1.7
#
# Reproducible maintenance image for Qwen3.8 Flash-Next out-of-core MoE
# experiments. Build from the repository root:
#
#   docker compose -f contrib/shadow-prefetch-docker/compose.yaml build
#
# The builder uses the repository's pinned Nix toolchain (GCC 16.2, ROCm 10.1,
# XRT) and copies only the runtime closure into the final image. No host path
# or host-built binary is used.

ARG NIX_IMAGE=nixos/nix:2.36.0
FROM ${NIX_IMAGE} AS build

RUN mkdir -p /etc/nix && \
    printf '%s\n' \
      'experimental-features = nix-command flakes' \
      'accept-flake-config = true' \
      >> /etc/nix/nix.conf

COPY . /src
WORKDIR /src

ARG GUFO_FLAKE_ATTR=release
# A path flake has no Git metadata, so the flake reads this revision from the
# environment (with --impure) instead of reporting "dirty".
ARG GUFO_REVISION=unknown
ENV GUFO_REVISION=${GUFO_REVISION}

RUN nix --extra-experimental-features "nix-command flakes" build \
      --impure path:/src#${GUFO_FLAKE_ATTR} --accept-flake-config --no-link \
      --print-out-paths > /tmp/gufo-out \
 && out="$(cat /tmp/gufo-out)" \
 && mkdir -p /export/nix/store \
 && cp -a "$out" /export/gufo \
 && nix-store -qR "$out" | while read -r path; do cp -a "$path" /export/nix/store/; done

FROM ubuntu:24.04

COPY --from=build /export/nix/store /nix/store
COPY --from=build /export/gufo /opt/gufo
COPY contrib/shadow-prefetch-docker/bench-compare.sh /usr/local/bin/bench-compare.sh
COPY contrib/shadow-prefetch-docker/gufo-entrypoint.sh /usr/local/bin/gufo-entrypoint.sh
COPY contrib/shadow-prefetch-docker/qwen4-entrypoint.sh /usr/local/bin/qwen4-entrypoint.sh
RUN chmod 0755 /usr/local/bin/bench-compare.sh /usr/local/bin/gufo-entrypoint.sh \
      /usr/local/bin/qwen4-entrypoint.sh

ENV PATH=/opt/gufo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV XDG_DATA_HOME=/data/gufo

ENTRYPOINT ["/usr/local/bin/gufo-entrypoint.sh"]
CMD ["serve", "llm"]
