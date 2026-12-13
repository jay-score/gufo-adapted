# syntax=docker/dockerfile:1.7
#
# Reproducible OCI image for Gufo SSD-streaming + shadow-prefetch on AMD
# Strix Halo (gfx1151) / Strix Point (gfx1150).
#
# Build from the repository root:
#   GUFO_REVISION=$(git rev-parse --short HEAD) \
#     docker build --build-arg GUFO_REVISION -t gufo-ssd-streaming:local .
#
# Compatible with Docker Compose, standalone docker/podman run, and Lemonade's
# container backend contract (UID/GID 1000:1000, `gufo` on PATH).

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

ARG GUFO_REVISION=unknown
LABEL org.opencontainers.image.title="gufo-ssd-streaming" \
      org.opencontainers.image.description="Gufo MoE SSD streaming and shadow prefetch for AMD Strix Halo" \
      org.opencontainers.image.source="https://github.com/jay-score/gufo-adapted" \
      org.opencontainers.image.revision="${GUFO_REVISION}"

# Match gufo-org/toolboxes and Lemonade ContainerPolicy: non-root UID/GID 1000:1000.
RUN userdel -r ubuntu 2>/dev/null || true \
 && groupadd -g 1000 gufo \
 && useradd -u 1000 -g 1000 -m -s /bin/sh gufo \
 && mkdir -p /data/gufo /cache /mnt/models \
 && chown -R 1000:1000 /data/gufo /cache

COPY --from=build /export/nix/store /nix/store
COPY --from=build /export/gufo /opt/gufo
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/bench-compare.sh /usr/local/bin/bench-compare.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh /usr/local/bin/bench-compare.sh \
 && ln -sf /opt/gufo/bin/gufo /usr/local/bin/gufo

ENV PATH=/opt/gufo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV XDG_DATA_HOME=/data/gufo

USER 1000:1000

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["gufo", "--version"]
