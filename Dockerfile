# syntax=docker/dockerfile:1

FROM rust:1.85-bookworm AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        cmake \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

ARG CARGO_BUILD_JOBS=default
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}

# Pre-build dependencies in a cacheable layer.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
    && printf 'pub fn _dummy() {}\n' > src/lib.rs \
    && printf 'fn main() {}\n' > src/main.rs \
    && cargo build --release --locked \
    && rm -rf src target/release/zimtonite* target/release/deps/zimtonite* target/release/deps/libzimtonite*

# Build the zimtonite binary with embedded UI assets.
COPY assets ./assets
COPY src ./src
RUN cargo build --release --locked \
    && strip /build/target/release/zimtonite

FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="zimtonite" \
      org.opencontainers.image.description="Offline knowledge server for ZIM archives with section-level hybrid search, Web UI, JSON API, and MCP server" \
      org.opencontainers.image.source="https://github.com/engineeringthefutureai/zimtonite" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 zimtonite \
    && useradd --system --uid 10001 --gid 10001 --home-dir /data --shell /usr/sbin/nologin zimtonite \
    && mkdir -p /data/zims /data/indexes /data/spool /usr/local/share/zimtonite \
    && chown -R 10001:10001 /data

COPY --from=builder /build/target/release/zimtonite /usr/local/bin/zimtonite
COPY eval /usr/local/share/zimtonite/eval

ENV ZIMTONITE_DATA_DIR=/data \
    ZIMTONITE_BIND_ADDR=0.0.0.0:8080 \
    RUST_LOG=info,zimtonite=info

EXPOSE 8080
VOLUME ["/data"]

USER zimtonite
WORKDIR /data

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/api/health || exit 1

ENTRYPOINT ["/usr/local/bin/zimtonite"]
CMD ["serve"]
