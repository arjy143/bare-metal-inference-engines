# Builds `ik` as a static binary and ships it alone in an empty image:
# no shell, no libc, no package manager, nothing for a compromised process to use.
# Build context is the repository root (see compose.yaml and ../.dockerignore).

FROM debian:trixie-slim AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc make libc6-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY src ./src
COPY tools ./tools
# -march=native targets the CPU the image is built on (this laptop). Override with
# --build-arg ARCH="-march=x86-64-v3" to run the image on another AVX2 machine.
ARG ARCH="-march=native -mtune=native"
RUN rm -f src/*.o \
 && make -j"$(nproc)" ik ARCH="$ARCH" LDFLAGS="-static -lm -lpthread" \
 && strip ik

FROM scratch
COPY --from=build /src/ik /ik
USER 1000:1000
ENTRYPOINT ["/ik"]
CMD ["serve", "-m", "/models/model.ikm", "--host", "0.0.0.0", "--port", "8080"]
