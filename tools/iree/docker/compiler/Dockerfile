# skainet/iree-compiler — pinned host IREE toolchain (compiler + CPU runtime tools).
# Replaces: iree-cpu-toolchain (whisper-KMP), skainet-iree:local (conformance),
# the compile-* half of iree-android-arm64/iree-gpu (skainet-whisper), and is the
# base for the coral/gemma toolchain layers.
#
# Build via `make compiler` in the repo root (versions.env is authoritative).
FROM python:3.11-slim

ARG IREE_VERSION
# Empty for stable releases; a pip --find-links page for nightly candidates (see versions.env).
ARG IREE_PIP_FIND_LINKS=
RUN test -n "${IREE_VERSION}" || { echo "IREE_VERSION build-arg required (use make)"; exit 1; }

LABEL org.opencontainers.image.title="skainet/iree-compiler" \
      org.opencontainers.image.description="Pinned iree-compile + host iree-run-module (SKaiNET-iree-toolchain)" \
      org.opencontainers.image.source="https://github.com/SKaiNET-developers/SKaiNET-iree-toolchain" \
      iree.version="${IREE_VERSION}"
# Consumers read the pin from the image, never from a Dockerfile:
#   docker run --rm skainet/iree-compiler:<ver> sh -c 'echo $IREE_VERSION'
ENV IREE_VERSION=${IREE_VERSION}

RUN pip install --no-cache-dir --pre ${IREE_PIP_FIND_LINKS:+--find-links "$IREE_PIP_FIND_LINKS"} \
        "iree-base-compiler==${IREE_VERSION}" \
        "iree-base-runtime==${IREE_VERSION}" \
 && iree-compile --version && iree-run-module --help >/dev/null

# clang + lld: system linker for Android arm targets. llvm-cpu codegen on 32-bit ARM leaks an
# `__aeabi_unwind_cpp_pr0` import that IREE's embedded ELF loader rejects, so arm32/arm64 vmfbs
# are linked as system .so (link-embedded=false) and bionic resolves the symbol at dlopen.
# A code-only .so needs no NDK sysroot.
RUN apt-get update && apt-get install -y --no-install-recommends clang lld \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh
ENTRYPOINT ["entrypoint.sh"]
CMD ["help"]
