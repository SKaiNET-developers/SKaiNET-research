#!/usr/bin/env bash
# Subcommand entrypoint for skainet/iree-compiler.
# Merges the whisper compile-vulkan/compile-cpu subcommands with whisper-KMP's
# battle-tested arm32/arm64 system-.so linking logic (see compile-cpu).
set -euo pipefail

VULKAN_TARGET="${VULKAN_TARGET:-valhall4}"

require_value() {
  if [ "$#" -lt 2 ] || [ -z "$2" ] || [[ "$2" == --* ]]; then
    echo "missing value for $1" >&2
    exit 2
  fi
}

# clang wrapper that bakes the Android target triple + lld. IREE invokes the system linker
# as a driver but does not pass --target, so we wrap it.
mk_linker() {  # $1 = android triple
  local w; w="$(mktemp)"
  printf '#!/bin/sh\nexec clang --target=%s -fuse-ld=lld "$@"\n' "$1" > "$w"
  chmod +x "$w"; echo "$w"
}

cmd="${1:-help}"
[ $# -gt 0 ] && shift

case "$cmd" in

  compile-vulkan)
    IN="${1:?Usage: compile-vulkan <input.mlir> [--out f.vmfb] [--f16] [--target generic|<vulkan-target>] [-- <compiler args>]}"
    shift
    OUT=""; F16=""; EXTRA_ARGS=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --out) require_value "$@"; OUT="$2"; shift 2 ;;
        --f16) F16="1"; shift ;;
        --target) require_value "$@"; VULKAN_TARGET="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
      esac
    done
    [ -z "$OUT" ] && OUT="${IN%.mlir}_vulkan.vmfb"
    echo "==> $IN → $OUT (vulkan-spirv $VULKAN_TARGET${F16:+, fp16 demoted})"
    FLAGS=(--iree-hal-target-backends=vulkan-spirv)
    # Generic means IREE's portable Vulkan defaults, not the Mali preset.
    [ "$VULKAN_TARGET" = generic ] || FLAGS+=("--iree-vulkan-target=$VULKAN_TARGET")
    [ -z "$F16" ] || FLAGS+=(--iree-input-demote-f32-to-f16)
    iree-compile "$IN" "${FLAGS[@]}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      -o "$OUT"
    echo "==> Done: $OUT ($(du -h "$OUT" | cut -f1))"
    ;;

  compile-cpu)
    # compile-cpu <input.mlir> [--out f.vmfb] [--target host|arm32|arm64|linux-arm64] [--f16] [--cpu <name>]
    #
    # host  : embedded ELF, host triple — host CPU runtime / CI verification.
    # arm32 : Android armeabi-v7a, cortex-a55 + NEON.
    # arm64 : Android arm64-v8a, v8.2a + dotprod.
    # linux-arm64: embedded ELF for Linux AArch64, generic CPU; no Android linker.
    #
    # Android targets are linked as SYSTEM .so (--iree-llvmcpu-link-embedded=false), NOT
    # embedded ELF: llvm-cpu codegen on 32-bit ARM leaks an `__aeabi_unwind_cpp_pr0` import
    # the platform-agnostic embedded loader rejects; a system .so leaves the symbol
    # undefined and bionic resolves it at dlopen. Run on-device with the cross-built
    # iree-run-module (skainet/iree-android) and TMPDIR set to a writable+exec dir.
    IN="${1:?Usage: compile-cpu <input.mlir> [--out f.vmfb] [--target host|arm32|arm64|linux-arm64] [--f16] [--cpu <name>] [-- <compiler args>]}"
    shift
    OUT=""; TARGET="host"; F16=""; CPU=""; EXTRA_ARGS=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --out) require_value "$@"; OUT="$2"; shift 2 ;;
        --target) require_value "$@"; TARGET="$2"; shift 2 ;;
        --f16) F16="1"; shift ;;
        --cpu) require_value "$@"; CPU="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
      esac
    done
    [ -z "$OUT" ] && OUT="${IN%.mlir}_cpu_${TARGET}.vmfb"
    case "$TARGET" in
      host)  FLAGS=(); [ -z "$CPU" ] || FLAGS+=("--iree-llvmcpu-target-cpu=$CPU") ;;
      arm32) FLAGS=(
               --iree-llvmcpu-link-embedded=false --iree-llvmcpu-link-static=false
               --iree-llvmcpu-system-linker-path="$(mk_linker armv7a-linux-androideabi29)"
               --iree-llvmcpu-target-triple=armv7a-linux-androideabi29
               --iree-llvmcpu-target-cpu="${CPU:-cortex-a55}"
               --iree-llvmcpu-target-cpu-features=+neon
               --iree-llvmcpu-stack-allocation-limit=1048576 ) ;;
      arm64) FLAGS=(
               --iree-llvmcpu-link-embedded=false --iree-llvmcpu-link-static=false
               --iree-llvmcpu-system-linker-path="$(mk_linker aarch64-linux-android29)"
               --iree-llvmcpu-target-triple=aarch64-linux-android29
               --iree-llvmcpu-target-cpu="${CPU:-cortex-a76}"
               --iree-llvmcpu-target-cpu-features=+v8.2a,+dotprod ) ;;
      linux-arm64) FLAGS=(
               --iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu
               --iree-llvmcpu-target-cpu="${CPU:-generic}" ) ;;
      *) echo "unknown --target '$TARGET' (host|arm32|arm64|linux-arm64)" >&2; exit 2 ;;
    esac
    echo "==> $IN → $OUT (llvm-cpu $TARGET${F16:+, fp16 demoted})"
    iree-compile "$IN" \
      --iree-hal-target-backends=llvm-cpu \
      ${FLAGS[@]+"${FLAGS[@]}"} \
      ${F16:+--iree-input-demote-f32-to-f16} \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
      -o "$OUT"
    echo "==> Done: $OUT ($(du -h "$OUT" | cut -f1))"
    ;;

  compile)             [ "${1:-}" = "--" ] && shift; exec iree-compile "$@" ;;
  convert-parameters)  exec iree-convert-parameters "$@" ;;
  run-module)          exec iree-run-module "$@" ;;
  import-onnx)         exec iree-import-onnx "$@" ;;
  shell)               exec /bin/bash "$@" ;;

  *)
    echo "skainet/iree-compiler ${IREE_VERSION:-} — pinned IREE host toolchain"
    echo ""
    echo "Commands:"
    echo "  compile-vulkan <in.mlir> [--out f.vmfb] [--f16] [--target generic|valhall4]"
    echo "  compile-cpu <in.mlir> [--out f.vmfb] [--target host|arm32|arm64|linux-arm64]"
    echo "  Both wrappers forward extra compiler arguments, optionally after --."
    echo "  compile -- <raw iree-compile args>                                    escape hatch"
    echo "  convert-parameters <args>                                             weights → .irpa"
    echo "  run-module <args>                                                     host execution"
    echo "  import-onnx <args>                                                    ONNX → MLIR"
    echo "  shell                                                                 interactive bash"
    echo ""
    echo "Env: VULKAN_TARGET (default valhall4)"
    echo "Mount your work dir at /work (bin/iree-run does this for you)."
    [ "$cmd" = "help" ] || exit 1
    ;;
esac
