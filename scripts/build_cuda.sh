#!/usr/bin/env bash
set -euo pipefail

if ! command -v cargo >/dev/null 2>&1; then
  if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "[build_cuda] Installing minimal Rust toolchain via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

FEATURES="cuda"
if [ "${JEPA_WEAVE_PROFILE:-0}" = "1" ]; then
  FEATURES="cuda,weave-profile"
fi

if [ -n "${JEPA_CUDA_ARCHS:-}" ]; then
  echo "[build_cuda] Building jepa-rs (--features ${FEATURES}) with JEPA_CUDA_ARCHS=${JEPA_CUDA_ARCHS}..."
else
  echo "[build_cuda] Building jepa-rs (--features ${FEATURES}) with auto-detected sm_75+ (Turing FP16 / Ampere+ BF16) targets..."
fi

cargo build --release --features "${FEATURES}"

SELF_TEST_DEV="${SELF_TEST_DEVICE:-cuda}"
echo "[build_cuda] Running parity & stress self-test (--device ${SELF_TEST_DEV})..."
./target/release/jepa-rs self-test --device "${SELF_TEST_DEV}"

if [ -n "${OUT_BIN:-}" ]; then
  mkdir -p "$(dirname "${OUT_BIN}")"
  cp target/release/jepa-rs "${OUT_BIN}"
  echo "[build_cuda] Installed binary to ${OUT_BIN}"
fi
