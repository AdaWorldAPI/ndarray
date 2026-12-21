#!/usr/bin/env bash
# Build the existing facade-only masking witness. No new kernel or package.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:?hardware profile required}"
manifest=crates/simd-masking-parity/Cargo.toml
export CARGO_TARGET_DIR="$PWD/snapshot-target"
export CARGO_PROFILE_RELEASE_DEBUG=0
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
config=()
verify=compile-only
target=x86_64-unknown-linux-gnu
kind=bin
qemu_cpu=
case "$profile" in
  x86-64-v2) config=(--config .cargo/config-v2.toml); verify=qemu; qemu_cpu=Nehalem ;;
  x86-avx) config=(--config .cargo/config-avx.toml); verify=qemu; qemu_cpu=SandyBridge ;;
  x86-64-v3) config=(--config .cargo/config-v3.toml); verify=native ;;
  x86-64-v4) config=(--config .cargo/config-v4.toml) ;;
  sapphirerapids) config=(--config .cargo/config-avx512.toml) ;;
  aarch64|cortex-a53|cortex-a72|cortex-a76|neoverse-v2)
    target=aarch64-unknown-linux-gnu
    case "$profile" in
      aarch64) verify=qemu; qemu_cpu=max ;;
      cortex-a53|cortex-a72)
        config=(--config "target.aarch64-unknown-linux-gnu.rustflags=['-Ctarget-cpu=$profile']")
        verify=qemu; qemu_cpu="$profile" ;;
      cortex-a76) config=(--config .cargo/config-pi5.toml) ;;
      neoverse-v2) config=(--config .cargo/config-graviton.toml) ;;
    esac
    bash scripts/install-qemu-user.sh gcc-aarch64-linux-gnu
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
    ;;
  apple-m2) target=aarch64-apple-darwin; config=(--config .cargo/config-apple-m2.toml) ;;
  wasm-scalar|wasm-simd128|wasm-relaxed)
    target=wasm32-unknown-unknown; kind=lib; verify=node
    case "$profile" in
      wasm-scalar) export RUSTFLAGS='-Ctarget-feature=-simd128,-relaxed-simd' ;;
      wasm-simd128) export RUSTFLAGS='-Ctarget-feature=+simd128' ;;
      wasm-relaxed) export RUSTFLAGS='-Ctarget-feature=+simd128,+relaxed-simd' ;;
    esac
    ;;
  *) echo "unknown profile: $profile" >&2; exit 2 ;;
esac
if [[ "$verify" == qemu && "$target" == x86_64-* ]]; then
  bash scripts/install-qemu-user.sh
fi

# rustup reads the repository's pinned rust-toolchain.toml.
rustup target add "$target"
stage="$PWD/snapshot-stage/$profile"
dist="$PWD/snapshot-dist"
mkdir -p "$stage" "$dist"
build=(cargo "${config[@]}" build --release --manifest-path "$manifest" --target "$target")
if [[ "$kind" == lib ]]; then
  build+=(--lib)
  filename=simd_masking_parity.wasm
else
  build+=(--bin simd-masking-parity)
  filename=simd-masking-parity
fi
printf '%q ' "${build[@]}" > "$stage/build-command.txt"
printf '\nRUSTFLAGS=%q\n' "${RUSTFLAGS-}" >> "$stage/build-command.txt"
"${build[@]}"
artifact="$CARGO_TARGET_DIR/$target/release/$filename"
cp "$artifact" "$stage/$filename"
cp crates/simd-masking-parity/Cargo.lock "$stage/Cargo.lock"
cp LICENSE-APACHE LICENSE-MIT "$stage/"
rustc -vV > "$stage/rustc.txt"
cargo -V > "$stage/cargo.txt"
if [[ "$kind" == lib ]]; then
  cp crates/simd-masking-parity/run.mjs "$stage/run.mjs"
fi
case "$verify" in
  native) "$artifact" | tee "$stage/verification.log" ;;
  qemu)
    if [[ "$target" == aarch64-* ]]; then
      qemu-aarch64-static -cpu "$qemu_cpu" -L /usr/aarch64-linux-gnu "$artifact" | tee "$stage/verification.log"
    else
      qemu-x86_64-static -cpu "$qemu_cpu" "$artifact" | tee "$stage/verification.log"
    fi ;;
  node) node "$stage/run.mjs" "$artifact" | tee "$stage/verification.log" ;;
  compile-only) echo 'Compiled and linked; not executed on this runner.' > "$stage/verification.log" ;;
esac

export profile target verify qemu_cpu stage filename
python3 - <<'PY'
import hashlib, json, os, pathlib, subprocess
p = pathlib.Path(os.environ["stage"])
artifact = p / os.environ["filename"]
data = {
    "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "profile": os.environ["profile"],
    "target": os.environ["target"],
    "ndarray_features": ["std"],
    "ndarray_default_features": False,
    "verification": os.environ["verify"],
    "qemu_cpu": os.environ["qemu_cpu"] or None,
    "verification_result": "not-executed" if os.environ["verify"] == "compile-only" else "passed",
    "artifact": artifact.name,
    "bytes": artifact.stat().st_size,
    "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    "runner_os": os.environ.get("RUNNER_OS"),
    "run_id": os.environ.get("GITHUB_RUN_ID"),
    "rustc": (p / "rustc.txt").read_text(),
    "build_command": (p / "build-command.txt").read_text(),
}
(p / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
PY
tar -czf "$dist/ndarray-$profile.tar.gz" -C "$stage" .
