# Hardware snapshots

Weekly prereleases publish the existing `simd-masking-parity` witness, not a
new ndarray API release. Each archive identifies the exact source SHA, target,
build flags, Rust version, resolved witness lockfile, licenses, checksum and
verification mode. No lockfile is committed. The source remains available
through GitHub's generated tag archive.

- Schedule: Friday 17:00 Europe/Berlin, default branch only; manual dispatch
  is also supported. The first merge of the workflow attempts a bootstrap
  release. No new snapshot when that commit already has a snapshot tag.
- The PR path builds and verifies but never publishes. All matrix rows must
  complete successfully before the release job receives write permission.
- QEMU: x86-64-v2, Sandy Bridge AVX, generic AArch64, Cortex-A53, Cortex-A72.
- Native: x86-64-v3 CI runner. Node: WASM scalar, SIMD128 and relaxed SIMD.
- Compile-only: x86-64-v4, Sapphire Rapids, Cortex-A76, Neoverse V2, Apple M2.
  These artifacts have **not** been executed on the named hardware by this
  workflow; do not treat them as physical performance or parity witnesses.
- Linux GNU artifacts inherit the Ubuntu 24.04 runner's libc/sysroot; CPU
  compatibility alone is not OS compatibility. Cortex-A53 is a 64-bit build,
  not a 32-bit Raspberry Pi OS build. WASM archives include the Node harness.
- Releases are prereleases, not crates.io publications or assertions of
  production stability. SHA-256 manifests and Actions run links are evidence,
  not signed tags or cryptographic build attestations.
- If a partial draft/upload fails, a maintainer must review and remove or
  complete that draft before retrying. Do not silently overwrite artifacts.
