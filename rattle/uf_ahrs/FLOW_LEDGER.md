# Rattle DSP Flow Ledger — `uf_ahrs`

- **Upstream:** `jettify/uf-ahrs` (v0.3.0, commit `f254a1393b7dec55935b2d857ef9a549b182caeb`), Apache-2.0
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f32` baselines across 6 filter modes: Mahony 6D/9D, Madgwick 6D/9D, VQF 6D/9D over 56,144 frames).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: uf\_ahrs](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A96963a72-91b6-4609-94bb-7a4d288bbe45))
- **Upstream tests:** `206 passed, 0 failed` (`cargo test --release`)
- **Fixtures:** 4 inputs + 24 goldens, 29/29 SHA-256 verified under `dsp_flow/uf_ahrs/oracle/` (`manifest.json`, `sha256sums.txt`), `0` NaN/Inf.
- **Note:** `Vqf::heading_orientation()` multiplies `UnitQuaternion` factors without renormalizing (`max ||q|| ≈ 1.0000102` on `motion_4096`).

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: uf\_ahrs](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A7f1e513f-3400-47bf-96e2-6a5ba79e5a19))
- **Parity:** `6/6` tests passed; **`0 ULP` (`0.000e0`)** across all 24/24 golden files (all 6 filter modes × 4 suites, `0` NaN/Inf, unit-quaternion norm invariants verified).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, `long_horizon_50k`, 51 rounds):** `mahony_6d = 50.73 ns`, `mahony_9d = 52.32 ns`, `madgwick_6d = 29.11 ns`, `madgwick_9d = 48.52 ns`, `vqf_6d = 146.34 ns`, `vqf_9d = 170.74 ns` (sum `24.89 ms`).

## Stage 3 — Proved Rattle Baseline
- **Status:** `done`
- **Crates (`prototypes/uf_ahrs/`):** `//uf_ahrs/base:uf_ahrs_base` (`#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**), `//uf_ahrs:libuf_ahrs_rattle.so` (`o3 = True`, `whole_program = True`, `-fuse-ld=bfd`).
- **Kernels & Theorems:** Batched `mahony_6d_batch_base`, `mahony_9d_batch_base`, `madgwick_6d_batch_base`, `madgwick_9d_batch_base`, `lpf_mat3_steady_base`; mechanized `ℚ` algebraic proofs in `AhrsTheorems.antt` (`ring (reify atom)`) for quaternion norm/Hamilton product/Mahony-Madgwick identities.
- **Planted-bug check:** 1/1 semantic planted bug in `uf_ahrs_base` rejected by `bazel test //uf_ahrs/base:uf_ahrs_base_test` and restored.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate (`prototypes/uf_ahrs/opt/`):** `//uf_ahrs/opt:uf_ahrs_opt` (`#![total]`, `proved = True`, **0 axioms**), lane-exact IEEE-754 `f32x4` SIMD specs/proofs (`specs/Lib.antt`, `proofs/Lib.antt`), batched `mahony_{6,9}d_batch_opt`, `madgwick_{6,9}d_batch_opt`, `lpf_mat3_steady_opt`, and 4-IMU `f32x4` SoA `mahony_6d_bank4_opt`.
- **Planted-bug check:** 1/1 semantic planted bug in `uf_ahrs_opt` rejected by `bazel test //uf_ahrs/opt:uf_ahrs_opt_test` and restored.
- **Disassembly audit (`objdump -d libuf_ahrs_rattle.so`):** `58` `ymm` + `4,703` `xmm` SIMD instructions, **`0` `ud2`**, `0` panic calls in hot kernels.

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Parity:** **`0 ULP` (`0.000e0`, `0` NaN/Inf)** across all 24/24 golden files for every `UF_AHRS_RATTLE` mode (`rust`, `base`, `opt`, `all`).
- **3-way pinned benchmark (`taskset -c 0`, 15 interleaved rounds, `dsp_flow/uf_ahrs/bench/{timings.csv,run.json}`):**
  - `mahony_6d` (50k frames): `orig = 2418.98 us` → `rattle_opt = 1533.43 us` (**`1.58×`**) → `backport = 1907.55 us` (**`1.27×`**, `57.8%` capture)
  - `mahony_9d` (50k frames): `orig = 2510.58 us` → `rattle_opt = 2262.32 us` (**`1.11×`**) → `backport = 2526.11 us` (`0.99×`)
  - `madgwick_6d`/`madgwick_9d` (serial 4-float recurrence): `1402.90 → 1688.35 → 1411.71 us` (`0.83×`/`0.99×`) and `2372.84 → 2502.37 → 2370.64 us` (`0.95×`/`1.00×`)
  - `vqf_6d`/`vqf_9d`: `7006.01 → 7012.65 → 6981.34 us` (`1.00×`/`1.00×`) and `8489.07 → 8495.83 → 8451.71 us` (`1.00×`/`1.00×`)

## Stage 6 — Final Check
- **Status:** `done`
- **Gate:** `./dsp_flow/uf_ahrs/check` exited `0` (zero-axiom check, `bazel test //uf_ahrs/... --nocache_test_results`, default zero-Rattle `--offline` tests, Rattle parity across all 4 modes, `orig_snapshot/dsp.rs` intact).
