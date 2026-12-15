# NGSPICE `opt/*` Branch Unification & Orthogonal Feature Survey

> **Scope**: Read-only architectural survey across all **9 custom branches** (`feat/spectre-compat` + 8 `opt/*` branches) in `ngspice-sf-mirror` relative to upstream `origin/master` (`a80f6e3e9`, tag `ngspice-47`).  
> **Goal**: Catalog every optimization feature, its variants, its build/runtime guards, its build-orthogonality gaps, cross-branch merge collisions, unified user-facing flag groups (task profiles), and a phased branch-collapse roadmap so all `opt/*` branches can be consolidated into one unified, cleanly modularized branch where every orthogonal feature compiles independently ON or OFF without breaking builds.

---

## Executive Summary

- **Only 4 Leaf Tips Need Unification**: Although 9 custom branches exist on `origin` (out of 183 total refs), exact commit-ancestry analysis proves that 5 of them form a strict linear chain (`feat/spectre-compat` → `opt/zen4-transient` → `opt/experiment-1T` → `opt/experiment-MT` → `opt/domain-decomposite` → `opt/AHJ11488B`). Collapsing **all 9 branches** reduces to merging only **3 sibling leaves** (`opt/cuda`, `opt/apple-silicon-transient`, `opt/apple-silicon-gpu`) onto `opt/AHJ11488B` (232 unique modified files total; only 26 true 3-way conflict files).
- **28 Orthogonal Features & 60+ Concrete Variants Cataloged**: Spanning Frontend/Parser/Netlist Compiler (`F01`–`F06`), Device Evaluation & `CKTload` (`F07`–`F11`), Analysis Engines (`F12`–`F16`), Linear Solvers/JIT/DD (`F17`–`F22`), and Hardware Accelerators & Platform/Topology Runtime (`F23`–`F28`).
- **18 Critical Build-Orthogonality & Portability Hazards Identified**: Today, `NGSPICE_OPT_GENERAL=0` breaks compilation/behavior in at least 10 places (`bsim4_*_glue.h`, `klu_analyze.c`, `klu_factor.c`, `klu_solve.c`, `klusmp.c`, `niiter.c`, `cktsopt.c`, `inp.c`); `ms_dig_part.c` breaks `--disable-xspice` at runtime; `opt/cuda` breaks `--with-ngshared`/`ngmultidec` linking and leaks `CUDA_LIBS` into global `LIBS`; `klu_apple_metal.h` is hard-coupled to SME2 with no compile flag; hardcoded N1X `5t`/`10t` clamps under `#if __aarch64__ && __linux__` will throttle 64–128c ARM64 servers; 5 headers are missing from `Makefile.am` `noinst_HEADERS`; and 149 scattered `getenv()` calls contain 7 naming/polarity conflicts.
- **Proposed Target Architecture — 3-Layer Orthogonal Design (`ARCH_*`/`ACCEL_*` × `PLAT_*`/`OptPlatformTopology` × `NGSPICE_OPT_*`) + Runtime Profiles**:
  1. **Layer 1 — Core Microarchitecture & Accelerator ISA (`ARCH_<CORE_CODENAME>` & `ACCEL_*`)**: Strictly core-level codenames (zero SoC marketing names like `M1`/`M5`) separated **only** by ISA differences or major SIMD/pipeline performance differences (`ARCH_ZEN4` *Persephone*, `ARCH_ZEN5` *Nirvana*, `ARCH_X86_AVX512`, `ARCH_X86_AVX2`, `ARCH_CORTEX_X925` *Blackhawk*, `ARCH_CORTEX_A725` *Chaberton*, `ARCH_ARM64_SVE2`, `ARCH_ARM64_NEON`, `ARCH_APPLE_FIRESTORM`/`ICESTORM`, `ARCH_APPLE_SUPER`/`PERFORMANCE`/`EFFICIENCY`, `ARCH_PORTABLE`), plus orthogonal accelerator ISAs (`ACCEL_APPLE_SME2`, `ACCEL_APPLE_METAL4`, `ACCEL_CUDA_SM`) and derived capability macros (`ARCH_HAS_*`, `ACCEL_HAS_*`).
  2. **Layer 2 — Hierarchical Platform, Cluster & NUMA Topology (`PLAT_*` + `OptPlatformTopology`)**: Compositional core-count & cache/NUMA topology descriptors grounded in **`hwloc` (`Package → NUMANode → Group/CCD/DSU → L3Cache → L2Cache → Core(ARCH_*)` + `cpukinds`) + ACPI (`PPTT`/`SRAT`/`SLIT`/`HMAT`) + AMD `NPSx(nodes, cores_per_node, mem_channels_per_node)`** notation (e.g., `EPYC_9B45 = 16 × ELDORA` where `ELDORA = 8 × ZEN5`, `NPS1(1,128,12)` / `NPS2(2,64,6)` / `NPS4(4,32,3)`; `N1X = 2 × HALF_N1X` where `HALF_N1X = 5 × CORTEX_X925 + 5 × CORTEX_A725`; `APPLE_M6 = 2 × SUPER + 4 × PERFORMANCE + 6 × EFFICIENCY`). Compile-time `--with-platform=<plat>` derives the required Layer 1 `ARCH_*`/`ACCEL_*` set and embeds default topology, while runtime discovery (`libhwloc` / ACPI+sysfs / macOS `sysctl`) detects live BIOS NPS mode, cgroup masks, and per-CPU core types — eliminating all hardcoded `5t`/`8t`/`10t` magic numbers.
  3. **Layer 3 — Pure Feature Flags (`NGSPICE_OPT_*`) + Boolean Dispatch (`NGSPICE_OPT_<FEATURE> && ARCH_<CAP>`) + 8 User-Facing Profiles**: Completely platform-agnostic feature switches (`NGSPICE_OPT_SIMD`, `NGSPICE_OPT_KLU_JIT`, `NGSPICE_OPT_KLU_GPU_OFFLOAD`, `NGSPICE_OPT_KLU_DENSE_TAIL`, `NGSPICE_OPT_KLU_DD`, etc.) guaranteeing `NGSPICE_OPT_SIMD=0` compiles 100% scalar on **every** core/platform, topped by centralized `opt_runtime.{c,h}` and 8 profiles (`strict`, `std-1t`, `fast-1t`, `pvt-batch`, `mt-hybrid`, `sls-mc`, `sls-manycore`, `sls-gpu`).
  4. **7-PR Phased Collapse Roadmap** backed by an automated `ARCH_* × PLAT_* × NGSPICE_OPT_*` CI build matrix.

---

## 1. Complete `opt/*` Branch Map & Unification Inventory

### 1.1 Exact Commit Ancestry Tree

All 9 custom branches descend from `origin/master` (`a80f6e3e9`, `ngspice-47`, 2026-08-11) through `feat/spectre-compat` (`ccba00fbf`) and the Wave 3B merge commit `d2d76d1cc`:

```text
origin/master (a80f6e3e9, ngspice-47)
 └─ feat/spectre-compat (ccba00fbf, +3c)                      [Common ancestor of ALL opt/*]
     └─ [d2d76d1cc, +60c: Wave 3 + Wave 3B incremental KLU + transient checkpointing]
         ├── opt/cuda (83bfba2d8, +2c)                        [LEAF 1: NVIDIA CUDA dense-tail]
         ├── [63150c5a4, +28c: Apple NEON + QoS + SME2 v2]
         │    ├── opt/apple-silicon-transient (798c6cc7b, +1c)[LEAF 2: Apple SME2/M5/M6 build flags]
         │    └── opt/apple-silicon-gpu (82e4c7779, +3c)      [LEAF 3: Metal 4 Ozaki-II FP64 GPU]
         └── opt/zen4-transient (7a6b463b1, +1c: >64c cap lift)
              └─ opt/experiment-1T (3166b7ab6, +56c: KLU JIT, MNA/MSD, PVT-VM, exp_fast, AC SIMD)
                  └─ opt/experiment-MT (a218e0a26, +2c: Fork-PVT, Fork-Parareal, quasi-Newton inc)
                      └─ opt/domain-decomposite (a5b3245c1, +4c: N-Way Schur DD & Hub-CCC V8/V9)
                          └─ opt/AHJ11488B (35ce4b14f, +5c)   [LEAF 4: ARM64/N1X 6x128b + JIT ARM64]
```

> **Key Unification Insight**: `opt/AHJ11488B` (`n1x`) is already a **strict linear superset** of `feat/spectre-compat`, `opt/zen4-transient`, `opt/experiment-1T`, `opt/experiment-MT`, and `opt/domain-decomposite`. It is therefore the natural base spine onto which the 3 remaining sibling leaves (`opt/apple-silicon-transient`, `opt/apple-silicon-gpu`, `opt/cuda`) should be unified.

### 1.2 Complete Branch Inventory Table

| # | Branch | HEAD SHA | Commits vs `master` | Files Changed | Diff vs `master` | Leaf? | Unique / Defining Contributions |
|---|---|---|---:|---:|---|---|---|
| 1 | `feat/spectre-compat` | `ccba00fbf` | +3 | 14 | +3,530 / -76 | Ancestor | Native Spectre `.scs` parser (`inp_spectre.{c,h}`), OSDI compat, diode zero-area breakdown NaN fix |
| 2 | `opt/zen4-transient` | `7a6b463b1` | +61 | 137 | +35,895 / -2,369 | Ancestor | Wave 1–3B KLU parallel/inc/sep-Schur + 64-band IR/Chord, AVX-512 BSIM4v5/v6, pre-baked RES/CAP, flat Sparse, `.uselib` cache, parallel `subckt`, `>64c` KLU cap lift (`7a6b463b1`) |
| 3 | `opt/cuda` | `83bfba2d8` | +62 | 140 | +37,856 / -2,369 | **LEAF 1** | `--enable-opt-cuda`, `nvcc` build rules, `klu_cuda_dense_tail.{cu,h}` (FP32+IR / Ozaki FP64 / Native FP64 dense-tail Schur refactor + `cublasSetSmCountTarget`), separator `sep_A_prev` delta-A |
| 4 | `opt/apple-silicon-transient` | `798c6cc7b` | +89 | 140 | +44,059 / -2,366 | **LEAF 2** | Apple NEON BSIM4v5/v6 + `omp_gather`, `cntvct_el0` timer, macOS `st_mtimespec`, tiered `pthread_qos` + 1ms `libomp` blocktime + large-core clamping, adaptive `isb` spin-wait, Apple SME2 FMOPA dense-tail KLU (`klu_apple_sme2.h`), `--enable-opt-apple-{sme2,m5,m6}` |
| 5 | `opt/apple-silicon-gpu` | `82e4c7779` | +91 | 141 | +46,316 / -2,366 | **LEAF 3** | Pure-C11 `dlopen` Metal 4 Neural-Accelerator Ozaki-II exact FP64 GPU offload (`klu_apple_metal.h`), heterogeneous CPU-SME2 + GPU-Metal blocked LU, persistent-TG GPU core cap (`NGSPICE_METAL_MAX_GPU_CORES`) |
| 6 | `opt/experiment-1T` | `3166b7ab6` | +117 | 215 | +78,823 / -2,874 | Ancestor | Two-tier KLU JIT/Flat-LU (`klu_jit_x64.{c,h}` + Linear-First AMD + FP32+FP64-IR), `mna_compiler`, `ms_dig_part` (GF180 Liberty), PVT-VM stash/probe-fast/warm-DCOP, LTI-BDF2, batched SIMD AC, `.option exp_fast`, BSIM4 AVX-512 FP32/LUT, Step0 delta-stamp, `COMPFAST` multirate |
| 7 | `opt/experiment-MT` | `a218e0a26` | +119 | 217 | +80,752 / -2,868 | Ancestor | Fork-Parallel PVT `foreach` (`control_par_foreach.h`), Fork-Parareal time-parallel transient (`dctran_parareal.h`), 1-CCD SpTRSV zero-RHS skip, quasi-Newton `NGSPICE_KLU_INC_REL=1.5e-3` |
| 8 | `opt/domain-decomposite` | `a5b3245c1` | +123 | 219 | +84,969 / -2,868 | Ancestor | N-Way Schur-Complement DD & Hub-CCC V8/V9 Fused Persistent-Team GMRES (`klu_dd.h`, `klu_dd_methods.h`, AVX-512 dense kernels) |
| 9 | `opt/AHJ11488B` | `35ce4b14f` | +128 | 227 | +109,182 / -2,874 | **LEAF 4** | ARM64/N1X full port: 9-stage fissioned `B<=24` SoA-12 BSIM4 (`bsim4_soa12_*.h`) + SVE `FEXPA` + `_sg` pooling, ARM64 FP32 & LUT (`bsim4_{arm64_fp32,lut_arm64}.h`), native AArch64 Tier-A JIT (`klu_jit_arm64_emit.h`), 6×128b NEON KLU/SpTRSV/DD/NI, big.LITTLE `schedule(guided)` + affinity healing |

**10 Single-Branch Unique Files**:
- `opt/AHJ11488B` (6): `SIMD_6x128_N1X_FINDINGS.md`, `src/include/ngspice/bsim4_arm64_fp32.h`, `src/include/ngspice/bsim4_lut_arm64.h`, `src/include/ngspice/bsim4_soa12_arm64.h`, `src/include/ngspice/bsim4_soa12_stages.h`, `src/maths/KLU/klu_jit_arm64_emit.h`.
- `opt/cuda` (3): `src/Makefile.am` (unique mod), `src/maths/KLU/klu_cuda_dense_tail.cu`, `src/maths/KLU/klu_cuda_dense_tail.h`.
- `opt/apple-silicon-gpu` (1): `src/maths/KLU/klu_apple_metal.h`.

### 1.3 Cross-Branch File Collision Matrix (Hot Zones)

Out of **232 unique modified files** across all 9 branches:
- Merging `opt/cuda` → `opt/AHJ11488B` touches **7 files** (3 clean adds + **4 conflict files**).
- Merging `opt/apple-silicon-transient` + `opt/apple-silicon-gpu` → `opt/AHJ11488B` touches **34 files** (5 already byte-identical, 3 clean adds, **26 true 3-way conflict files**).

| Hot-Zone File(s) | Distinct Versions | Sibling Divergence & Verified Merge Resolution Notes |
|---|---:|---|
| `src/maths/KLU/klu_refactor.c` | **7** | **Highest conflict zone.** `n1x`: DD sub-teams + 6×128b NEON + `>64c` cap lift + `5t`/`10t` N1X clamp; `as-tr/gpu`: SME2/Metal dense-tail hook + `sep_A_prev` + adaptive `isb` spin-wait + 1T SME2 gate; `cuda`: CUDA dense-tail hook + `sep_A_prev` + `shared_used_ozaki` -> `approx_dirty=1` + `NGSPICE_NO_CUDA_TRSV`. **Must unify via `KLUDenseTailOps` vtable.** |
| `src/maths/KLU/klusmp.c` | **6** | `n1x`: KLU JIT + DD V8/V9 + `COMPFAST` sub-solve + `schedule(guided)` + `5t`/`10t` clamp; `as-tr/gpu`: `__APPLE__` `ngspice_apple_large_cores()` clamps in `SMPsolve`/IR/ChordSolve/ChordCommit (**note**: `as-tr` regressed 64-band `ir_cap`/`chord_cap` back to `32` — preserve `n1x`'s 64-band logic!). |
| `src/maths/KLU/Makefile.am` | **6** | `n1x`: `klu_jit_x64.{c,h}`, `klu_jit_arm64_emit.h`; `as-gpu`: `klu_apple_{sme2,metal}.h`; `cuda`: `OPT_CUDA` `libklucuda.a` `nvcc` rules; **all branches omit** `klu_dd.h` & `klu_dd_methods.h` from `noinst_HEADERS`. |
| `configure.ac` & `src/include/ngspice/opt_config.h` | **5** | `n1x`: `OPT_APPLE`↔`OPT_ARM64` alias; `as-tr`: `OPT_APPLE_{SME2,M5,M6}`; `as-gpu`: missing `SME2/M5/M6` & lacks `OPT_APPLE_METAL`; `cuda`: `OPT_CUDA`/`--with-cuda*`. |
| `src/maths/KLU/klu_sptrsv.c` | **5** | `n1x`: 0-`ins` 12-acc + 6×128b NEON + `deg<12` fast-path + zero-RHS skip + DD sub-team + `5t` N1X clamp; `as-tr/gpu`: NEON `klu_csr_dot8` + `NGSPICE_NO_APPLE_SPTRSV_CLAMP` + `isb` (`65535u`) spin-wait. |
| `src/misc/misc_time.c` | **5** | `n1x`: Linux `CLOCK_MONOTONIC` + CCD rebind + `cntvct_el0`; `as-tr/gpu`: `cntvct_el0` + macOS `sysctl` perflevels + tiered `pthread_qos` + weak `kmp_set_blocktime(1)`. |
| `src/maths/KLU/klu_apple_sme2.h` | **3** | `as-gpu` has Metal 4 hooks + `NGSPICE_SME2_{MAX_TAIL,MIN_COL_PCT,MIN_CUM_PCT}` + `NGSPICE_METAL_*` but **lacks** `as-tr`'s commit `798c6cc7b` (`NGSPICE_OPT_APPLE_SME2` guard at L21). Take `as-gpu` body + `as-tr` guard + new `NGSPICE_OPT_APPLE_METAL` guard. |
| `src/maths/KLU/klu_solve.c` | **4** | `n1x`: JIT/Flat-CSC + reciprocal `usolve_inv`; `as-tr/gpu`: strict IEEE-754 division under `&& !NGSPICE_OPT_APPLE`. **Verified divergence**: `n1x` preserved `!NGSPICE_OPT_APPLE` at L237/L319, but **omitted** it at L415 (`usolve_inv` block solve) — must guard behind runtime strict-div option or `!NGSPICE_OPT_APPLE`. |
| `src/frontend/nglib_cache.h` | **3** | **Verified macOS build break in `n1x`**: `as-tr/gpu` added `#elif defined(__APPLE__)` (`st->st_mtimespec.tv_sec/tv_nsec`, 3 lines); `n1x` updated cache for `exp1T` **without** the `__APPLE__` `mtimespec` branch! |
| `src/maths/ni/niconv.c` | **4** | `n1x`: 6×128b NEON + `rflags_dig` `exp_fast` + `schedule(guided)`; `as-tr/gpu`: 2×128b NEON `NIconvTest`. Keep `n1x` superset. |
| `src/spicelib/devices/bsim4v{5,6}/b4v{5,6}ld.c` & `bsim4_apple_{core,glue}.h` | **5** | `n1x` superseded `as-tr/gpu` with SoA-12, SVE `FEXPA`, FP32, LUT, `exp_fast`, Step0, zero-TLS. **Verified**: `n1x` already preserved `as-tr`'s `CKTdiagGmin != 0.0` `MODETRANOP` guard (`L133`) and `CKTbypass` 10× tolerance fix (`L3498`/`L3567`). |
| `src/spicelib/devices/bsim4v{5,6}/b4v{5,6}_omp_gather.h` | **3** | `as-tr/gpu`: `schedule(dynamic, 4)`; `n1x`: `schedule(guided)` for big.LITTLE. |
| `src/spicelib/analysis/cktload.c` & `src/frontend/subckt.c` | **4** | `n1x`: Step0 + `exp_fast` + `ngspice_arm64_heal_thread_affinity` + `LOAD_MAX_THREADS` + `schedule(guided)`; `as-tr/gpu`: `d2d76d1cc` base. Keep `n1x` + move affinity helper out of `cktload.c`. |

---

## 2. Exhaustive Orthogonal Feature Catalog

**Accuracy Classes**:
- **Strict-Exact (`std-ref`)**: Bit-exact or IEEE-754-equivalent (`<= 1e-14` device/solver parity) to upstream ngspice.
- **Exact-After-IR (`std`)**: Uses lower-precision or incremental factorization paired with FP64 KCL iterative refinement / strict Newton convergence to reach full FP64 SPICE fixed point.
- **Approximate Fast (`exp_fast`)**: Explicitly enabled relaxed tolerances, surrogates (LUT/FP32 RHS), or netlist rewriting (`<= 1e-3` to `2%` accuracy targets for mixed-signal exploration).

### Group A — Frontend, Parser, Precompiler & Netlist Compiler

| ID | Feature Name | Source Branches | Exact Files | Current Compile / Runtime Guards | Build-Orthogonality Status & Required Fixes | Variants | Accuracy & Workload Fit |
|---|---|---|---|---|---|---|---|
| **F01** | **Native Spectre (`.scs`) Translator & OSDI Compat** | All 9 (`feat/spectre-compat`+) | `src/frontend/inp_spectre.{c,h}`, `inpcom.c`, `dio/diotemp.c` | **None** (always compiled; `#ifdef OSDI`, `!_WIN32`); env `NGSPICE_OSDI_DIR`, `OPENVAF` | **PARTIAL**: Independent of `NGSPICE_OPT_*`, cannot be compiled out today. Wrap 3 hooks in `inpcom.c` + `Makefile.am` behind `NGSPICE_OPT_SPECTRE` (default `1`). | `.scs` syntax/model translation vs native SPICE; optional OSDI Verilog-A load | **Strict-Exact**; commercial `.scs` PDKs & Verilog-A OSDI flows |
| **F02** | **Fast Parser, Zero-Malloc Tokenizer, Hash Model Lookup, Parallel Subckt Expansion & CSE IFeval Bytecode VM** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `inpgmod.c`, `inp2{c,m,r}.c`, `inpgtok.c`, `inpgval.c`, `inpkmods.c`, `inpmkmod.c`, `inpsymt.c`, `numparse.c`, `spicenum.c`, `xpressn.c`, `subckt.c`, `ifeval.c`, `inpptree.c` | Mixed: `inpgmod/ifeval/inpptree/spicenum/xpressn` use `NGSPICE_OPT_GENERAL`; `subckt/numparse/inp2*/inpgtok/inpgval/inpmkmod/inpsymt` have **no guard**; `subckt.c` calls weak `ngspice_arm64_heal_thread_affinity` | **PARTIAL**: Cannot cleanly revert parser fast-paths with `NGSPICE_OPT_GENERAL=0`. Either promote safe core parser fixes to base or guard all under `NGSPICE_OPT_FAST_PARSER`; replace weak affinity symbol with `opt_omp.h`. | 1T vs MT parallel leaf `subckt` expansion (`schedule(static)` vs big.LITTLE `schedule(guided)`); AST eval vs CSE bytecode VM | **Strict-Exact**; 3–10× faster parse/setup on 1M+ VLSI netlists & PVT decks |
| **F03** | **Explicit PDK Precompiler (`--precompile` / `.uselib` Binary Cache)** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `src/frontend/nglib_cache.h`, `inpcom.c`, `inp.c`, `main.c`, `commands.c` | `#if NGSPICE_OPT_GENERAL` + `#ifndef _WIN32`; CLI `--precompile`, interactive `precompile`, netlist `.uselib` | **BROKEN on macOS in `n1x` & packaging**: (1) `nglib_cache.h` missing from `Makefile.am` `noinst_HEADERS`; (2) `n1x` lost `#elif defined(__APPLE__) st->st_mtimespec` fix from `as-tr`. Fix both + add `NGSPICE_OPT_NGLIB_CACHE`. | Offline `.uselib` binary PDK cache vs normal `.lib`/`.include` parse | **Strict-Exact**; repeated short/medium runs sharing large PDKs (GF180/Sky130/FinFET) |
| **F04** | **PVT-VM: Compiled-Circuit Stash (2048-LRU), Probe-Only Output & Warm DCOP** | `exp1T`..`n1x` | `inp.c`, `control.c`, `dcop.c`, `cktop.c`, `cktdojob.c`, `outitf.{c,h}`, `com_let.c`, `dvec.c`, `variable.c`, `vectors.c`, `plotit.c`, `postcoms.c`, `spiceif.c`, `ftedefs.h`, `cktdefs.h` | `#if NGSPICE_OPT_GENERAL`; env `NGSPICE_NO_CIRC_STASH`, `NGSPICE_NO_PROBE_FAST`, `NGSPICE_PVT_PROF` | **PARTIAL**: Monolithically bundled into `NGSPICE_OPT_GENERAL`. Decouple under `NGSPICE_OPT_PVT_VM` (guard `ci_stash_*` in `ftedefs.h` & `CKTfromStash`/`CKTprobeOnlyMode`/`CKThasWarmDcOp` in `cktdefs.h` with inline stubs). | Many-short-runs (`.control` `foreach` corners/MC) vs single-run (zero overhead bypass) | **Strict-Exact**; massive speedup on multi-corner suites (`opa1k_pvt16`) |
| **F05** | **MNA Netlist Compiler (RC/SPEF Contraction) & Liberty Mixed-Signal Digital Partitioner (`ms_dig_part`)** | `exp1T`..`n1x` | `src/frontend/mna_compiler.{c,h}` (2,996 LOC), `src/frontend/ms_dig_part.{c,h}` + `ms_dig_gf180_lib.h` (3,188 LOC), `inp.c` (L1910/1937/2056), `src/frontend/Makefile.am` | **ZERO compile-time guards** (neither `NGSPICE_OPT_*` nor `#ifdef XSPICE`!); runtime gated on `exp_fast`, `NGSPICE_NO_MSD`, `NGSPICE_MNA_STATS`, `NGSPICE_MS_LEAF_GATE`, `NGSPICE_SDM_*` | **BROKEN (`--disable-xspice` & `--disable-opt-general`)**: Unconditionally built & called from `inp.c`; emits XSPICE `d_lut`/`d_dff`/`adc_bridge` cards even if `--disable-xspice`! Fix: gate `mna_compiler` under `NGSPICE_OPT_MNA_COMPILER`, gate `ms_dig_part` under `NGSPICE_OPT_MSD_LIBERTY && defined(XSPICE)`, provide inline no-op stubs in headers. | RC/SPEF contraction only vs full Liberty std-cell-to-XSPICE event-driven partitioning (currently GF180 hardcoded table) | **`exp_fast` only**; major speedup on mixed-signal (`sar12`, `ti12`, `sdm16`, `riscv`) |
| **F06** | **Fork-Parallel PVT `foreach` Engine** | `expMT`, `dd`, `n1x` | `src/frontend/control_par_foreach.h`, `src/frontend/control.c` (L2176) | `#if defined(__linux__) && NGSPICE_OPT_GENERAL && defined(USE_OMP)`; env `NGSPICE_NO_PVT_PAR`, `NGSPICE_PVT_PAR_DIAG` | **PARTIAL**: Clean single-header isolation, but (1) missing from `Makefile.am` `noinst_HEADERS` (`make dist` break); (2) overly restricted to `__linux__` (POSIX `fork()`+pipe works on macOS too). Gate under `NGSPICE_OPT_PAR_FOREACH`. | Process-level parallel corner sweeping (`2t..20t`) vs sequential `foreach` | **Strict-Exact**; `opa1k_pvt16` 3.04s → 0.53s (~5.7×) on multi-core PVT/MC sweeps |

### Group B — Device Evaluation & Unified `CKTload`

| ID | Feature Name | Source Branches | Exact Files | Current Compile / Runtime Guards | Build-Orthogonality Status & Required Fixes | Variants | Accuracy & Workload Fit |
|---|---|---|---|---|---|---|---|
| **F07** | **BSIM4v5/v6 SIMD FP64 Backends (AVX-512, NEON 2/4-wide, N1X SoA-12 + SVE `FEXPA` + `_sg` Super-Groups)** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `bsim4_avx512_{core,glue}.h`, `bsim4_apple_{core,glue}.h`, `bsim4_soa12_{arm64,stages}.h`, `b4v{5,6}{ld,temp,ask,cvtest,trunc,mdel,set,par,bindCSC}.c`, `bsim4v{5,6}{def,ext}.h`, `bsim4/b4temp.c` | `NGSPICE_OPT_ZEN4`, `NGSPICE_OPT_APPLE` (`NGSPICE_OPT_ARM64`), `NGSPICE_OPT_BSIM4_SIMD`, `__ARM_FEATURE_SVE`; env `NGSPICE_NO_{AVX512,NEON,SIMD,LANE_COMPACT}`, `NGSPICE_TOPO_SORT` | **BROKEN (`NGSPICE_OPT_GENERAL=0` + SIMD=1)**: `bsim4_{apple,avx512}_glue.h` unconditionally read `CKTexpFast`, `CKTmrSubActive`, `CKTmrSubEpoch`, `CKTmrFastNodes`, `CKTadevFlag`, `CKTtaPredActive`, `CKTtaSol`, `CKTloadRhsOnly` (guarded by `OPT_GENERAL` in `cktdefs.h`), unconditionally `#include` LUT & FP32 headers, and `extern` `g_exp_rail_*` from `dctran.c`. Fix: accessor macros returning `0` when `OPT_GENERAL=0`, split ISA macros (`AVX512` / `NEON` / `SVE`), decouple LUT/FP32 headers. | 1) Scalar fallback; 2) AVX-512 8-wide (`vrndscalepd`/`vscalefpd` exp/log); 3) ARM64 NEON 2-wide (N1X) / 4-wide (Apple); 4) N1X 6×128b 9-stage fissioned SoA-12 (`B<=24`) + 33-bit `fmask` `_sg` pooling + optional SVE `FEXPA`; 5) Derivative-free FP64 RHS-only (`CKTloadRhsOnly`) | **Strict-Exact** (`<= 3.5e-14` device parity, 100% golden PASS); core device-load engine on all MOSFET circuits |
| **F08** | **BSIM4 Surrogate Evaluators: FP32 RHS-Only & 2D Bicubic Hermite Digital LUT** | `exp1T`..`n1x` (AVX-512); `n1x` (ARM64) | `bsim4_avx512_fp32.h`, `bsim4_lut_avx512.h`, `bsim4_arm64_fp32.h`, `bsim4_lut_arm64.h` | Unconditionally included by `bsim4_{avx512,apple}_glue.h`; runtime: `exp_fast`, `NGSPICE_NO_{BSIM4_FP32,FP32_BSIM4,BSIM4_LUT}`, `NGSPICE_FP32_ALLOW_ANA`, `NGSPICE_SC_FP32_ITERS`, `NGSPICE_LUT_PEX_MIN_N` | **BROKEN (cannot disable at compile time)** + **ENV DRIFT**: Cannot build FP64 SIMD without LUT/FP32; env name differs between x86 (`NO_BSIM4_FP32` + `NO_FP32_BSIM4`) & ARM64 (`NO_FP32_BSIM4` only); `NO_BSIM4_LUT` only on ARM64. Fix: gate under `NGSPICE_OPT_BSIM4_FP32` and `NGSPICE_OPT_BSIM4_LUT` (coupled to `NGSPICE_OPT_EXP_FAST`) + unify env names. | AVX-512 8-wide FP32 vs ARM64 fissioned `B=24` (`6× float32x4_t`) + 4-wide tail; AVX-512 LUT vs ARM64 0-spill 1-wide / chunk=12 6×128b LUT (`Vbs=0` std-cells/PEX) | **`exp_fast` only**; 1.1–1.3× load speedup on X925, bit-exact SAR/SDM, `<= 2%` PLL |
| **F09** | **BSIM4 Caching, Multirate Latency & MT Stamping Modes (L1/L2 Bypass, Step0 Delta-Stamp, `mrLatent`, Zero-TLS Atomic+Rail, OMP-Gather)** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `bsim4_{avx512,apple}_glue.h`, `b4v{5,6}_omp_gather.h`, `cktload.c`, `klu.h` | `NGSPICE_OPT_BSIM4_SIMD`, `NGSPICE_OPT_APPLE` (for `omp_gather.h`), `KLU`, `USE_OMP`; env `NGSPICE_NO_{BLOCK_BYPASS,STEP0,STEP0_PRED,MR_LATENT,MR_PACK}`, `NGSPICE_MR_LATENT_*`, `NGSPICE_AVX_BYPASS_TOL`, `NGSPICE_EXP_DIG_{BYPASS_TOL,RAIL_TOL}` | **PARTIAL**: (1) `b4v{5,6}_omp_gather.h` hardcoded to `NGSPICE_OPT_APPLE` instead of `NGSPICE_OPT_OMP_GATHER`; (2) `NGSPICE_MR_PACK` flipped polarity across branches (`MR_PACK` opt-in on `zen4/as-tr/cuda` vs `NO_MR_PACK` opt-out on `exp1T+`); (3) `NGSPICE_EXP_DIG_{BYPASS_TOL,RAIL_TOL}` missing on ARM64; (4) `bsim4_*_glue.h` assumes unguarded `KLUmatrixLatent*`/`Step0*` fields in `klu.h`. | *Caching*: L1 same-step Taylor + L2 cross-step + Step0 delta-stamp (`stamp_mode=5`) + `mrLatent` freeze. *MT Stamping*: 1T direct vs MT per-thread TLS vs MT Zero-TLS direct atomic+rail vs MT OMP-Gather (`dynamic,4` vs `guided`). | L1/L2/Step0/strict `mrLatent` = **Strict-Exact**; relaxed `mrLatent`/digital bypass = **`exp_fast`**. Huge win on MT & SLS circuits |
| **F10** | **Fast Passive & Behavioral Devices (Pre-baked RES, Flat/Deferred CAP, Fast ASRC/DIO/VSRC/ISRC/VCVS)** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `res/res*.c`, `cap/cap*.c`, `asrc/asrc*.c`, `dio/dio*.c`, `vsrc/vsrc*.c`, `isrc/isrc*.c`, `vcvs/vcvs*.c`, `devdefs.h` | Mostly `NGSPICE_OPT_GENERAL` + `KLU` + `USE_OMP`; `resdefs.h`/`vcvsload.c`/`isrcload.c`/`diotemp.c` unguarded; env `NGSPICE_MR_DEFCAP`, `NGSPICE_CAPMR_MAXSTEP` | **PARTIAL**: Minor unguarded diffs in `resdefs.h`, `vcvsload.c`, `isrcload.c`, `diotemp.c`; `DEVkluPrep`/`DEVkluLoadPar` in `devdefs.h` gated only by `#ifdef KLU`. Group cleanly under `NGSPICE_OPT_FAST_DEVICES`. | Scalar stock load vs pre-baked constant RES (`KLUmatrixAxResCapBase`) + flat CAP CSR SpMV / deferred nodal CAP integration + compiled IFeval ASRC | **Strict-Exact**; critical on PEX/SLS circuits with 100k–10M R/C elements |
| **F11** | **Unified OpenMP `CKTload`, Active-Device List & `CKTloadRhsOnly` Chord Residual Path** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `src/spicelib/analysis/cktload.c`, `cktaccept.c`, `cktinit.c` | `NGSPICE_OPT_GENERAL`, `KLU`, `USE_OMP`, `NGSPICE_OPT_BSIM4_SIMD`; env `NGSPICE_LOAD_MAX_THREADS`, `NGSPICE_NO_ARM64_REBIND`, `NGSPICE_MT_DIAG` | **PARTIAL**: `cktload.c:182` defines `ngspice_arm64_heal_thread_affinity` referenced via ELF-only weak symbols from 6 other files! Move affinity helper to `misc_time.c`/`opt_omp.h`; guard `cktaccept.c` diff. | 1T direct vs MT unified OpenMP KLU team; full Jacobian+RHS load vs derivative-free `CKTloadRhsOnly` (Chord Newton) | **Strict-Exact**; eliminates OpenMP fork/join barriers across device classes & enables fast Chord iterations |

### Group C — Analysis Engines (AC, Transient, NI & Parareal)

| ID | Feature Name | Source Branches | Exact Files | Current Compile / Runtime Guards | Build-Orthogonality Status & Required Fixes | Variants | Accuracy & Workload Fit |
|---|---|---|---|---|---|---|---|
| **F12** | **Batched SIMD Multi-Frequency AC Solver** | `exp1T`..`n1x`, `as-tr/gpu` | `src/spicelib/analysis/acan.c` | `#if defined(KLU) && NGSPICE_OPT_GENERAL`; `#if NGSPICE_OPT_ZEN4` / `#elif NGSPICE_OPT_APPLE && __aarch64__ && __ARM_NEON`; env `NGSPICE_NO_FAST_AC` + `CKTexpFast` | **CLEAN (needs sub-flag split)**: Cleanly falls back to scalar AC when disabled. Split exact batched SIMD (`NGSPICE_OPT_FAST_AC`) from `exp_fast` coarse-grid rational/spline interpolation (`NGSPICE_OPT_EXP_FAST`). | Scalar AC vs 8-freq AVX-512 (`ac_v8d`) vs 4×2-freq NEON (`ac_v8d`; note `ac_v12d` reverted as slower) vs `exp_fast` coarse-grid interpolation | Batched SIMD = **Strict-Exact**; coarse-grid = **`exp_fast`** (`<= 1e-3` rel_rms on `opa1k_pvt16`) |
| **F13** | **Fast `CKTterr` / `CKTtrunc` & Multirate Active-Node Truncation** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `cktterr.c`, `ckttrunc.c`, `cap/captrunc.c`, `b4v{5,6}trunc.c`, `cktdefs.h` | `NGSPICE_OPT_GENERAL`, `NGSPICE_OPT_BSIM4_SIMD`; env `NGSPICE_MR_TRUNC` / `NGSPICE_NO_MR_TRUNC`, `NGSPICE_DIAG_REJ` | **CLEAN**: `CKTterrCacheValid`/`CKTterrWeights[]` are unguarded in `cktdefs.h` (safe for `OPT_GENERAL=0`). Unify positive/negative `NGSPICE_MR_TRUNC` polarity. | Full-circuit truncation vs active-device/active-node multirate truncation; scalar vs SIMD BSIM4/CAP trunc | **Strict-Exact**; exact divided-difference weights & exact quiescent-node skip |
| **F14** | **Transient Engine: LTI-BDF2, Time-Axis Predictor/ZR-Ctrl, `COMPFAST` Active-Submatrix Multirate, `exp_fast` Tuners & Binary Checkpointing** | `zen4`..`n1x` (Checkpoint/UIC/Super-Chord); `exp1T`..`n1x` (LTI/TA/`COMPFAST`/`exp_fast`) | `src/spicelib/analysis/dctran.c`, `cktntask.c`, `cktsopt.c`, `optdefs.h`, `tskdefs.h`, `cktdefs.h` | `#if NGSPICE_OPT_GENERAL` (+ `#ifdef KLU`); `.option exp_fast`; ~35 env vars (`NGSPICE_NO_LTI_TRAN`, `NGSPICE_TA_*`, `NGSPICE_NO_ZR_CTRL`, `NGSPICE_NO_PVT_COAST`, `NGSPICE_UIC_*`, `NGSPICE_MR_COMPFAST`/`CF_*`, `NGSPICE_EXP_{OSC,SAR,NOC}_*`, `NGSPICE_SUPER_*`, `NGSPICE_TRAN_CKPT_*`) | **BROKEN (`NGSPICE_OPT_GENERAL=0` & global coupling)**: (1) `OPT_EXP_FAST` in `cktsopt.c:OPTtbl[]` is UNGUARDED while `case OPT_EXP_FAST:` & `TSKexpFast` are `#if NGSPICE_OPT_GENERAL` (dangling option returning `E_BADPARM`); (2) `g_exp_rail_*` globals defined in `dctran.c` under `OPT_GENERAL` are `extern`'d by BSIM4 headers; (3) mixes exact features with approximate `exp_fast` heuristics under one macro. Fix: split `NGSPICE_OPT_FAST_TRAN` vs `NGSPICE_OPT_EXP_FAST` + move `g_exp_rail_*` into `CKTcircuit` or accessor struct. | 1) LTI-BDF2 constant-step fixed-LU; 2) Conservative TA-Pred/ZR-Ctrl + binary checkpointing; 3) `COMPFAST` micro-stepping active submatrix; 4) `exp_fast` OSC/SAR/NOC tuners | LTI-BDF2 + Checkpoint + conservative TA-Pred = **Strict-Exact**; `COMPFAST` & OSC/SAR/NOC = **`exp_fast`** (3.5–4× on mixed-signal) |
| **F15** | **Fork-Parareal Time-Parallel Transient Engine** | `expMT`, `dd`, `n1x` | `src/spicelib/analysis/dctran_parareal.h`, `dctran.c` (L3024) | `#if defined(__linux__) && NGSPICE_OPT_GENERAL && defined(USE_OMP)`; env `NGSPICE_PARAREAL`, `NGSPICE_NO_PARAREAL`, `NGSPICE_PARAREAL_{P,K,TOL,OVERLAP,COARSE_FAST,COARSE_RELTOL,DIAG}` | **PARTIAL**: Clean header stub, but (1) missing from `Makefile.am` `noinst_HEADERS`; (2) Linux-only (`fork()`+mmap/pipe can be generalized to POSIX). Gate behind `NGSPICE_OPT_PARAREAL`. | Single-long-run time-parallel (`P` time slices, `K` iterations, optional fast coarse propagator) vs sequential time-stepping | **Tolerance-Controlled Exact** (`NGSPICE_PARAREAL_TOL`); ideal for small/med periodic/smooth circuits (`pll_ring`) at 4–10t where spatial MT saturates (avoid on chaotic 1-bit SDM) |
| **F16** | **Fast NI Convergence (`NIconvTest`), Predictor (`NIpred`), `NIacIter` & Shamanskii/Chord `NIiter`** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `src/maths/ni/niconv.c`, `niiter.c`, `nipred.c`, `niaciter.c` | `NGSPICE_OPT_GENERAL`, `NGSPICE_OPT_APPLE` (`niconv.c`), `USE_OMP`; env `NGSPICE_NO_CHORD`, `NGSPICE_TA_CHORD`, `NGSPICE_CHORD_STATS`, `NGSPICE_SUPER_CHORD_*`, `NGSPICE_EXP_DIG_{RELTOL,VNTOL}`, `NGSPICE_NO_RAIL_CLAMP`, `NGSPICE_TRAN_TRACE`, `NGSPICE_SETUP_PROF` | **BROKEN (`NGSPICE_OPT_GENERAL=0` & N1X hardcode)**: (1) `niiter.c` tightly bundles delta-form Chord, `CKTloadRhsOnly`, `SMPkluSub*` under `OPT_GENERAL`; (2) `niconv.c:121` & `niiter.c:259` hardcode `schedule(guided)` / N1X clamps under `#if __aarch64__ && __linux__`. Fix: gate under `NGSPICE_OPT_NI_FAST` + runtime topology helper. | Scalar vs NEON 2×128b (Apple) vs NEON 6×128b + `rflags_dig` (N1X); full Newton vs Shamanskii/Chord + Super-VLSI (`N>=100k`) CTS noncon chord reuse; strict tol vs `exp_fast` digital tol + rail clamp | Strict Chord + `NIconvTest` SIMD = **Strict-Exact**; `EXP_DIG_RELTOL/VNTOL` + rail clamp = **`exp_fast`** |

### Group D — Linear Solvers (Sparse, KLU, JIT & Domain Decomposition)

| ID | Feature Name | Source Branches | Exact Files | Current Compile / Runtime Guards | Build-Orthogonality Status & Required Fixes | Variants | Accuracy & Workload Fit |
|---|---|---|---|---|---|---|---|
| **F17** | **Flat Contiguous-CSC Sparse 1.3 + Slab-Linear `spClear` + Zero-Skip `spFactor`** | All 8 `opt/*` | `src/maths/sparse/sp{alloc,build,defs,factor,solve,utils}.*` | `#if NGSPICE_OPT_GENERAL`; runtime kill-switch `NGSPICE_NO_SPARSE_FLAT` | **CLEAN**: Fully guarded in `spdefs.h:791,821` and `.c` files; zero external deps. Expose dedicated `NGSPICE_OPT_SPARSE_FLAT`. | Linked-list Sparse 1.3 vs flat contiguous CSC (`FlatVal`/`FlatRow`/`FlatURowStart`) | **Strict-Exact**; 2.3–4.2× faster `spFactor`/`spSolve` for non-KLU fallback (`--solvers sparse`) |
| **F18** | **Fast KLU COO-to-CSC (`KluFlatCOO` O(1) Bind) & Parallel Symbolic/Factor/Scale** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` (`KluFlatCOO` in `exp1T`+) | `klu.c`, `klu_analyze.c`, `klu_factor.c`, `klu_scale.c`, `klu_diagnostics.c`, `klu_extract.c`, `amd_2.c`, `klusmp.c` | Mix of `NGSPICE_OPT_GENERAL && USE_OMP` and raw `USE_OMP` | **BROKEN (`NGSPICE_OPT_GENERAL=0`)**: `klu_analyze.c:10,64,85` & `klu_factor.c:11,131,624` gate parallel code only on `USE_OMP` (omit `NGSPICE_OPT_GENERAL`); `klusmp.c:286–309` initializes extension fields unguarded. Fix: guard all under `NGSPICE_OPT_KLU_PAR` / `NGSPICE_OPT_GENERAL`. | Serial stock KLU setup vs `KluFlatCOO` O(1) bind + parallel BTF/AMD/factor/scale | **Strict-Exact**; speeds setup on medium–1.35M-node VLSI |
| **F19** | **3-Tier Parallel `KLU_refactor` + Wave 3 Incremental + Wave 3B Separator Schur Delta + Quasi-Newton + `>64c` Cap Lift** | All 8 `opt/*` (`7a6b463b1` `>64c` in `zen4`..`n1x`; quasi-Newton in `expMT`+; 6×128b NEON in `n1x`) | `src/maths/KLU/klu_refactor.c` | `!COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP`; raw `#elif defined(__aarch64__)` for NEON; env `NGSPICE_NO_{PAR_KLU,PARTIAL_KLU,KLU_INC}`, `NGSPICE_KLU_INC_{REL,REL_FORCE,AZ_REL,LX_REL,LX_ABS}`, `NGSPICE_KLU_{MAX_THREADS,PROF}` | **BROKEN (3 hazards)**: (1) Raw `__aarch64__` bypasses `NGSPICE_OPT_ARM64`; (2) hardcoded N1X `5t`/`10t` clamp at L3507 throttles ARM64 servers; (3) cross-module TLS `g_klu_dd_sub_threads` (L3504) breaks if `klu_sptrsv.c` is disabled; (4) 3-way merge conflict with SME2/Metal/CUDA hooks. Fix: `NGSPICE_OPT_KLU_PAR`, runtime topology probe, move TLS to `klusmp.c`, `KLUDenseTailOps` vtable. | 1) Serial 1T (4× unroll / 6×128b NEON); 2) Parallel 3-tier bit-exact (`rel_tol=0`); 3) Quasi-Newton inc (`rel_tol=1.5e-3` + 1-step IR); 4) `>64c` cap lift up to 128t (`work>=4B`); 5) Dense-tail offload (CPU/SME2/Metal/CUDA) | `rel_tol=0` = **Strict-Exact**; `rel_tol>0` + IR = **Exact-After-IR**; 31–78% of SLS #2/#3 runtime (`n>=2048`, `nnz>=100k`), 1.91× NEON scatter/L-scale on X925 |
| **F20** | **64-Band L2-Banded `SMPkluChordSolve`/IR, Delta-Form `SMPkluSolveDelta`, Reciprocal `KLU_solve` & Wavefront Parallel `klu_sptrsv`** | All 8 `opt/*` (Delta/Sub in `exp1T`+; 1-CCD zero-RHS skip in `expMT`+; 0-`ins` 12-acc + short-row fast-path in `n1x`) | `klusmp.c`, `klu_solve.c`, `klu_sptrsv.{c,h}`, `smpdefs.h` | `KLU && NGSPICE_OPT_GENERAL && USE_OMP`; `NGSPICE_OPT_APPLE` (`klu_solve.c`, `klu_sptrsv.c`); env `NGSPICE_NO_{KLU_IR,CHORD,APPLE_SPTRSV_CLAMP}`, `NGSPICE_SPTRSV_THREADS` | **BROKEN (4 hazards)**: (1) `klu_solve.c:349` gates NEON solve on `NGSPICE_OPT_APPLE` alone, reading `ref_inv_udiag_valid` populated only when `OPT_GENERAL=1`; (2) `klu_solve.c:415` on `n1x` dropped `!NGSPICE_OPT_APPLE` strict-div guard; (3) `g_klu_dd_sub_threads` defined in `klu_sptrsv.c:51` couples it to `klu_dd`/`klu_refactor`; (4) `klu_sptrsv.c:640` & `klusmp.c` hardcode N1X `5t`/`10t` clamps & `as-tr` regressed 64-band `ir_cap`/`chord_cap` to `32`. | Serial `KLU_solve` (strict IEEE div vs reciprocal `ref_inv_udiag`, scalar vs NEON) | Lock-free wavefront `klu_sptrsv` (1-CCD 8t Zen / 5t N1X / large-core Apple / DD sub-team) with zero-RHS skip + 0-`ins` 12-acc + `deg<12` 4-acc (`3.05×`) | 64-band L2-banded IR / Chord / Delta-Form / `COMPFAST` sub-solve | **Strict-Exact** (strict div & SpTRSV) / **Near-Bit-Exact** (`ref_inv_udiag`); 6–25% of SLS #1/#3 (`n>=8192`) |
| **F21** | **Two-Tier KLU Runtime JIT & Flat-LU Engine (Linear-First AMD, Equilibrated FP32+FP64-IR, Tier-A x86 VEX / AArch64 LDP-FMLS-STP, Tier-B Flat-CSC/CSR)** | `exp1T`..`dd` (x86-64); `n1x` (+ AArch64 Tier-A & 6×128b NEON Tier-B) | `src/maths/KLU/klu_jit_x64.{c,h}`, `klu_jit_arm64_emit.h`, `klusmp.c`, `klu_refactor.c` | `KLU_JIT_X64_AVAILABLE = (x86_64 \|\| aarch64) && __linux__ && !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL`; env `NGSPICE_NO_KLU_{JIT,LINFIRST}`, `NGSPICE_KLU_FP32`, `NGSPICE_KLU_LINFIRST_MIN_N`, `NGSPICE_KLU_JIT_*` | **BROKEN (3 hazards)**: (1) Fused into `NGSPICE_OPT_GENERAL` (no independent `NGSPICE_OPT_KLU_JIT`); (2) `klu_jit_x64.c` uses `__attribute__((target("avx512f...")))` unconditionally on `__x86_64__` (bypasses `--disable-opt-zen4`) & raw `#elif defined(__aarch64__)` (bypasses `OPT_ARM64`); (3) `klu_jit_x64.h:32` hardcodes `defined(__linux__)`, blocking macOS Apple Silicon (only needs `MAP_JIT` + `pthread_jit_write_protect_np`!). | 1) **Tier-A Unrolled JIT** (`n<10k`, `<3.2 MiB` code): x86-64 VEX/AVX2/FMA3 or AArch64 6×/4×/2×/1× `LDP+FMLS+STP` + 6-acc Belady SpTRSV; 2) **Tier-B Flat-CSC/CSR** (`n>=10k`): AVX-512 or 6×128b NEON; 3) **Precision**: FP64 (`std`) vs Equilibrated FP32 LU + FP64 KCL Delta-Residual IR (`exp_fast`) | **Exact-After-IR** (`1e-15` FP64 fixed point in both tiers); massive 1T speedup on `pll`, `sar12`, `sdm16`, `ti12`, `riscv` |
| **F22** | **N-Way Schur-Complement Domain Decomposition & Hub-CCC V8/V9 Fused Persistent-Team GMRES** | `dd` (AVX-512); `n1x` (+ 6×128b NEON) | `src/maths/KLU/klu_dd.h`, `klu_dd_methods.h`, wired in `klusmp.c` | `#if defined(KLU) && defined(USE_OMP) && NGSPICE_OPT_GENERAL`; raw `__AVX512F__` / `__aarch64__ && __ARM_NEON`; 16 env vars (`NGSPICE_DD`, `NGSPICE_NO_DD`, `NGSPICE_DD_*`) | **BROKEN (3 hazards)**: (1) `klu_dd.h` & `klu_dd_methods.h` **missing from `src/maths/KLU/Makefile.am` `noinst_HEADERS`** (`make dist` fails); (2) raw `__AVX512F__`/`__aarch64__` bypasses `OPT_ZEN4`/`OPT_ARM64`; (3) no independent `NGSPICE_OPT_KLU_DD` flag & depends on `g_klu_dd_sub_threads` in `klu_sptrsv.c`. | `v1` Exact Dense Schur | `v8` Tree-KLU nested parallel | `v9` Hub-CCC power-rail torn + distance-2 colored / 2-level RAS + fused persistent-team GMRES (`1e-12` V-norm tol) | **Exact-After-IR** (`<= 1e-12` V-norm, exact KLU fallback); targets **many-core SLS (`32–160c`, `N>=1M`)** where standard KLU saturates |

### Group E — Hardware Accelerators & Platform / Topology Runtime

| ID | Feature Name | Source Branches | Exact Files | Current Compile / Runtime Guards | Build-Orthogonality Status & Required Fixes | Variants | Accuracy & Workload Fit |
|---|---|---|---|---|---|---|---|
| **F23** | **Apple Silicon ARMv9.2+ SME2 FP64 FMOPA Dense-Tail KLU Refactor** | `as-tr`, `as-gpu` | `src/maths/KLU/klu_apple_sme2.h`, `klu_refactor.c`, `configure.ac`, `opt_config.h`, `src/maths/KLU/Makefile.am` | `NGSPICE_OPT_APPLE_SME2` (only in `as-tr` `798c6cc7b`, missing in `as-gpu`!) + `__APPLE__ && __ARM_FEATURE_SME2 && __ARM_FEATURE_LOCALLY_STREAMING && !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP`; placeholder `NGSPICE_OPT_APPLE_{M5,M6}`; env `NGSPICE_NO_APPLE_SME2_KLU`, `NGSPICE_SME2_{MAX_TAIL,MIN_COL_PCT,MIN_CUM_PCT}` | **PARTIAL (3 gaps)**: (1) `as-gpu` diverged before `798c6cc7b`, missing `NGSPICE_OPT_APPLE_SME2` guard; (2) `--enable-opt-apple-sme2=yes` without `--enable-opt-apple=yes` doesn't add `-mcpu=native` / `+sme2`, so `opt_config.h` silently resets `SME2=0`; (3) duplicates ~70% of host dense-tail Schur orchestrator with `klu_cuda_dense_tail.h`. Note: `NGSPICE_OPT_APPLE_{M5,M6}` currently have zero active code consumers. | Pure CPU SME2 8×8 FP64 `svmops_za64_f64_m` (16-row packed-A panels, incremental `D_prev` + `sep_A_prev` delta-A, NEON panel LU; also activates at `1T` for `n>=100k`, `nnz>=2M`) vs hybrid SME2+Metal 4 | **Strict-Exact** (53-bit IEEE-754 FP64); SLS circuits (`S=128..4096` dense tail) on Apple M4/M5/M6+ |
| **F24** | **Apple Silicon Metal 4 Neural-Accelerator Ozaki-II FP64 GPU Offload** | `as-gpu` | `src/maths/KLU/klu_apple_metal.h` (1,315 LOC), `klu_apple_sme2.h`, `src/maths/KLU/Makefile.am` | **No configure flag!** Guarded by `defined(__APPLE__) && defined(__aarch64__) && !COMPLEX && !DLONG`, **only included inside `klu_apple_sme2.h`**; runtime `dlopen` (`Metal.framework`/`Foundation`/`libobjc.A.dylib`), embedded MSL 4.0; env `NGSPICE_NO_APPLE_METAL_{KLU,LU}`, `NGSPICE_METAL_{MAX_GPU_CORES,LU_GPU_PCT,HEAVY_DEN}` | **BROKEN (hard-coupled to SME2 + no build flag)**: (1) Disabling SME2 (`NGSPICE_OPT_APPLE_SME2=0` or `NGSPICE_NO_APPLE_SME2_KLU=1`) **silently kills Metal 4 GPU offload too**; (2) no `--enable-opt-apple-metal` / `NGSPICE_OPT_APPLE_METAL` toggle; (3) hardcoded `12`-GPU-core assumption (`gc < 12`, `mtl_gc_lu >= 12`) won't scale cleanly to Pro/Max/Ultra (20–80 GPU cores). Fix: add `NGSPICE_OPT_APPLE_METAL`, decouple from SME2 via shared `klu_dense_tail_host.h` + `KLUDenseTailOps`, query real GPU core count or drop hardcoded `12`. | 1) All-GPU-cores unconstrained vs persistent-TG core cap (`NGSPICE_METAL_MAX_GPU_CORES=1..11`); 2) GEMM-only (`NO_APPLE_METAL_LU=1`) vs hybrid CPU-SME2 + GPU-Metal blocked LU (`NB=256`, `S>=1280`, `LU_GPU_PCT`); 3) 2-half CPU+GPU overlap (`gc<4`) vs full-GPU 2-half (`gc>=4`) | **Strict-Exact** (15-modulus Ozaki-II CRT + Q0.128 + exact `ulong` IEEE-754 add; `compare_raw PASS` `7.68e-4`/`7.23e-3`); M5/M6+ SLS (`-84.6s` / ~17.5% faster refactor on `soc_tinycoral_ecg_1p18m_probe_50ns`, >300 GFLOP/s effective FP64) |
| **F25** | **NVIDIA CUDA Dense-Tail Schur-Complement KLU Refactor Accelerator** | `cuda` | `src/maths/KLU/klu_cuda_dense_tail.{cu,h}`, `klu_refactor.c`, `configure.ac`, `opt_config.h`, `src/Makefile.am`, `src/maths/KLU/Makefile.am` | `--enable-opt-cuda` (default `no`), `--with-cuda=DIR`, `--with-cuda-arch=ARCH`, `NGSPICE_OPT_CUDA` (`KLU_HAVE_CUDA_DENSE_TAIL` requires `OPT_GENERAL && USE_OMP && !COMPLEX && !DLONG`); env `NGSPICE_NO_CUDA_{KLU,TRSV}`, `NGSPICE_CUDA_{MODE,FP64_NATIVE,OZAKI_BITS,SM_COUNT,TAIL_DENS}` | **BROKEN (4 build/link hazards)**: (1) `src/Makefile.am` ONLY links `libklucuda.a` into `ngspice_LDADD`, omitting `libngspice_la_LIBADD`, `libspice_la_LIBADD`, and `ngmultidec_LDADD` → **link failure** with `--with-ngshared`/`--with-tcl`; (2) `configure.ac` appends `CUDA_LIBS` globally to `LIBS` (pollutes all targets & fails if `--disable-klu`); (3) `cublasSetSmCountTarget()` (cuBLAS 12.2+) called unguarded (whereas Ozaki `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH` IS guarded); (4) lacks 1T entry gate in `klu_refactor.c` (`max_t > 1` required). Fix all 4 + unify behind `KLUDenseTailOps`. | 1) `fp32` (default): 10+ TFLOP/s `cublasSgemm` + FP32 coop LU + GPU FP64 `d_D_prev` + Wave 3B 1-step FP64 IR + auto FP64 fallback; 2) `ozaki`: cuBLAS 13.3+ fixed-point FP64 emulation (`OZAKI_BITS=48..96`, ~1.5 TFLOP/s) + IR; 3) `fp64`/`native`: IEEE-754 `cublasDgemm` + FP64 coop LU; 4) SM scaling cap (`NGSPICE_CUDA_SM_COUNT`) | `fp64` = **Strict-Exact**; `ozaki`/`fp32`+IR = **Exact-After-IR** (auto exact fallback on NaN/Inf/zero-pivot); SLS (`S=128..6144`) on NVIDIA Blackwell/Ada/Ampere/Hopper GPUs |
| **F26** | **macOS Tiered QoS, 1ms `libomp` Blocktime & Heterogeneous Large-Core Clamping** | `as-tr`, `as-gpu` | `src/misc/misc_time.c`, `src/maths/KLU/klusmp.c`, `klu_sptrsv.c`, `klu_refactor.c` | `#if defined(__APPLE__)` (inside `#ifdef USE_OMP` in `misc_time.c`); env `NGSPICE_NO_APPLE_QOS`, `NGSPICE_NO_APPLE_SPTRSV_CLAMP`, `KMP_BLOCKTIME`, `OMP_WAIT_POLICY` | **PARTIAL (3 gaps)**: (1) `ngspice_apple_init_qos` (`__attribute__((constructor))`) is nested inside `#ifdef USE_OMP`, so `--disable-openmp` 1T macOS builds lose `QOS_CLASS_USER_INTERACTIVE`; (2) `klusmp.c` large-core clamps have no runtime bypass env var (`NGSPICE_NO_APPLE_SPTRSV_CLAMP` only checked in `klu_sptrsv.c`); (3) should be decoupled from ARM64 SIMD (`NGSPICE_OPT_APPLE_OS` / `#if defined(__APPLE__)`). | 2-tier (M1–M5 P+E) and 3-tier (M6 Super+P+E) QoS via `sysctlbyname("hw.nperflevels")`; respects `taskpolicy -c utility/background`; weak-linked `kmp_set_blocktime(1)` | **Strict-Exact**; prevents E-cores from stalling barrier-heavy KLU SpTRSV/IR/Chord waves & saves power headroom on Apple Silicon |
| **F27** | **Monotonic/Hardware Timers (`CLOCK_MONOTONIC` / `cntvct_el0`) & Cross-Platform Spin-Wait Primitives** | `zen4`..`n1x`, `as-tr/gpu`, `cuda` | `src/misc/misc_time.c`, `klu_refactor.c`, `klu_sptrsv.c`, `klu_dd.h`, `klu_jit_x64.c` | `NGSPICE_OPT_APPLE && __aarch64__` (`cntvct_el0`); `CLOCK_MONOTONIC` on Linux; 3 divergent spin-wait implementations (`pause`, `yield`, `isb` + `2047u`/`16383u`/`65535u` + `sched_yield`) | **PARTIAL (divergence)**: (1) `cntvct_el0` timer is portable ARM64 (Linux + macOS), shouldn't be named `apple_fast_wtime` or tied to `NGSPICE_OPT_APPLE`; (2) 3 different ARM64 spin-wait policies across `zen4`, `as-tr`, and `n1x`. Fix: unify `ngspice_cpu_relax(cnt, mask)` in `opt_omp.h`. | x86 `pause` (`2047u`) vs ARM64 Linux `isb`/`yield` vs Apple Silicon adaptive `isb` (`16383u` large-only / `2047u` E-active / `65535u` SpTRSV) | **Strict-Exact**; eliminates timer syscall overhead in `NIiter` & prevents spin-wait thermal/priority collapse |
| **F28** | **Runtime CPU Topology, CCD/Cluster Team Clamping, Big.LITTLE Scheduling & Affinity Healing** | `zen4`..`n1x` (CCD rebind); `n1x` (ARM64 affinity heal + `5t`/`10t` clamps + `schedule(guided)`) | `src/misc/misc_time.c`, `src/spicelib/analysis/cktload.c`, `klu_refactor.c`, `klu_sptrsv.c`, `klusmp.c`, `niconv.c`, `niiter.c`, `subckt.c`, `b4v{5,6}_omp_gather.h` | `#if defined(__linux__)` (`sched_setaffinity`), `#if defined(__aarch64__) && defined(__linux__)` (hardcoded `5t`/`10t` + `schedule(guided)` + weak `ngspice_arm64_heal_thread_affinity`); env `NGSPICE_NO_CCD_REBIND`, `NGSPICE_NO_ARM64_REBIND` | **BROKEN on ARM64 Servers & non-ELF linkers**: (1) Hardcoded `5t`/`10t` clamps & `schedule(guided)` under `#if __aarch64__ && __linux__` will **severely throttle 64–128c homogeneous ARM64 servers** (Grace/Neoverse/Ampere)! (2) Weak symbol `ngspice_arm64_heal_thread_affinity` defined in `cktload.c` is ELF-only. Fix: runtime sysfs (`cpu_capacity` + `cache/index3/shared_cpu_list`) + macOS `sysctl` topology probe in `misc_time.c` exposing `ngspice_topo_info_t`. | Homogeneous CCD/NUMA (`schedule(static)`, 1-CCD 8t SpTRSV, CCD pinning) vs Heterogeneous big.LITTLE (`schedule(guided)`, P-core/Super-core clamp, affinity healing) | **Strict-Exact**; critical for scaling on both hybrid desktops (N1X/Apple/Intel Hybrid) and many-core servers (EPYC/Grace) |

---

## 3. Dependency / Orthogonality Matrix, Conflict Analysis & Target Abstractions

### 3.1 Feature Dependency & Mutual-Exclusion Matrix

| Feature / Subsystem | Hard Compile Dependencies | Soft / Runtime Interactions | Mutual Exclusions |
|---|---|---|---|
| **F01** Spectre `.scs` | None (optional `OSDI`) | Feeds into F02/F03/F05 parser pipeline | None |
| **F02** Fast Parser / `subckt` | `USE_OMP` (for parallel `subckt`) | Uses F28 topology/affinity helper | None |
| **F03** `.uselib` Cache | POSIX (`!_WIN32`) | Accelerated by F01/F02 | None |
| **F04** PVT-VM Stash / Warm DCOP | Core frontend/CKT | Pairs with F06 (`par_foreach`), F14 (`LTI-BDF2`), F12 (`fast AC`) | None |
| **F05** MNA Compiler & MSD Liberty | **`XSPICE`** (required for `ms_dig_part`!), `NGSPICE_OPT_EXP_FAST` | Only runs when `.option exp_fast=1` / `NGSPICE_EXP_FAST=1`; interacts with F07/F08/F14 | Disabled in `strict`/`std-*` profiles |
| **F06** Fork-Parallel PVT `foreach` | POSIX (`fork`+`pipe`), `USE_OMP` | Runs independent corners; forces inner `OMP_NUM_THREADS=1` per child | Mutually exclusive with inner spatial MT (by design: corner-level > intra-corner MT for small circuits) |
| **F07** BSIM4 SIMD FP64 | ISA (`AVX512F` or `NEON`, opt `SVE`) | Optional KLU/Sparse direct/TLS/Gather stamping (F09/F11) | `AVX512` (x86-64) vs `ARM64 NEON/SVE` (AArch64) are arch-exclusive |
| **F08** BSIM4 FP32 & Digital LUT | F07 (SIMD glue), `NGSPICE_OPT_EXP_FAST` | Triggered only in `exp_fast`; reads rail flags from F14 (`dctran.c`) | Disabled in `strict`/`std-*` profiles |
| **F09** BSIM4 Bypass / Step0 / `mrLatent` / Gather | F07; `KLU` (for Step0/`mrLatent`); `USE_OMP` (for Gather/Zero-TLS) | Step0 integrates with F11 (`CKTload`) and F19 (`KLU_refactor`) | MT stamping modes are mutually exclusive per circuit: TLS vs Zero-TLS Atomic+Rail vs OMP-Gather |
| **F10/F11** Fast RES/CAP/ASRC + Unified `CKTload` | `KLU` (for pre-baked RES/CAP & Step0); `USE_OMP` (for MT team) | Feeds F19/F21/F22; `CKTloadRhsOnly` feeds F16/F20 Chord | None |
| **F12** Batched SIMD AC | `KLU`; optional ISA (`AVX512` / `NEON`); `OPT_EXP_FAST` (coarse grid) | Pairs with F04/F06 on AC PVT corners | Scalar vs `ac_v8d` (exact) vs coarse-grid (`exp_fast`) |
| **F13/F14/F16** Fast Trunc, Tran, NI | `KLU` (for Chord/`COMPFAST`/LTI); `OPT_EXP_FAST` (for OSC/SAR/NOC/DIG-tol) | `COMPFAST` uses F20 `SMPkluSub*`; Chord uses F11 `CKTloadRhsOnly` + F20 `SMPkluChordSolve` | LTI-BDF2 bypasses nonlinear Newton/Chord when circuit is purely LTI |
| **F15** Fork-Parareal | POSIX (`fork`+`mmap`), `USE_OMP` | Uses F14 transient inner solver (optionally `exp_fast` coarse propagator) | Mutually exclusive with spatial MT KLU/DD (targets small/med long runs) |
| **F17** Flat Sparse 1.3 | None (`!KLU` fallback) | Used when `--solvers sparse` or KLU unavailable | Mutually exclusive with KLU (`F18`–`F25`) per matrix |
| **F18/F19/F20** KLU Parallel Refactor / SpTRSV / Chord | `KLU`, `!COMPLEX && !DLONG`, `USE_OMP` (for MT) | F19 hosts dense-tail vtable for F23/F24/F25; F20/F19 obey F22 `g_klu_dd_sub_threads` & F26/F28 topology clamps | Serial 1T KLU vs F21 JIT/Flat-LU vs F19 Parallel KLU vs F22 DD |
| **F21** KLU JIT & Flat-LU | `KLU`, `(x86_64 \|\| aarch64)`, OS exec-mmap (Linux `mmap` or macOS `MAP_JIT`), `!COMPLEX && !DLONG` | Hooks into F18/F19/F20; FP32+IR mode gated by `exp_fast`/`NGSPICE_KLU_FP32` | **1T only** (mutually exclusive with F19 parallel refactor & F22 DD) |
| **F22** KLU Domain Decomposition (Hub-CCC V8/V9) | `KLU`, `USE_OMP`, `!COMPLEX && !DLONG` | Uses F19/F20 sub-teams (`g_klu_dd_sub_threads`); optional AVX-512 / NEON dense kernels | Mutually exclusive with F21 JIT and F23–F25 single-block dense-tail offload |
| **F23** Apple SME2 Dense-Tail | `KLU`, `USE_OMP`, `F19`, `__APPLE__ && __ARM_FEATURE_SME2 && __ARM_FEATURE_LOCALLY_STREAMING` | Shares host dense-tail Schur orchestrator with F24/F25 | Mutually exclusive with F25 (CUDA) at build/runtime; composable with F24 (Metal 4) |
| **F24** Apple Metal 4 Ozaki-II GPU | `KLU`, `USE_OMP`, `F19`, `__APPLE__ && __aarch64__` (runtime Metal 4 check via `dlopen`) | **Currently hard-coupled to F23** — must be decoupled via `KLUDenseTailOps` so Metal 4 works even if SME2 is disabled! | Mutually exclusive with F25 (CUDA); composable with F23 (SME2) |
| **F25** NVIDIA CUDA Dense-Tail | `KLU`, `USE_OMP`, `F19`, CUDA Toolkit (`nvcc`, `cublas`, `cudart`) | `fp32`/`ozaki` modes set `ps->approx_dirty=1` → require F20 Wave 3B 1-step FP64 IR | Mutually exclusive with F23/F24 (Apple) |
| **F26/F27/F28** QoS, Timers, Spin-Wait, Topology | OS-specific (`__APPLE__` / `__linux__`); `USE_OMP` for team binding | Consumed by F02, F09, F11, F16, F19, F20, F22, F23 | None (clean OS dispatch) |

### 3.2 Consolidated Catalog of All 18 Build-Orthogonality & Portability Hazards

Every single hazard below was verified directly in the git trees across Slices 1–4 and **must be resolved** before declaring the unified branch build-orthogonal:

1. **`NGSPICE_OPT_GENERAL=0` + `BSIM4_SIMD=1` compile failure**: `bsim4_{apple,avx512}_glue.h` unconditionally dereference `CKTexpFast`, `CKTmrSubActive`, `CKTmrSubEpoch`, `CKTmrFastNodes`, `CKTadevFlag`, `CKTtaPredActive`, `CKTtaSol`, `CKTloadRhsOnly` (which disappear from `CKTcircuit` when `NGSPICE_OPT_GENERAL=0`).
2. **`NGSPICE_OPT_GENERAL=0` breaks `klu_analyze.c`, `klu_factor.c`, `klu_solve.c`, `klusmp.c`, `niiter.c`**: Missing `NGSPICE_OPT_GENERAL` guards in `klu_analyze.c:10,64,85`, `klu_factor.c:11,131,624`, `klu_solve.c:349` (reads `ref_inv_udiag_valid`), `klusmp.c:286–309`, and `niiter.c`.
3. **Unguarded `mna_compiler.c` & `ms_dig_part.c` (`--disable-xspice` runtime crash)**: Both compiled & invoked unconditionally in `inp.c`; `ms_dig_part.c` rewrites standard cells into XSPICE `d_lut`/`d_dff`/`adc_bridge` even when `--disable-xspice` is configured.
4. **Dangling `.option exp_fast` when `NGSPICE_OPT_GENERAL=0`**: `OPT_EXP_FAST` in `optdefs.h` and `cktsopt.c:OPTtbl[]` are unguarded while `TSKexpFast` and `case OPT_EXP_FAST:` are guarded.
5. **Global coupling `g_exp_rail_*` from `dctran.c` into BSIM4 headers**: `bsim4_lut_*.h` and `bsim4_*_glue.h` `extern` globals defined inside `dctran.c` under `#if NGSPICE_OPT_GENERAL`.
6. **BSIM4 LUT & FP32 cannot be toggled off at compile time**: Unconditionally `#include`d and called by `bsim4_{apple,avx512}_glue.h`.
7. **Metal 4 GPU hard-coupled to SME2 with no compile flag**: `klu_apple_metal.h` is only included inside `klu_apple_sme2.h` (so disabling SME2 silently disables Metal 4), has no `NGSPICE_OPT_APPLE_METAL`, and `opt/apple-silicon-gpu` diverged before `798c6cc7b` (`NGSPICE_OPT_APPLE_SME2`).
8. **`opt/cuda` link failures on `--with-ngshared`/`--with-tcl`/`ngmultidec` + global `LIBS` pollution**: `src/Makefile.am` only links `libklucuda.a` into `ngspice_LDADD` (missing `libngspice_la_LIBADD`, `libspice_la_LIBADD`, `ngmultidec_LDADD`), while `configure.ac` appends `CUDA_LIBS` to global `LIBS` even when `--disable-klu`.
9. **Unguarded `cublasSetSmCountTarget()` in `klu_cuda_dense_tail.cu:382`**: Fails to compile on CUDA `< 12.2` (unlike Ozaki `CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH`, which IS guarded).
10. **Cross-module TLS symbol `g_klu_dd_sub_threads` in `klu_sptrsv.c:51`**: Referenced by `klu_refactor.c:3504` and `klu_dd.h:60`; disabling `klu_sptrsv` independently breaks linking.
11. **ELF-only weak symbol `ngspice_arm64_heal_thread_affinity` in `cktload.c:182`**: Referenced via `__attribute__((weak))` from 6 files (`klu_refactor.c`, `klu_sptrsv.c`, `klusmp.c`, `subckt.c`, `bsim4_apple_glue.h`, `b4v{5,6}_omp_gather.h`); non-portable to macOS/MSVC/standalone KLU.
12. **Raw ISA macros bypassing `opt_config.h`**: `klu_jit_x64.c` uses unconditional `__attribute__((target("avx512f...")))` (ignores `--disable-opt-zen4`); `klu_dd.h`, `klu_refactor.c`, `klu_sptrsv.c`, `klu_jit_x64.c` use raw `__AVX512F__` / `__aarch64__` instead of `NGSPICE_OPT_SIMD_*`.
13. **Hardcoded N1X `5t`/`10t` clamps & `schedule(guided)` under `#if __aarch64__ && __linux__`**: Present in `klu_refactor.c:3507`, `klu_sptrsv.c:640`, `klusmp.c:1306/1726/1892`, `niconv.c:121`, `niiter.c:259` — will severely throttle 64–128c homogeneous ARM64 servers (Grace, Neoverse, Ampere).
14. **Hardcoded `12`-GPU-core assumption in `klu_apple_metal.h`** (`gc < 12`, `mtl_gc_lu >= 12`): Does not generalize to Apple Pro/Max/Ultra GPUs (20–80 cores).
15. **Linux lock-in of `klu_jit_x64.h:32`**: Hardcodes `defined(__linux__)`, blocking macOS Apple Silicon from Tier-A/B JIT despite OS-agnostic `klu_jit_arm64_emit.h` (only needs `MAP_JIT` + `pthread_jit_write_protect_np`).
16. **Missing `noinst_HEADERS` in `Makefile.am` (`make dist` broken)**: 5 headers (`klu_dd.h`, `klu_dd_methods.h`, `control_par_foreach.h`, `dctran_parareal.h`, `nglib_cache.h`) are absent from `noinst_HEADERS`.
17. **macOS `nglib_cache.h` regression in `opt/AHJ11488B` & `USE_OMP`-gated 1T macOS QoS**: `n1x` lacks `#elif defined(__APPLE__) st->st_mtimespec` (won't compile on macOS), and `ngspice_apple_init_qos` is inside `#ifdef USE_OMP` (1T `--disable-openmp` macOS builds miss QoS boost).
18. **3-way `klu_refactor.c` dense-tail conflict + 70% host-orchestrator duplication + 3 divergent ARM64 spin-wait policies**: `klu_apple_sme2.h`, `klu_apple_metal.h`, and `klu_cuda_dense_tail.h` inject directly into `klu_refactor.c` and duplicate identical dense-tail Schur bookkeeping (`u_ext_len`, `j_c21_split`, `heavy_j_slot`, `D_delta`, `U12_heavy`, `dU_heavy`, `sep_A_prev`).

### 3.3 Core Architectural Pillar: 3-Layer Orthogonal Architecture

Today's branches conflate three distinct engineering concerns into single macros: **(1) CPU/accelerator ISA & microarchitecture** (e.g., `NGSPICE_OPT_ZEN4`, `NGSPICE_OPT_APPLE_M5`), **(2) SoC/server core counts, cache clusters, & NUMA geometry** (e.g., hardcoded `5t` N1X SpTRSV clamps or `8t` Zen CCD assumptions), and **(3) which optimization features are compiled in** (e.g., BSIM4 SIMD vs KLU JIT vs GPU dense-tail).

To keep the codebase minimal, future-proof, and strictly orthogonal across every CPU, heterogeneous SoC, multi-socket server, and GPU, the unified branch separates these into **three strictly independent layers**:

> **Core Invariants**:
> 1. **Layer 1 (`ARCH_<CORE_CODENAME>` & `ACCEL_*`)** identifies **only CPU core microarchitectures and accelerator ISAs** — **never SoC/product marketing names** (no `ARCH_APPLE_M1`, `ARCH_APPLE_M5`, or `ARCH_N1X`) and never forces an optimization ON. Two cores share the same `ARCH_*` flag unless they differ in **ISA** or exhibit a **major SIMD/pipeline performance difference** requiring distinct kernel codegen.
> 2. **Layer 2 (`PLAT_*` + `OptPlatformTopology`)** composes Layer 1 cores into **clusters (CCDs/DSUs), shared caches (L2/L3/SLC), memory channels, and standard NUMA descriptors (`hwloc` + ACPI `PPTT`/`SRAT`/`SLIT`/`HMAT` + `NPSx`)**. It governs core counts, cluster clamps, scheduling, and NUMA placement — **never** ISA intrinsics.
> 3. **Layer 3 (`NGSPICE_OPT_*`)** toggles **platform-agnostic optimization features**. Every hardware-specialized kernel is gated strictly by **`NGSPICE_OPT_<FEATURE> && ARCH_<CAP>`** (or `ACCEL_<CAP>`), so `NGSPICE_OPT_SIMD=0` compiles 100% scalar on **every** core and platform.

---

#### 3.3.1 Layer 1 — Core Microarchitecture & Accelerator ISA (`ARCH_<CORE_CODENAME>` & `ACCEL_*`)

Selected via `--with-arch=<core1>[,<core2>...]` (or automatically derived from Layer 2 `--with-platform=<plat>` / `auto`), plus orthogonal accelerator flags (`--enable-accel-sme2`, `--enable-accel-metal4`, `--enable-accel-cuda`):

| Flag (`opt_config.h`) | Core / ISA Codename | ISA & Key Microarchitectural Spec | Why Distinct? (ISA vs Major Perf Diff) |
|---|---|---|---|
| **`ARCH_ZEN4`** | AMD Zen 4 (**Persephone**; compact Zen 4c **Dionysus**) | x86-64 AVX-512F/DQ/BW/VL via **double-pumped 256-bit** FPU; 32 KiB L1i / 32 KiB L1d, 1 MiB L2 | Baseline AMD AVX-512 core (`znver4`) |
| **`ARCH_ZEN5`** | AMD Zen 5 (**Nirvana**; compact Zen 5c **Prometheus**) | x86-64 AVX-512F/DQ/BW/VL via **native full-width 512-bit** FPU; 32 KiB L1i / **48 KiB L1d**, 1 MiB L2 | **Major perf diff** vs Persephone: 2× native 512b FP64 throughput + 1.5× L1d (`znver5`) |
| **`ARCH_X86_AVX512`** | Generic x86-64 AVX-512 (e.g., Intel Golden Cove / Granite Rapids) | x86-64 AVX-512F/DQ/BW/VL (generic `-mavx512f`) | Generic ISA class when non-AMD or cross-building |
| **`ARCH_X86_AVX2`** | Generic x86-64 AVX2/FMA3 (e.g., Intel **Broadwell**, Skylake, Zen 2/3) | x86-64 AVX2 + FMA3, **no AVX-512** (supports Tier-A AVX2 KLU JIT) | **ISA diff**: lacks AVX-512F |
| **`ARCH_CORTEX_X925`** | Arm Cortex-X925 (**Blackhawk**, MIDR `0x410FD85`) | ARMv9.2-A + NEON + SVE/SVE2 128b (`FEXPA`), **6×128-bit** unified FP/ASIMD pipes; 64K L1i/64K L1d, 2 MiB L2 | **Major perf diff**: 6×128b pipeline saturates 9-stage fissioned `BSIM4Soa24` & 6×128b JIT |
| **`ARCH_CORTEX_A725`** | Arm Cortex-A725 (**Chaberton**, MIDR `0x410FD87`) | Identical ARMv9.2-A + SVE/SVE2 128b (`FEXPA`), **2×128-bit** FP/ASIMD pipes; 64K L1i/64K L1d, 512 KiB L2 | **Major perf diff** vs Blackhawk: 3× narrower SIMD → `BSIM4Soa24` spills; 2×128b NEON wins |
| **`ARCH_ARM64_SVE2`** | Generic Server ARMv9 SVE2 (e.g., Neoverse V2 **Demeter** / V3 **Poseidon**) | ARMv9-A + NEON + SVE2 128b (`FEXPA`), **4×128-bit** FP/ASIMD pipes; 64K L1, 1–2 MiB L2 | **Perf/ISA class** for homogeneous many-core ARMv9 servers (4×128b + SVE `FEXPA`) |
| **`ARCH_ARM64_NEON`** | Generic Baseline AArch64 NEON (ARMv8.0–8.4) | ARMv8-A + 128b NEON, **no SVE/SME2**; safe 2-wide default | **ISA diff**: lacks SVE `FEXPA` and SME2 |
| **`ARCH_APPLE_FIRESTORM`** | Apple **Firestorm** P-core *(covers ISA-equivalent M2 **Avalanche** & M3 **Everest** P-cores)* | ARMv8.5/8.6-A + **4×128-bit** NEON, **no SME2**; 192K L1i / 128K L1d | **ISA diff** vs Super: pre-ARMv9.2 (no SME2); M1/M2/M3 P-cores share identical NEON ISA & 4w pipeline |
| **`ARCH_APPLE_ICESTORM`** | Apple **Icestorm** E-core *(covers M2 **Blizzard** & M3 **Sawtooth** E-cores)* | ARMv8.5/8.6-A + **2×128-bit** NEON, **no SME2**; 128K L1i / 64K L1d | **Major perf diff** vs Firestorm: 2× narrower SIMD & lower throughput tier |
| **`ARCH_APPLE_SUPER`** | Apple **Super Core** *(ARMv9.2-A flagship wide core: M4 P-core, M5/M6 Super core)* | ARMv9.2-A + **4×128-bit** NEON + **SME2**; 192K L1i / 128K L1d (up to 4.8 GHz, +1.5 MiB priv L2 on M6) | **ISA diff** vs Firestorm (adds ARMv9.2 + SME2); top QoS/ST-throughput tier |
| **`ARCH_APPLE_PERFORMANCE`** | Apple **Performance Core** *(M6 middle-tier core, ~½ Super area)* | ARMv9.2-A + NEON + **SME2**; shares cluster L2 with Super cores | **Major perf/tier diff** vs Super: middle throughput tier (QoS tier 1) |
| **`ARCH_APPLE_EFFICIENCY`** | Apple **Efficiency Core** *(ARMv9.2-A E-core: M4/M5/M6 E-core)* | ARMv9.2-A + 2×128-bit NEON; 128K L1i / 64K L1d | **Major perf/tier diff**: background/low-power tier (excluded from barrier-heavy SpTRSV/IR) |
| **`ARCH_PORTABLE`** | Portable ISO C99 Scalar | No ISA assumptions (RISC-V, legacy x86, strict cross-compile) | Portable scalar baseline |

**Orthogonal Accelerator ISAs (`ACCEL_*`)** — completely decoupled from CPU core `ARCH_*`:

| Flag (`opt_config.h`) | `./configure` Toggle | Accelerator ISA / Execution Engine | Composability |
|---|---|---|---|
| **`ACCEL_APPLE_SME2`** | `--enable-accel-sme2` *(auto on `ARCH_APPLE_SUPER` / `PERFORMANCE`)* | ARMv9.2-A SME2 FMOPA streaming matrix tile engine (`__ARM_FEATURE_SME2 && __ARM_FEATURE_LOCALLY_STREAMING`) | Independent toggle (can be `0` even on M4/M5/M6) |
| **`ACCEL_APPLE_METAL4`** | `--enable-accel-metal4` *(auto on macOS ARM64; runtime `dlopen` check)* | Apple Metal 4 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d` Ozaki-II FP64 on UMA) | **Decoupled from `ACCEL_APPLE_SME2`**; works standalone or composed |
| **`ACCEL_CUDA_SM`** | `--enable-accel-cuda` (`--with-cuda=DIR`, `--with-cuda-arch=sm_XX`) | NVIDIA CUDA Streaming Multiprocessors (cuBLAS FP32+IR / Ozaki FP64 / Native FP64) | Composable with **any** host CPU (`ARCH_ZEN4/5`, `ARCH_CORTEX_X925`, `ARCH_ARM64_SVE2`, `ARCH_X86_*`) |

**Derived Layer-1 Capability Macros** (computed automatically in `opt_config.h` with compiler ISA safety clamps):

```c
/* Derived CPU SIMD & Microarchitecture Capabilities (never name a SoC!) */
#define ARCH_X86_ANY_AVX512     (ARCH_ZEN4 || ARCH_ZEN5 || ARCH_X86_AVX512)
#define ARCH_APPLE_LARGE_ANY    (ARCH_APPLE_FIRESTORM || ARCH_APPLE_SUPER || ARCH_APPLE_PERFORMANCE)
#define ARCH_APPLE_ANY          (ARCH_APPLE_LARGE_ANY || ARCH_APPLE_ICESTORM || ARCH_APPLE_EFFICIENCY)
#define ARCH_ARM64_ANY          (ARCH_CORTEX_X925 || ARCH_CORTEX_A725 || ARCH_ARM64_SVE2 || ARCH_ARM64_NEON || ARCH_APPLE_ANY)

#define ARCH_HAS_AVX512         (ARCH_X86_ANY_AVX512 && defined(__AVX512F__) && defined(__GNUC__))
#define ARCH_HAS_NATIVE_512B    (ARCH_HAS_AVX512 && ARCH_ZEN5)
#define ARCH_HAS_AVX2           ((ARCH_X86_ANY_AVX512 || ARCH_X86_AVX2) && defined(__AVX2__))
#define ARCH_HAS_NEON           (ARCH_ARM64_ANY && defined(__aarch64__) && defined(__ARM_NEON))
#define ARCH_HAS_6X128_PIPES    (ARCH_HAS_NEON && ARCH_CORTEX_X925)
#define ARCH_HAS_4X128_PIPES    (ARCH_HAS_NEON && (ARCH_APPLE_LARGE_ANY || ARCH_ARM64_SVE2))
#define ARCH_HAS_2X128_PIPES    (ARCH_HAS_NEON && (ARCH_CORTEX_A725 || ARCH_APPLE_ICESTORM || ARCH_APPLE_EFFICIENCY || ARCH_ARM64_NEON))
#define ARCH_HAS_SVE_FEXPA      (ARCH_HAS_NEON && (ARCH_CORTEX_X925 || ARCH_CORTEX_A725 || ARCH_ARM64_SVE2) && defined(__ARM_FEATURE_SVE))

/* Derived Accelerator Capabilities */
#define ACCEL_HAS_SME2          (ACCEL_APPLE_SME2 && defined(__APPLE__) && defined(__ARM_FEATURE_SME2) && defined(__ARM_FEATURE_LOCALLY_STREAMING))
#define ACCEL_HAS_METAL4        (ACCEL_APPLE_METAL4 && defined(__APPLE__) && defined(__aarch64__))
#define ACCEL_HAS_CUDA          (ACCEL_CUDA_SM)

/* Multi-core-class binary predicate (true when >= 2 distinct core microarchitectures are compiled in) */
#define ARCH_IS_MULTI_CORE_CLASS \
    (((ARCH_CORTEX_X925) + (ARCH_CORTEX_A725) + (ARCH_APPLE_FIRESTORM) + (ARCH_APPLE_ICESTORM) + \
      (ARCH_APPLE_SUPER) + (ARCH_APPLE_PERFORMANCE) + (ARCH_APPLE_EFFICIENCY)) > 1)
#define ARCH_OS_APPLE           (defined(__APPLE__))
#define ARCH_OS_LINUX           (defined(__linux__))
```

---

#### 3.3.2 Layer 2 — Hierarchical Platform, Cluster & Standard `hwloc`/ACPI/`NPSx` Topology (`PLAT_*`)

Instead of encoding core counts or SoC product names into `ARCH_*`, **Layer 2** defines how Layer 1 cores assemble into **clusters/dies (CCDs/DSUs), cache hierarchies, memory controllers, and NUMA domains** using three aligned industry standards:

1. **`hwloc` (Portable Hardware Locality) Object Tree & `cpukinds` Standard**:
   - Canonical containment tree: `Machine → Package → NUMANode(mem, channels) → Group(CCD/DSU) → L3Cache(bytes) → L2Cache(bytes) → Core(ARCH_*) → PU(smt)`.
   - Homogeneous platforms serialize directly to standard **`hwloc` synthetic topology strings** (`hwloc_topology_set_synthetic()`), while asymmetric/heterogeneous platforms (asymmetric L3 on N1X; 2-tier/3-tier cores + shared cluster L2 on Apple Silicon) use **`hwloc` v2.4+ XML + `cpukinds`** (`hwloc_cpukinds_register()`, mapping each core set to its `ARCH_*` ID, frequency/efficiency rank, and cache domain).
2. **ACPI Firmware Topology Tables (`PPTT`, `SRAT`, `SLIT`, `HMAT`)** *(and macOS `sysctl hw.perflevel*` / DeviceTree)*:
   - **`PPTT`** (Processor Properties Topology Table): authoritative Package → Die/Cluster → Core → L1i/L1d/L2/L3 cache sharing tree (Linux `/sys/devices/system/cpu/cpu*/cache/index*`).
   - **`SRAT`** (System Resource Affinity Table): processor-to-NUMA-domain and DRAM-range affinity (`/sys/devices/system/node/node*`).
   - **`SLIT`** (System Locality Information Table): inter-NUMA distance matrix (e.g., `10` local, `12` intra-socket NPS2/4, `32` cross-socket).
   - **`HMAT`** (Heterogeneous Memory Attribute Table): memory channel bandwidth/latency attributes (DDR5 RDIMM vs LPDDR5X UMA).
3. **AMD / Server `NPSx(nodes, cores_per_node, mem_channels_per_node)` NUMA Notation**:
   - Compact, exact parameterization of socket-level NUMA partitioning: **`NPS1(1, C, M)`**, **`NPS2(2, C/2, M/2)`**, **`NPS4(4, C/4, M/4)`**, where a dual-socket server scales cleanly as `2 × NPSx(...)`.

##### Compositional Cluster Building Blocks (CCDs / DSUs / Core Complexes)

| Cluster Token | Composition (Layer 1 Cores) | SMT | L1i / L1d (per core) | L2 Cache | Shared Cluster L3 / LLC | Notes |
|---|---|---:|---|---|---|---|
| **`CLUSTER_DURANGO`** | `8 × ARCH_ZEN4` (*Persephone*) | 2 | 32 KiB / 32 KiB | 1 MiB priv/core | **32 MiB** shared L3 | AMD Zen 4 CCD (Dragon Range / Genoa) |
| **`CLUSTER_DURANGO_X3D`** | `8 × ARCH_ZEN4` (*Persephone*) | 2 | 32 KiB / 32 KiB | 1 MiB priv/core | **96 MiB** shared L3 (32M + 64M V-Cache) | AMD Zen 4 3D V-Cache CCD (Genoa-X) |
| **`CLUSTER_ELDORA`** | `8 × ARCH_ZEN5` (*Nirvana*) | 2 | 32 KiB / **48 KiB** | 1 MiB priv/core | **32 MiB** shared L3 | AMD Zen 5 CCD (Fire Range / Turin) |
| **`CLUSTER_HALF_N1X_C0`** | `5 × ARCH_CORTEX_X925` + `5 × ARCH_CORTEX_A725` | 1 | 64 KiB / 64 KiB | 2 MiB (X925) / 512 KiB (A725) | **8 MiB** shared DSU L3 | NVIDIA N1X Cluster 0 (`cpu0–9`: 5×A725 + 5×X925) |
| **`CLUSTER_HALF_N1X_C1`** | `5 × ARCH_CORTEX_X925` + `5 × ARCH_CORTEX_A725` | 1 | 64 KiB / 64 KiB | 2 MiB (X925) / 512 KiB (A725) | **16 MiB** shared DSU L3 | NVIDIA N1X Cluster 1 (`cpu10–19`: preferred 1-cluster L3!) |
| **`CLUSTER_APPLE_M1_P`** | `4 × ARCH_APPLE_FIRESTORM` | 1 | 192 KiB / 128 KiB | **12 MiB** shared L2 | *(8 MiB SoC SLC)* | Apple M1 P-cluster |
| **`CLUSTER_APPLE_M1_E`** | `4 × ARCH_APPLE_ICESTORM` | 1 | 128 KiB / 64 KiB | **4 MiB** shared L2 | *(8 MiB SoC SLC)* | Apple M1 E-cluster |
| **`CLUSTER_APPLE_M6_SP`** | `2 × ARCH_APPLE_SUPER` + `4 × ARCH_APPLE_PERFORMANCE` | 1 | 192 KiB / 128 KiB | **20 MiB** shared L2 *(+1.5 MiB priv/Super)* | *(16 MiB SoC SLC)* | Apple M6 Super+Performance cluster (verified `Mac18,1`) |
| **`CLUSTER_APPLE_M6_E`** | `6 × ARCH_APPLE_EFFICIENCY` | 1 | 128 KiB / 64 KiB | **4 MiB** shared L2 | *(16 MiB SoC SLC)* | Apple M6 Efficiency cluster |
| **`CLUSTER_BROADWELL_6C`** | `6 × ARCH_X86_AVX2` (*Broadwell*) | 2 | 32 KiB / 32 KiB | 256 KiB priv/core | **15 MiB** shared L3 | Intel Xeon E5-1650 v4 ring |
| **`CLUSTER_GRACE_72C`** | `72 × ARCH_ARM64_SVE2` (*Neoverse V2*) | 1 | 64 KiB / 64 KiB | 1 MiB priv/core | **114 MiB** mesh L3 | Homogeneous ARMv9 server reference |

##### Verified Platform Topology Catalog (All Benchmarked & Target Systems)

Every machine present in `ngspice-bench/results/*.json` (plus ARM64 server reference) maps cleanly into one compositional table:

| Platform Token (`--with-platform=`) | Compositional Definition | Total Cores (P/L) | Supported `NPSx(nodes, cores, ch)` Modes | Cache Hierarchy (Total LLC / Cluster) | Memory Subsystem & Accelerators | Standard `hwloc` Representation (Synthetic / `cpukinds`) |
|---|---|---|---|---|---|---|
| **`PLAT_EPYC_9B45`** (`epyc-9b45`) | **`16 × CLUSTER_ELDORA`** (`128 × ARCH_ZEN5`) | 128c / 256t | **`NPS1(1, 128, 12)`**<br>**`NPS2(2, 64, 6)`**<br>**`NPS4(4, 32, 3)`** | **512 MiB** L3 (`16 × 32 MiB`), 128 MiB L2, 48K L1d | 12-ch DDR5 RDIMM (~576 GB/s); optional `ACCEL_CUDA_SM` | NPS4: `Package:1 NUMANode:4 L3Cache:4(size=32MiB) L2Cache:8(size=1MiB) Core:1 PU:2`<br>*(2-socket GCE `2×EPYC_9B45`: `Package:2 ...`)* |
| **`PLAT_EPYC_9684X`** (`epyc-9684x`) | **`12 × CLUSTER_DURANGO_X3D`** (`96 × ARCH_ZEN4`) | 96c / 192t | **`NPS1(1, 96, 12)`**<br>**`NPS2(2, 48, 6)`**<br>**`NPS4(4, 24, 3)`** | **1,152 MiB** L3 (`12 × 96 MiB` 3D V-Cache), 96 MiB L2, 32K L1d | 12-ch DDR5-4800 ECC (~460.8 GB/s) | NPS4: `Package:1 NUMANode:4 L3Cache:3(size=96MiB) L2Cache:8(size=1MiB) Core:1 PU:2` |
| **`PLAT_RYZEN_9955HX`** (`ryzen-9955hx`) | **`2 × CLUSTER_ELDORA`** (`16 × ARCH_ZEN5`) | 16c / 32t | **`NPS1(1, 16, 2)`** | **64 MiB** L3 (`2 × 32 MiB`), 16 MiB L2, 48K L1d | 2-ch DDR5 SO-DIMM | `Package:1 NUMANode:1 L3Cache:2(size=32MiB) L2Cache:8(size=1MiB) Core:1 PU:2` |
| **`PLAT_RYZEN_7940HX`** (`ryzen-7940hx`) | **`2 × CLUSTER_DURANGO`** (`16 × ARCH_ZEN4`) | 16c / 32t | **`NPS1(1, 16, 2)`** | **64 MiB** L3 (`2 × 32 MiB`), 16 MiB L2, 32K L1d | 2-ch DDR5-4800 SO-DIMM | `Package:1 NUMANode:1 L3Cache:2(size=32MiB) L2Cache:8(size=1MiB) Core:1 PU:2` |
| **`PLAT_XEON_E5_1650V4`** (`xeon-broadwell`) | **`1 × CLUSTER_BROADWELL_6C`** (`6 × ARCH_X86_AVX2`) | 6c / 12t | **`NPS1(1, 6, 4)`** | **15 MiB** L3, 1.5 MiB L2, 32K L1d | 4-ch DDR4 ECC | `Package:1 NUMANode:1 L3Cache:1(size=15MiB) L2Cache:6(size=256KiB) Core:1 PU:2` |
| **`PLAT_N1X`** (`n1x`) | **`2 × HALF_N1X`** (`HALF_N1X_C0 + HALF_N1X_C1`; `10 × X925 + 10 × A725`) | 20c / 20t | **`NPS1(1, 20, 8×32b UMA)`** | **24 MiB** asymmetric L3 (`8 MiB` C0 + `16 MiB` C1), 2M/512K L2, 64K L1d | 256-bit LPDDR5X UMA (~273–300 GB/s) + Blackwell `ACCEL_CUDA_SM` | `hwloc` XML + 2 `cpukinds` (`Blackhawk` eff=1, `Chaberton` eff=0) under asymmetric `L3Cache(8MiB)` + `L3Cache(16MiB)` |
| **`PLAT_APPLE_M1`** (`apple-m1`) | **`CLUSTER_APPLE_M1_P + CLUSTER_APPLE_M1_E`** (`4 × FIRESTORM + 4 × ICESTORM`) | 8c / 8t | **`NPS1(1, 8, 4×32b UMA)`** | **12 MiB** P-L2 + **4 MiB** E-L2 + **8 MiB** SLC | 128-bit LPDDR4X UMA (68.25 GB/s); no SME2/Metal 4 | `hwloc` XML + 2 `cpukinds` (`Firestorm` eff=1, `Icestorm` eff=0) under `L2Cache(12MiB)` + `L2Cache(4MiB)` |
| **`PLAT_APPLE_M6`** (`apple-m6`) | **`CLUSTER_APPLE_M6_SP + CLUSTER_APPLE_M6_E`** (`2 × SUPER + 4 × PERFORMANCE + 6 × EFFICIENCY`) | 12c / 12t | **`NPS1(1, 12, 4×32b UMA)`** | **20 MiB** Super+P L2 (`+2×1.5M` Super priv) + **4 MiB** E-L2 + **16 MiB** SLC | LPDDR5X UMA (~170 GB/s) + `ACCEL_APPLE_SME2` + `ACCEL_APPLE_METAL4` | `hwloc` XML + 3 `cpukinds` (`Super` eff=2, `Performance` eff=1, `Efficiency` eff=0) under `L2Cache(20MiB)` + `L2Cache(4MiB)` |
| **`PLAT_GRACE_72C`** (`grace`) | **`1 × CLUSTER_GRACE_72C`** (`72 × ARCH_ARM64_SVE2`) | 72c / 72t | **`NPS1(1, 72, 16×32b)`** | **114 MiB** mesh L3, 72 MiB L2, 64K L1d | 512-bit LPDDR5X (~500 GB/s) + NVLink-C2C `ACCEL_CUDA_SM` | `Package:1 NUMANode:1 L3Cache:1(size=114MiB) L2Cache:72(size=1MiB) Core:1 PU:1` |

*(Apple M4/M5 base platforms follow the exact same compositional template: `4 × ARCH_APPLE_SUPER + 6 × ARCH_APPLE_EFFICIENCY` [16 MiB Super L2 + 4 MiB E-L2 + 8 MiB SLC], with M5 adding `ACCEL_APPLE_METAL4`.)*

##### Declarative C Topology Schema (`src/include/ngspice/opt_topology.h`)

```c
/* Layer 1 core enum (indexed directly by Layer 2 topology & runtime per-CPU dispatch) */
typedef enum {
    OPT_ARCH_PORTABLE = 0,
    OPT_ARCH_X86_AVX2, OPT_ARCH_X86_AVX512, OPT_ARCH_ZEN4, OPT_ARCH_ZEN5,
    OPT_ARCH_ARM64_NEON, OPT_ARCH_ARM64_SVE2, OPT_ARCH_CORTEX_A725, OPT_ARCH_CORTEX_X925,
    OPT_ARCH_APPLE_ICESTORM, OPT_ARCH_APPLE_FIRESTORM,
    OPT_ARCH_APPLE_EFFICIENCY, OPT_ARCH_APPLE_PERFORMANCE, OPT_ARCH_APPLE_SUPER
} OptCoreArchId;

typedef struct {
    OptCoreArchId arch_id;         /* Layer 1 core microarchitecture */
    int           count;           /* Physical cores of this class in this cluster */
    int           smt_ways;        /* Hardware threads per core (1 or 2) */
    int           perf_tier;       /* hwloc cpukind rank: 0=eff/little, 1=perf/big, 2=super */
    int           l1i_kib, l1d_kib, l2_priv_kib;
} OptCoreGroupDesc;

typedef struct {
    const char      *name;         /* "ELDORA", "DURANGO_X3D", "HALF_N1X_C1", "APPLE_M6_SP" */
    int              n_groups;
    OptCoreGroupDesc groups[3];    /* Up to 3 core tiers per cluster */
    int              l2_shared_kib;/* Shared cluster L2 (Apple: 12288 / 20480 KiB; 0 if priv) */
    int              l3_shared_kib;/* Shared cluster L3 (32768 / 98304 / 8192 / 16384 KiB) */
} OptClusterDesc;

typedef struct {
    int nps_mode;                  /* 1, 2, or 4 (NPS1 / NPS2 / NPS4) */
    int numa_nodes;                /* NUMA domains per socket */
    int cores_per_node;            /* Physical cores per NUMA domain */
    int mem_channels_per_node;     /* Memory channels (or 32-bit UMA sub-channels) per domain */
    int is_uma;                    /* 1 on Apple Silicon / N1X unified memory */
} OptNumaDesc;

typedef struct {
    const char     *platform_name; /* "EPYC_9B45", "N1X", "APPLE_M6", "RUNTIME_PROBED" */
    int             sockets;
    int             n_clusters_per_socket;
    OptClusterDesc  clusters[32];  /* Composed CCDs/DSUs/core complexes */
    int             slc_kib;       /* System-Level Cache (Apple SLC, 0 on x86/N1X) */
    OptNumaDesc     active_numa;   /* Active BIOS/OS NPSx(nodes, cores_per_node, channels) */
    int             is_hybrid;     /* 1 iff >= 2 distinct perf_tiers exist */
    int             primary_llc_big_cores; /* Largest single-LLC big/perf core count */
    OptCoreArchId   cpu_arch[512]; /* Per-OS-CPU runtime core microarch (for hybrid dispatch) */
} OptPlatformTopology;

/* Compositional compile-time definitions (selected via --with-platform=...) */
#define CLUSTER_ELDORA        { "ELDORA", 1, {{ OPT_ARCH_ZEN5, 8, 2, 1, 32, 48, 1024 }}, 0, 32768 }
#define CLUSTER_DURANGO_X3D   { "DURANGO_X3D", 1, {{ OPT_ARCH_ZEN4, 8, 2, 1, 32, 32, 1024 }}, 0, 98304 }
#define CLUSTER_HALF_N1X(nm, l3kb) \
    { (nm), 2, { { OPT_ARCH_CORTEX_X925, 5, 1, 1, 64, 64, 2048 }, \
                 { OPT_ARCH_CORTEX_A725, 5, 1, 0, 64, 64,  512 } }, 0, (l3kb) }
/* EPYC_9B45 = 16x ELDORA, NPS1(1,128,12) | NPS2(2,64,6) | NPS4(4,32,3)
 * N1X       = CLUSTER_HALF_N1X("HALF_N1X_C0", 8192) + CLUSTER_HALF_N1X("HALF_N1X_C1", 16384)
 * APPLE_M6  = { 2x SUPER + 4x PERFORMANCE, L2=20480K } + { 6x EFFICIENCY, L2=4096K }, SLC=16384K */
```

##### How Layer 2 Replaces Every Hardcoded Platform Hack at Runtime

1. **Build-Time Derivation**: `--with-platform=n1x` automatically activates `ARCH_CORTEX_X925=1, ARCH_CORTEX_A725=1` (and optional `ACCEL_CUDA_SM`) and embeds `PLAT_N1X` as the static fallback descriptor. `--with-platform=epyc-9b45` activates `ARCH_ZEN5=1` and embeds `16 × ELDORA` (`NPS1/2/4`). `--with-platform=apple-m6` activates `ARCH_APPLE_SUPER=1, ARCH_APPLE_PERFORMANCE=1, ARCH_APPLE_EFFICIENCY=1, ACCEL_APPLE_SME2=1, ACCEL_APPLE_METAL4=1`.
2. **Runtime Auto-Discovery Override (`ngspice_topo_init()`)**: At startup, `ngspice_topo_init()` queries (in order) optional `libhwloc` (`hwloc_topology_load` + `hwloc_cpukinds`), Linux ACPI/sysfs (`/sys/devices/system/node/node*`, `cache/index*/shared_cpu_list`, `cpu_capacity`, `regs/identification/midr_el1`), or macOS `sysctlbyname("hw.nperflevels", "hw.perflevel{0,1,2}.physicalcpu", "hw.l2cachesize")`, intersected with the live `sched_getaffinity()` / cgroup mask. This detects live BIOS **NPS1 vs NPS2 vs NPS4** and exact per-CPU `cpu_arch[]` with zero rebuilds!
3. **Zero Hardcoded Magic Numbers in Solvers**:
   ```c
   const OptPlatformTopology *topo = ngspice_get_topo();
   /* SpTRSV / IR / Chord 1-LLC clamp: 5 on N1X C1 (16MiB L3), 8 on ELDORA/DURANGO,
    * 6 on Apple M6 (2 Super + 4 Perf sharing 20MiB L2), 72 on Grace — ZERO #ifdef hacks! */
   int sptrsv_threads = MIN(omp_max_t, topo->primary_llc_big_cores);
   /* Hybrid load-balancing: guided on big.LITTLE / 3-tier Apple, static on homogeneous */
   omp_sched_t sched = topo->is_hybrid ? omp_sched_guided : omp_sched_static;
   /* NUMA-aligned Domain Decomposition: align Hub-CCC V9 subdomains to active NPSx nodes */
   int dd_numa_domains = topo->active_numa.numa_nodes; /* 1 (NPS1), 2 (NPS2), 4 (NPS4), 8 (2S-NPS4) */
   ```

---

#### 3.3.3 Layer 3 — Pure Platform-Agnostic Feature Flags (`NGSPICE_OPT_*`) & Boolean Dispatch

Every feature flag is `0` or `1` via `--enable-opt-<feature>` / `--disable-opt-<feature>` (defaulting from `--enable-opt-general=yes|no` unless explicitly overridden). **Zero CPU, SoC, or GPU names appear in Layer 3**:

| Feature Flag (`opt_config.h`) | `./configure` Toggle | Default | What It Controls (Platform-Agnostic) |
|---|---|---|---|
| `NGSPICE_OPT_GENERAL` | `--enable-opt-general` | `yes` | Master portable optimization baseline (fast parser, pre-baked devices, lazy KLU refactor) |
| **`NGSPICE_OPT_SIMD`** | `--enable-opt-simd` | `yes` | Master SIMD toggle across BSIM4, AC, KLU, DD, NI. **`=0` compiles 100% scalar on EVERY `ARCH_*` / `PLAT_*`!** |
| `NGSPICE_OPT_BSIM4_LUT` | `--enable-opt-bsim4-lut` | tracks `EXP_FAST` | 2D Bicubic Hermite Digital LUT surrogate (dispatch chooses AVX-512 vs ARM64 LUT via Layer 1 `ARCH_*`) |
| `NGSPICE_OPT_BSIM4_FP32` | `--enable-opt-bsim4-fp32` | tracks `EXP_FAST` | FP32 RHS-only BSIM4 evaluator (dispatch chooses AVX-512 8w vs ARM64 24w/4w via Layer 1 `ARCH_*`) |
| `NGSPICE_OPT_BSIM4_MRLATENT` | `--enable-opt-bsim4-mrlatent` | tracks `GENERAL` | Multi-rate BSIM4 latent freeze & Step0 delta-stamp |
| `NGSPICE_OPT_BSIM4_OMP_GATHER` | `--enable-opt-bsim4-omp-gather` | tracks `GENERAL` | BSIM4 OpenMP gather stamping mode (`b4v{5,6}_omp_gather.h`) |
| `NGSPICE_OPT_FAST_DEVICES` | `--enable-opt-fast-devices` | tracks `GENERAL` | Pre-baked RES, flat/deferred CAP, fast ASRC/DIO/VSRC/ISRC/VCVS, unified `CKTload` |
| `NGSPICE_OPT_AC_BATCH` | `--enable-opt-ac-batch` | tracks `GENERAL` (req `KLU`) | Batched multi-frequency AC (`ac_v8d`, SIMD dispatched by `NGSPICE_OPT_SIMD && ARCH_*`) |
| `NGSPICE_OPT_FAST_TRAN` | `--enable-opt-fast-tran` | tracks `GENERAL` | LTI-BDF2, TA-Pred/ZR-Ctrl, active-node `CKTtrunc`, Chord/Shamanskii, binary checkpointing |
| `NGSPICE_OPT_SPARSE_FLAT` | `--enable-opt-sparse-flat` | tracks `GENERAL` | Flat contiguous-CSC Sparse 1.3 (`spFactor`/`spSolve`/`spClear`) |
| `NGSPICE_OPT_KLU_PAR` | `--enable-opt-klu-par` | tracks `GENERAL` (req `KLU && USE_OMP`) | 3-tier parallel `KLU_refactor`, Wave 3/3B, `klu_sptrsv`, 64-band IR/Chord |
| `NGSPICE_OPT_KLU_JIT` | `--enable-opt-klu-jit` | `auto` (req `KLU`) | Two-tier KLU runtime JIT (Tier-A) + Flat-CSC/CSR (Tier-B) + Linear-First AMD + FP32-IR |
| `NGSPICE_OPT_KLU_DD` | `--enable-opt-klu-dd` | tracks `GENERAL` (req `KLU && USE_OMP`) | N-Way Schur Domain Decomposition & Hub-CCC V8/V9 GMRES |
| `NGSPICE_OPT_KLU_DENSE_TAIL` | `--enable-opt-klu-dense-tail` | tracks `KLU_PAR` | Dense-tail trailing Schur-complement host orchestrator & `KLUDenseTailOps` (e.g., SME2 / GPU) |
| `NGSPICE_OPT_KLU_GPU_OFFLOAD` | `--enable-opt-klu-gpu-offload` | `auto` (req `KLU_DENSE_TAIL`) | Enables GPU backend dispatch (`ACCEL_CUDA_SM` or `ACCEL_APPLE_METAL4`) inside `KLUDenseTailOps` |
| `NGSPICE_OPT_PVT_VM` | `--enable-opt-pvt-vm` | tracks `GENERAL` | Compiled-circuit 2048-LRU stash, probe-only output, warm DCOP |
| `NGSPICE_OPT_PAR_FOREACH` | `--enable-opt-par-foreach` | `auto` (POSIX + `USE_OMP`) | Fork-parallel PVT `foreach` (`control_par_foreach.h`) |
| `NGSPICE_OPT_PARAREAL` | `--enable-opt-parareal` | `auto` (POSIX + `USE_OMP`) | Fork-Parareal time-parallel transient (`dctran_parareal.h`) |
| `NGSPICE_OPT_MNA_COMPILER` | `--enable-opt-mna-compiler` | tracks `EXP_FAST` | Pre-execution RC/SPEF contraction (`mna_compiler.{c,h}`) |
| `NGSPICE_OPT_MSD_LIBERTY` | `--enable-opt-msd-liberty` | tracks `EXP_FAST` (req `XSPICE`) | Liberty std-cell-to-XSPICE digital partitioner (`ms_dig_part.{c,h}`) |
| `NGSPICE_OPT_EXP_FAST` | `--enable-opt-exp-fast` | tracks `GENERAL` | Master gate for `.option exp_fast`, `COMPFAST`, relaxed digital tol, coarse AC |
| `NGSPICE_OPT_TOPOLOGY_AFFINITY` | `--enable-opt-topology-affinity` | tracks `GENERAL` | Runtime `OptPlatformTopology` probe (`hwloc`/ACPI/sysfs/`sysctl`), CCD rebind, affinity heal, macOS QoS, `ngspice_cpu_relax` |
| `NGSPICE_OPT_SPECTRE` | `--enable-opt-spectre` | `yes` | Native Spectre `.scs` parser & OSDI compatibility (`inp_spectre.{c,h}`) |
| `NGSPICE_OPT_NGLIB_CACHE` | `--enable-opt-nglib-cache` | `auto` (`!_WIN32`) | `--precompile` / `.uselib` binary PDK cache (`nglib_cache.h`) |

*Backward-compatibility mapping*: Legacy `--enable-opt-zen4` → `--with-arch=zen4 --enable-opt-simd`; `--enable-opt-apple` → `--with-arch=apple-firestorm --enable-opt-simd`; `--enable-opt-apple-sme2` → `--enable-accel-sme2 --enable-opt-klu-dense-tail`; `--enable-opt-apple-m5`/`m6` → `--with-platform=apple-m5`/`apple-m6`; `--enable-opt-cuda` → `--enable-accel-cuda --enable-opt-klu-gpu-offload`.

##### Complete Boolean Dispatch Matrix (`NGSPICE_OPT_<FEATURE> && ARCH_<CAP> / ACCEL_<CAP>`)

| Subsystem / Kernel | Exact Compile-Time Boolean Expression | Selected Implementation Path | Fallback When Feature `=0` (on ANY `ARCH_*`) |
|---|---|---|---|
| **BSIM4 FP64 Evaluator** | `NGSPICE_OPT_SIMD && ARCH_HAS_AVX512` *(i.e. `ARCH_ZEN4 \|\| ARCH_ZEN5 \|\| ARCH_X86_AVX512`)* | 8-wide AVX-512 `bsim4_avx512_core.h` (`vrndscalepd`/`vscalefpd` exp/log; full-width 512b FPU on `ARCH_ZEN5`) | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 Evaluator** | `NGSPICE_OPT_SIMD && ARCH_HAS_6X128_PIPES` *(`ARCH_CORTEX_X925` Blackhawk)* | 9-stage fissioned 6×128b `BSIM4Soa24` (`bsim4_soa12_{arm64,stages}.h`) + `_sg` pooling + `ARCH_HAS_SVE_FEXPA` inline `FEXPA` | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 Evaluator** | `NGSPICE_OPT_SIMD && ARCH_HAS_4X128_PIPES` *(`ARCH_APPLE_FIRESTORM \|\| ARCH_APPLE_SUPER \|\| ARCH_APPLE_PERFORMANCE \|\| ARCH_ARM64_SVE2`)* | 4-wide (`2× float64x2_t`) NEON `bsim4_apple_core.h` (`B4A_W=4`) + optional `ARCH_HAS_SVE_FEXPA` (on `ARCH_ARM64_SVE2`) | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 Evaluator** | `NGSPICE_OPT_SIMD && ARCH_HAS_2X128_PIPES` *(`ARCH_CORTEX_A725 \|\| ARCH_APPLE_ICESTORM \|\| ARCH_APPLE_EFFICIENCY \|\| ARCH_ARM64_NEON`)* | Low-footprint 2-wide (`1× float64x2_t`) NEON `bsim4_apple_core.h` (`B4A_W=2`) + optional `ARCH_HAS_SVE_FEXPA` (on `ARCH_CORTEX_A725`) | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP32 Surrogate** | `NGSPICE_OPT_BSIM4_FP32 && NGSPICE_OPT_SIMD && ARCH_HAS_AVX512` | 8-wide AVX-512 `bsim4_avx512_fp32.h` | Exact FP64 RHS-only / full load |
| **BSIM4 FP32 Surrogate** | `NGSPICE_OPT_BSIM4_FP32 && NGSPICE_OPT_SIMD && ARCH_HAS_NEON` | ARM64 `bsim4_arm64_fp32.h`: fissioned `B=24` (`6× float32x4_t`) on `ARCH_HAS_6X128_PIPES`, else 4-wide NEON tail | Exact FP64 RHS-only / full load |
| **BSIM4 Digital LUT** | `NGSPICE_OPT_BSIM4_LUT && NGSPICE_OPT_SIMD && ARCH_HAS_AVX512` | 8-wide AVX-512 `bsim4_lut_avx512.h` | Exact BSIM4 evaluator |
| **BSIM4 Digital LUT** | `NGSPICE_OPT_BSIM4_LUT && NGSPICE_OPT_SIMD && ARCH_HAS_NEON` | ARM64 `bsim4_lut_arm64.h`: chunk=12 6×128b on `ARCH_HAS_6X128_PIPES`, else 0-spill 1-wide | Exact BSIM4 evaluator |
| **Batched Multi-Freq AC** | `NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_SIMD && ARCH_HAS_AVX512` | 8-freq AVX-512 `ac_v8d` (`acan.c`) | Scalar batched / stock AC |
| **Batched Multi-Freq AC** | `NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_SIMD && ARCH_HAS_NEON` | 4×2-freq NEON `ac_v8d` (`acan.c`) | Scalar batched / stock AC |
| **KLU Runtime JIT (Tier-A)** | `NGSPICE_OPT_KLU_JIT && ARCH_HAS_AVX2` *(x86-64: `ARCH_ZEN4/5 \|\| ARCH_X86_*`)* | x86-64 VEX AVX2/FMA3 runtime code emitter (`klu_jit_x64.c`) | Standard `KLU_refactor` / `KLU_solve` |
| **KLU Runtime JIT (Tier-A)** | `NGSPICE_OPT_KLU_JIT && ARCH_HAS_NEON` *(Linux `mmap` or macOS `MAP_JIT`)* | AArch64 `klu_jit_arm64_emit.h`: 6×/4×/2×/1× `LDP+FMLS+STP` + 6-acc Belady SpTRSV (6×128b on `ARCH_CORTEX_X925`, 4×/2× on Apple/A725) | Standard `KLU_refactor` / `KLU_solve` |
| **KLU Flat-LU (Tier-B)** | `NGSPICE_OPT_KLU_JIT && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | AVX-512 Tier-B Flat-CSC/CSR vs 6×128b/4×128b NEON Tier-B (`flat_scatter`/`valcut`/`flat_dot`) | Portable scalar Flat-CSC/CSR (if `OPT_SIMD=0`) |
| **KLU Refactor & SpTRSV SIMD** | `NGSPICE_OPT_KLU_PAR && NGSPICE_OPT_SIMD && (ARCH_HAS_6X128_PIPES \|\| ARCH_HAS_4X128_PIPES)` | 6×128b NEON scatter/L-scale & 0-`ins` 12-acc + `deg<12` fast-path vs 4×128b NEON `klu_csr_dot8` | 4× scalar unrolled parallel refactor & SpTRSV |
| **KLU Domain Decomp (DD)** | `NGSPICE_OPT_KLU_DD && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | AVX-512 vs NEON dense Schur + Hub-CCC V9 GMRES `dot`/`axpy` (`klu_dd.h`); subdomains sized via Layer 2 `topo->active_numa` | Scalar C99 Hub-CCC V9 GMRES |
| **KLU Dense-Tail CPU Matrix** | `NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2` | Apple SME2 FP64 FMOPA `svmops_za64_f64_m` (`klu_apple_sme2.h` via `KLUDenseTailOps`) | Wave 3B CPU sparse separator refactor |
| **KLU Dense-Tail GPU Offload** | `NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA` | NVIDIA CUDA `klu_cuda_dense_tail.{cu,h}` (`fp32`+IR / `ozaki` / `fp64` via `KLUDenseTailOps`) | CPU SME2 (if any) or Wave 3B CPU refactor |
| **KLU Dense-Tail GPU Offload** | `NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4` | Apple Metal 4 Ozaki-II FP64 (`klu_apple_metal.h`, standalone or composed with SME2 via `KLUDenseTailOps`) | CPU SME2 (if `ACCEL_HAS_SME2`) or Wave 3B CPU refactor |
| **`NIconvTest` SIMD** | `NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_6X128_PIPES \|\| ARCH_HAS_4X128_PIPES)` | 8-wide AVX-512 vs 6×128b NEON (+ `rflags_dig`) vs 2×128b NEON (`niconv.c`) | Scalar `NIconvTest` |
| **Topology / QoS / Spin-Wait** | `NGSPICE_OPT_TOPOLOGY_AFFINITY && (ARCH_OS_APPLE \|\| ARCH_OS_LINUX)` | `OptPlatformTopology` probe (`libhwloc` / ACPI+sysfs / macOS `sysctl` perflevels) + CCD/NUMA bind + affinity heal + macOS QoS/blocktime + adaptive `ngspice_cpu_relax` | Stock OpenMP default scheduling & generic `sched_yield` |

##### Single-Core-Class Static Builds vs Platform-Optimized Multi-Core-Class Binaries

1. **Single-Core-Class Static Build** (for pinned core benchmarking or minimal binary size):
   - `--with-arch=cortex-x925` → sets `ARCH_CORTEX_X925=1` alone; compiles ONLY the 6×128b `BSIM4Soa24` + SVE `FEXPA` kernel.
   - `--with-arch=cortex-a725` → sets `ARCH_CORTEX_A725=1` alone; compiles ONLY the low-footprint 2×128b NEON + SVE `FEXPA` kernel.
2. **Platform-Optimized Multi-Core-Class Build** (default `--with-platform=auto`, or explicit `--with-platform=n1x`, `--with-platform=apple-m6`, `--with-platform=epyc-9b45`):
   - Automatically enables the exact set of Layer 1 core flags present in that platform's `OptPlatformTopology` (e.g., `PLAT_N1X` enables `ARCH_CORTEX_X925=1 && ARCH_CORTEX_A725=1`; `PLAT_APPLE_M6` enables `ARCH_APPLE_SUPER=1 && ARCH_APPLE_PERFORMANCE=1 && ARCH_APPLE_EFFICIENCY=1` + `ACCEL_APPLE_SME2=1` + `ACCEL_APPLE_METAL4=1`), setting `ARCH_IS_MULTI_CORE_CLASS=1`.
   - At runtime, each OpenMP worker reads `topo->cpu_arch[sched_getcpu()]` (Linux) or its `hw.perflevel` QoS tier (macOS) to dispatch to its core's optimal SIMD path (`BSIM4Soa24` on Blackhawk vs 2×128b NEON on Chaberton) while `topo->primary_llc_big_cores` and `topo->is_hybrid` automatically govern SpTRSV thread clamping and `schedule(guided)` load balancing.
   - **Strict Scalar Invariant**: Setting `--disable-opt-simd` (`NGSPICE_OPT_SIMD=0`) on **ANY** `--with-arch=` or `--with-platform=` cleanly compiles out ALL SIMD headers and links a 100% portable scalar binary with zero warnings.

### 3.4 Four Supporting Decoupling Abstractions

#### Abstraction 1: `KLUDenseTailOps` Vtable & Shared Host Dense-Tail Orchestrator

Extract the ~70% duplicated dense-tail host bookkeeping (`KLUDenseTailHost`: `S`, `k_d`, `si_start`, `K_heavy`, `u_ext_len`, `j_c21_split`, `heavy_j_slot`, `D_delta`, `U12_heavy`, `dU_heavy`, `dl_list`, `du_h_dirty`, `du_c_dirty`, `dd_c_dirty`, `d_prev_valid`, `d_inc_streak`) into a single header `src/maths/KLU/klu_dense_tail_host.h` and expose one vtable hooked by `klu_refactor.c`:

```c
typedef struct KLUDenseTailOps {
    const char *name; /* "apple_sme2", "apple_metal", "apple_sme2_metal", "cuda" */
    void *(*build)(...);
    void  (*exec_omp)(void *ctx, int tid, ..., int *used_approx_out);
    void  (*invalidate)(void *ctx);
    void  (*resize_threads)(void *ctx, int req_threads);
    void  (*free)(void *ctx);
} KLUDenseTailOps;
```

- `klu_refactor.c` maintains ONE `KLUDenseTailHandle` (ops + opaque ctx) per separator schedule — zero `#ifdef KLU_HAVE_APPLE_SME2` vs `#ifdef KLU_HAVE_CUDA_DENSE_TAIL` collisions!
- Backend registration uses the exact Layer 1 × Layer 3 boolean product: `NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA`, `NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4`, and `NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2`.
- `klu_apple_metal.h` registers cleanly either standalone (`apple_metal`) or composed with SME2 (`apple_sme2_metal`).
- `opt/cuda` gets the same 1T entry gate (`max_t == 1 && n >= 100000`) as SME2/Metal for free, and sets `*used_approx_out = 1` when `fp32`/`ozaki` runs so Wave 3B 1-step FP64 IR automatically engages.

#### Abstraction 2: Unified Topology, Threading & Spin-Wait (`opt_topology.h` + `opt_omp.h` + `misc_time.c`)

Consolidate all Layer 2 topology discovery and platform threading primitives into `src/include/ngspice/opt_topology.h`, `src/include/ngspice/opt_omp.h`, and `src/misc/misc_time.c`:
- **One-time runtime topology probe (`ngspice_get_topo()` → `const OptPlatformTopology *`)**:
  - *Optional `libhwloc` (`--with-hwloc=auto`)*: reads canonical `Package → NUMANode → L3Cache → L2Cache → Core` + `hwloc_cpukinds` directly from OS ACPI (`PPTT`/`SRAT`/`SLIT`/`HMAT`) or macOS IOKit.
  - *Built-in Linux fallback (zero external deps)*: reads `/sys/devices/system/node/node*` (active NPS1/2/4 domains), `/sys/devices/system/cpu/cpu*/cache/index{1,2,3}/{size,shared_cpu_list}` (CCD/DSU L3 domains & asymmetric L3), `cpu_capacity`, and `regs/identification/midr_el1` / CPUID family (`0x19`=Zen 4, `0x1A`=Zen 5) → populates `cpu_arch[]`, `primary_llc_big_cores`, `active_numa`, and `is_hybrid`. Eliminates **all** hardcoded N1X `5t`/`10t` and Zen `8t` magic constants!
  - *Built-in macOS fallback*: queries `sysctlbyname("hw.nperflevels", "hw.perflevel{0,1,2}.physicalcpu", "hw.l2cachesize")` (handles M1–M5 2-tier and M6 3-tier Super+Performance+Efficiency), and moves `ngspice_apple_init_qos` outside `#ifdef USE_OMP`.
- **Direct (non-weak) `ngspice_heal_thread_affinity()`**: Moved out of `cktload.c` into `misc_time.c` (no-op inline when `!ARCH_OS_LINUX || !USE_OMP || !NGSPICE_OPT_TOPOLOGY_AFFINITY`).
- **Unified `ngspice_cpu_relax(cnt, mask)`**: x86 `pause`, ARM64 `isb` (adaptive mask `16383u` when big-core-only, `2047u` when heterogeneous E-cores active, `65535u` in clamped SpTRSV).
- **Portable ARM64 `cntvct_el0` timer**: Renamed `ngspice_arm64_wtime()` gated on `ARCH_ARM64_ANY && defined(__aarch64__)` (works identically on Linux ARM64 and macOS).

#### Abstraction 3: BSIM4 Accessor Decoupling (`bsim4_ckt_compat.h`)

Replace raw `ckt->CKTexpFast`, `ckt->CKTmrSubActive`, `ckt->CKTloadRhsOnly`, `ckt->CKTtaPredActive`, `g_exp_rail_*` reads in `bsim4_{avx512,apple}_glue.h` with thin inline accessors (`B4_CKT_EXP_FAST(ckt)`, `B4_CKT_LOAD_RHS_ONLY(ckt)`, `B4_RAIL_FLAGS(ckt)`, etc.) that fold to compile-time constant `0` / `NULL` when `NGSPICE_OPT_GENERAL=0` or `NGSPICE_OPT_EXP_FAST=0`. This guarantees `NGSPICE_OPT_SIMD=1` + `NGSPICE_OPT_GENERAL=0` compiles cleanly on every `ARCH_*` with zero overhead.

#### Abstraction 4: Centralized Runtime Config Registry (`src/misc/opt_runtime.{c,h}`)

Parse all ~149 `NGSPICE_*` env vars, CLI `--opt-profile`, and `.option opt_profile`/`exp_fast` **once** into a single `ngspice_opt_cfg_t` struct:
- Eliminates 149 scattered hot/warm-path `getenv()` calls.
- Enforces clean precedence: **`CLI / .option` > `explicit env var` > `profile preset` > `built-in default`**.
- Resolves all 7 legacy naming/polarity conflicts automatically (see Section 4.3).

---

## 4. User-Facing Flag Groups / Runtime Task Profiles

### 4.1 How Task Profiles Compose on Top of the 3 Layers

- **Build time** fixes the compiled-in capability envelope via **Layer 1 (`ARCH_*`/`ACCEL_*`) × Layer 2 (`PLAT_*`) × Layer 3 (`NGSPICE_OPT_*`)** (e.g., `./configure --with-platform=auto --enable-klu --enable-openmp --enable-xspice` derives host core microarchitectures, default topology, and all applicable fast paths; adding `--enable-accel-cuda` adds CUDA GPU offload).
- **Run time** probes the live `OptPlatformTopology` (active BIOS `NPSx`, cache clusters, cgroup mask, per-CPU `arch_id`) and selects the active **Task Profile** via any of three equivalent mechanisms (in decreasing precedence):
  1. **CLI flag**: `ngspice --opt-profile=<name> ...`
  2. **Netlist `.option`**: `.option opt_profile=<name>` (or `set opt_profile=<name>` in `.control`)
  3. **Environment variable**: `NGSPICE_OPT_PROFILE=<name>`
- If a profile requests a feature compiled out at build time (e.g., `sls-gpu` on a binary built without `ACCEL_CUDA_SM` or `ACCEL_APPLE_METAL4`, or `fast-1t` with `NGSPICE_OPT_EXP_FAST=0`), `opt_runtime.c` cleanly degrades to the highest compiled-in fallback and emits a one-line `[ngspice-opt]` diagnostic notice.
- Individual env vars (e.g., `NGSPICE_DD_METHOD=hub_ccc_v9`, `NGSPICE_CUDA_MODE=fp64`, `NGSPICE_NO_KLU_JIT=1`) always override the selected profile's defaults so power users and benchmark scripts retain full fine-grained control.

### 4.2 The 8 Task Profiles (Composing `ARCH_*`/`ACCEL_*` × `PLAT_*` × `NGSPICE_OPT_*` × Runtime Knobs)

| Profile ID | Target Workload Archetype | Recommended Build (`PLAT_*` / `ARCH_*` × `NGSPICE_OPT_*`) | Runtime Preset Mapping (Effective Knobs) | Accuracy Class | Expected Behavior / Benchmark Fit |
|---|---|---|---|---|---|
| **`strict`** *(alias: `std-ref`)* | Golden reference sign-off, regression baselines, bit-exact verification | Any `--with-platform=<host>` + `--enable-klu --enable-openmp` *(optionally `--disable-opt-exp-fast` or `--disable-opt-simd` for pure scalar binary)* | `exp_fast=0`, `KLU_JIT=0`, `KLU_FP32=0`, `KLU_INC=0`, `CHORD=0`, `DD=0`, `PARAREAL=0`, `MR_LATENT=0`, `MR_COMPFAST=0`, `BSIM4_FP32=0`, `BSIM4_LUT=0`, `STRICT_IEEE_DIV=1`, `SIMD_FP64=1` (override `NGSPICE_BSIM4_SIMD=0` for scalar bit-identity) | **Strict-Exact** (upstream golden baseline) | Bit-identical or `<= 1e-14` vs stock `ngspice-47`; zero heuristics |
| **`std-1t`** *(default for `OMP_NUM_THREADS=1`)* | Standard-accuracy single-thread analog/mixed-signal & small/medium VLSI | `--with-platform=auto` (or `--with-arch=zen5` / `cortex-x925` / `apple-super`) + `NGSPICE_OPT_SIMD=1`, `NGSPICE_OPT_KLU_JIT=1`, `NGSPICE_OPT_AC_BATCH=1` | `exp_fast=0`, `SIMD_FP64=1` (auto-dispatches AVX-512 / SoA-12+SVE / 4w NEON via Layer 1 `ARCH_*`), `KLU_JIT=1` (FP64 Tier-A & Tier-B), `KLU_LINFIRST=1`, `KLU_FP32=0`, `CHORD=1` (strict delta-form), `MR_LATENT=1` (strict tol), `MR_TRUNC=1`, `LTI_TRAN=1`, `FAST_AC=1` (exact `ac_v8d`), `DD=0`, `PARAREAL=0` | **Strict-Exact** | 100% golden PASS across all 12 standard circuits (`opa1k`, `pll`, `sar12`, `sdm16`, `ti12`, `riscv`) |
| **`fast-1t`** *(alias: `exp_fast`)* | Fast single-thread mixed-signal / digital-heavy exploration & design iteration | `--with-platform=auto` + `--enable-xspice` + `NGSPICE_OPT_EXP_FAST=1`, `NGSPICE_OPT_SIMD=1`, `NGSPICE_OPT_KLU_JIT=1`, `NGSPICE_OPT_MNA_COMPILER=1`, `NGSPICE_OPT_MSD_LIBERTY=1` | `exp_fast=1`, `MNA_COMPILER=1`, `MSD_LIBERTY=1` (if XSPICE), `BSIM4_FP32=1`, `BSIM4_LUT=1`, `KLU_JIT=1`, `KLU_FP32=1` (equilibrated FP32+FP64-IR), `EXP_DIG_RELTOL/VNTOL=on`, `COMPFAST=1`, `RAIL_CLAMP=1`, `FAST_AC=coarse`, `OSC/SAR/NOC=on` | **`exp_fast`** (`<= 1e-3` AC / bit-exact SAR & SDM / `<= 2%` PLL) | 3.5–4×+ speedup on mixed-signal & digital-heavy 1T workloads |
| **`pvt-batch`** | Many short corner / Monte Carlo / `.control foreach` runs (`opa1k_pvt16`, PDK sweeps) | `--with-platform=auto` + `NGSPICE_OPT_PVT_VM=1`, `NGSPICE_OPT_PAR_FOREACH=1`, `NGSPICE_OPT_NGLIB_CACHE=1` | Inherits `std-1t` (or `fast-1t` if `.option exp_fast=1`), plus `CIRC_STASH=1`, `PROBE_FAST=1`, `WARM_DCOP=1`, `PVT_PAR=1` (fork-parallel `foreach` across `OMP_NUM_THREADS` workers, inner 1T per corner), `--precompile`/`.uselib` active | **Strict-Exact** (or `exp_fast` if combined) | ~5.7×+ on multi-corner sweeps (`opa1k_pvt16` 3.04s → 0.53s) with zero inter-corner re-parse |
| **`mt-hybrid`** | Medium circuits (`5k–200k` eqns) on hybrid workstations & laptops (`PLAT_N1X`, `PLAT_APPLE_M1/M6`) | `--with-platform=n1x` or `--with-platform=apple-m6` (`ARCH_IS_MULTI_CORE_CLASS=1`) + `NGSPICE_OPT_KLU_PAR=1`, `NGSPICE_OPT_TOPOLOGY_AFFINITY=1`, `NGSPICE_OPT_PARAREAL=1` | `KLU_PAR=1` (Wave 3B inc, `KLU_INC_REL=1.5e-3` or `0` if strict), `SPTRSV` clamped to `topo->primary_llc_big_cores` (`5` on N1X C1, `6` on M6), `OMP_SCHED=guided` (when `topo->is_hybrid`), per-CPU core-class SIMD dispatch (`CORTEX_X925` 6×128b vs `CORTEX_A725` 2×128b), `AFFINITY_HEAL=1`, `APPLE_QOS=1` + `KMP_BLOCKTIME=1`, `BSIM4_MT=zero_tls_or_gather`, `DD=0`, `PARAREAL=auto` | **Exact-After-IR** (`Strict-Exact` if `KLU_INC_REL=0`) | Eliminates big.LITTLE barrier stalls & E-core priority inversion on hybrid 4–20c machines |
| **`sls-mc`** | Super-Large-Scale (`100k–2M+` eqns, e.g. SLS #1/#2/#3) on 8–32c homogeneous servers/desktops | `--with-platform=ryzen-9955hx` / `ryzen-7940hx` / `epyc-9b45` / `grace` + `NGSPICE_OPT_KLU_PAR=1`, `NGSPICE_OPT_SIMD=1`, `NGSPICE_OPT_TOPOLOGY_AFFINITY=1` | `KLU_PAR=1` (3-tier parallel + Wave 3B sparse sep Schur delta + 64-band L2-banded IR/Chord), `SUPER_CHORD=1` (`N>=100k`), `SPTRSV` clamped to `topo->primary_llc_big_cores` (`8` on `ELDORA`/`DURANGO`), `BSIM4_STEP0=1`, `BSIM4_MT=zero_tls`, `KLU_INC_REL=1.5e-3`, `DD=0` (auto-off `<32c`) | **Exact-After-IR** | Peak 8–32c scaling on 1M+ VLSI transient without DD setup overhead |
| **`sls-manycore`** *(alias: `sls-dd`)* | Super-Large-Scale (`1M+` eqns) on 32–256c many-core servers (`PLAT_EPYC_9B45`, `PLAT_EPYC_9684X`, `PLAT_GRACE_72C`) | `--with-platform=epyc-9b45` / `epyc-9684x` / `grace` + `NGSPICE_OPT_KLU_DD=1`, `NGSPICE_OPT_KLU_PAR=1`, `NGSPICE_OPT_SIMD=1` | `DD=1`, `DD_METHOD=hub_ccc_v9` (power-rail torn + 2-level RAS + fused persistent-team GMRES `1e-12`, subdomain count aligned to `topo->active_numa.numa_nodes` [NPS1/2/4]), `KLU_PAR=1` (`>64c` cap lift to 128t for `work>=4B`, sub-team `g_klu_dd_sub_threads`), `BSIM4_STEP0=1`, `BSIM4_MT=zero_tls`, `CCD_REBIND=1` | **Exact-After-IR** (`<= 1e-12` V-norm + exact KLU fallback) | Breaks single-block KLU Amdahl wall at 32–256 cores across NPS1/NPS2/NPS4 |
| **`sls-gpu`** | Super-Large-Scale (`1M+` eqns, dense trailing Schur tail `S>=128`) on NVIDIA GPU or Apple Silicon (`ACCEL_APPLE_SME2` / `METAL4`) | **NVIDIA**: `--with-platform=<cpu> --enable-accel-cuda --with-cuda-arch=native` + `NGSPICE_OPT_KLU_GPU_OFFLOAD=1`<br>**Apple**: `--with-platform=apple-m6 --enable-accel-sme2 --enable-accel-metal4` + `NGSPICE_OPT_KLU_DENSE_TAIL=1`, `NGSPICE_OPT_KLU_GPU_OFFLOAD=1` | Inherits `sls-mc` (or `mt-hybrid` on Apple), plus:<br>• **`ACCEL_CUDA_SM`**: `CUDA_KLU=1`, `CUDA_MODE=fp32` (default, 10+ TFLOP/s + 1-step FP64 IR + auto FP64 fallback; override `ozaki`/`fp64`), `CUDA_TAIL_DENS=40`<br>• **`ACCEL_APPLE_SME2`/`METAL4`**: `APPLE_SME2_KLU=1`, `APPLE_METAL_KLU=1` (Ozaki-II exact FP64, auto-fallback pre-Metal 4), `APPLE_METAL_LU=1` (`S>=1280`), `APPLE_QOS=1` | **Strict-Exact** (Apple SME2/Metal Ozaki-II & CUDA `fp64`) / **Exact-After-IR** (CUDA `fp32`/`ozaki`) | Offloads dense trailing Schur supernode (`-84.6s` on Apple M6 50ns ECG; 10+ TFLOP/s FP32 / 1.5 TFLOP/s Ozaki on Blackwell) |

### 4.3 Env Var Normalization & Deprecation Alias Table

`opt_runtime.c` will standardize canonical names while keeping all existing env vars working as silent/logged compatibility aliases:

| Conflict Found Across Branches | Canonical Unified Name | Retained Legacy Alias(es) | Precedence Rule |
|---|---|---|---|
| Duplicate FP32 BSIM4 disable | `NGSPICE_BSIM4_FP32=0\|1` | `NGSPICE_NO_BSIM4_FP32`, `NGSPICE_NO_FP32_BSIM4` | Any `NO_*` forces `0`; explicit `=0\|1` wins over profile |
| Asymmetric SIMD disable | `NGSPICE_BSIM4_SIMD=0\|1` | `NGSPICE_NO_SIMD`, `NGSPICE_NO_AVX512`, `NGSPICE_NO_NEON` | Applies uniformly across both AVX-512 and ARM64/NEON |
| Flipped `MR_PACK` polarity | `NGSPICE_MR_PACK=0\|1` (default `1` in `std-1t+`) | `NGSPICE_NO_MR_PACK` | Explicit `0`/`NO_*` disables; explicit `1` enables |
| Missing ARM64 `exp_fast` dig knobs | `NGSPICE_EXP_DIG_{BYPASS_TOL,RAIL_TOL}`, `NGSPICE_BSIM4_LUT=0\|1` | `NGSPICE_NO_BSIM4_LUT` | Wired into **both** AVX-512 and ARM64 glue headers |
| 3 fragmented affinity opt-outs | `NGSPICE_AFFINITY_MODE=auto\|off\|ccd\|heal\|qos` | `NGSPICE_NO_CCD_REBIND`, `NGSPICE_NO_ARM64_REBIND`, `NGSPICE_NO_APPLE_QOS` | `NO_*` disables the respective OS mechanism |
| Dual positive/negative pairs | `NGSPICE_DD=0\|1\|auto`, `NGSPICE_PARAREAL=0\|1\|auto`, `NGSPICE_MR_*=0\|1` | `NGSPICE_NO_DD`, `NGSPICE_NO_PARAREAL`, `NGSPICE_NO_MR_*` | Explicit `NO_*` always overrides positive toggle (fail-safe) |
| `NGSPICE_CUDA_FP64_NATIVE` vs `MODE` | `NGSPICE_CUDA_MODE=fp32\|ozaki\|fp64` | `NGSPICE_CUDA_FP64_NATIVE` | `FP64_NATIVE=1` maps to `MODE=fp64` |

---

## 5. Phased Branch-Collapse Roadmap & CI Build-Matrix Plan

### 5.1 Concrete 7-PR Unification Sequence

Start a new integration branch **`opt/unified`** from **`opt/AHJ11488B` (`35ce4b14f`)** — because it already contains 100% of `feat/spectre-compat`, `opt/zen4-transient`, `opt/experiment-1T`, `opt/experiment-MT`, `opt/domain-decomposite`, and the ARM64/N1X port.

| Phase / PR | Scope & Exact Actions | Risk / Verification Gate |
|---|---|---|
| **PR 1: Build Hygiene & Missing Packaging Fixes** | • Add missing 5 headers (`klu_dd.h`, `klu_dd_methods.h`, `control_par_foreach.h`, `dctran_parareal.h`, `nglib_cache.h`) to `Makefile.am` `noinst_HEADERS`.<br>• Port 3-line `#elif defined(__APPLE__) st->st_mtimespec` into `nglib_cache.h`.<br>• Guard `ms_dig_part` with `#ifdef XSPICE` + `OPT_EXP_FAST`; guard `OPT_EXP_FAST` in `optdefs.h`/`cktsopt.c`; fix `klu_analyze.c`/`klu_factor.c`/`klu_solve.c`/`klusmp.c` `OPT_GENERAL=0` bugs.<br>• Add `bsim4_ckt_compat.h` accessors & decouple `g_exp_rail_*` from `dctran.c`. | **Low risk**. Gate: `--disable-opt-general`, `--disable-xspice`, `--disable-openmp`, `--disable-klu`, and `make distcheck` all pass on Linux x86-64 & ARM64. |
| **PR 2: Layer 2 Topology (`opt_topology.h`), Affinity & Spin-Wait (`opt_omp.h` + `misc_time.c`)** | • Implement `OptPlatformTopology` (`CLUSTER_ELDORA`/`DURANGO`/`HALF_N1X`/`APPLE_M6_SP`, `NPSx(nodes, cores, ch)` descriptors, optional `libhwloc` + built-in Linux ACPI/sysfs `node`/`cache`/`cpu_capacity`/`midr_el1` + macOS `sysctl hw.perflevel*` probes).<br>• Replace all hardcoded N1X `5t`/`10t` and Zen `8t` clamps & `schedule(guided)` guards with `topo->primary_llc_big_cores` and `topo->is_hybrid`.<br>• Port macOS QoS (`pthread_qos`, weak `kmp_set_blocktime(1)`, move `init_qos` outside `USE_OMP`) from `opt/apple-silicon-transient`.<br>• Move `ngspice_arm64_heal_thread_affinity` out of `cktload.c` into `misc_time.c` (drop ELF weak symbols); unify `ngspice_cpu_relax(cnt, mask)` and rename `cntvct_el0` timer to `ngspice_arm64_wtime()`.<br>• Port Apple large-core clamps in `klusmp.c` (preserving 64-band `ir_cap`/`chord_cap`!) & `klu_sptrsv.c` with unified bypass flag. | **Medium risk**. Gate: verify 1T/MT golden parity + no throughput regression on `PLAT_N1X`, `PLAT_EPYC_9B45` (NPS1/2/4), and `PLAT_APPLE_M6`. |
| **PR 3: Layer 1 (`ARCH_*`/`ACCEL_*`) × Layer 2 (`PLAT_*`) × Layer 3 (`NGSPICE_OPT_*`) Flag Algebra (`configure.ac` + `opt_config.h`)** | • Implement Layer 1 core codenames (`--with-arch=zen4\|zen5\|cortex-x925\|cortex-a725\|arm64-sve2\|apple-firestorm\|apple-super\|...`) + orthogonal accelerators (`--enable-accel-{sme2,metal4,cuda}`) + Layer 2 `--with-platform=<plat>` auto-derivation + Layer 3 platform-agnostic `NGSPICE_OPT_*` (including `NGSPICE_OPT_SIMD`) with backward-compatible legacy aliases.<br>• Replace every raw `__AVX512F__`/`target("avx512f...")`/`__aarch64__`/`NGSPICE_OPT_ZEN4`/`NGSPICE_OPT_APPLE` check across BSIM4, AC, KLU, JIT, DD, and NI with boolean `NGSPICE_OPT_<FEATURE> && ARCH_<CAP>` expressions.<br>• Move `g_klu_dd_sub_threads` to `klusmp.c` so `klu_sptrsv` & `klu_dd` compile independently.<br>• Enable macOS `MAP_JIT` + `pthread_jit_write_protect_np` in `klu_jit_x64.h` so `NGSPICE_OPT_KLU_JIT && ARCH_APPLE_ANY` unlocks Tier-A/B KLU JIT on Apple Silicon! | **Medium risk**. Gate: Full **`ARCH_* × PLAT_* × NGSPICE_OPT_*` CI matrix** compiles & passes smoke tests, including `NGSPICE_OPT_SIMD=0` scalar build on EVERY core/platform and each `NGSPICE_OPT_*` toggled OFF in isolation. |
| **PR 4: `KLUDenseTailOps` Vtable & Shared Host Orchestrator** | • Extract `src/maths/KLU/klu_dense_tail_host.h` (`KLUDenseTailHost` + `sep_A_prev` delta-A snapshot + `KLUDenseTailOps` vtable).<br>• Wire ONE clean `KLUDenseTailHandle` into `klu_refactor.c` (supporting both `max_t > 1` and `1T` `n>=100k` entry + `approx_dirty` feedback). | **Medium risk**. Gate: zero perf/accuracy delta on CPU-only SLS #2/#3 benchmarks. |
| **PR 5: Fold in `opt/apple-silicon-transient` (SME2) & `opt/apple-silicon-gpu` (Metal 4)** | • Port `klu_apple_sme2.h` (taking `as-gpu`'s `9d60ea32e` body + `ACCEL_HAS_SME2` guard) and `klu_apple_metal.h` (`ACCEL_HAS_METAL4`) on top of `KLUDenseTailOps`.<br>• Decouple `ACCEL_APPLE_METAL4` from `ACCEL_APPLE_SME2` so Metal 4 works with or without SME2, and remove hardcoded `12`-GPU-core ceiling.<br>• Restore strict-div option in `klu_solve.c:415` (`STRICT_IEEE_DIV` / `!ARCH_APPLE_ANY` parity). | **Medium risk**. Gate: `PLAT_APPLE_M1` (Firestorm/Icestorm NEON-only), `PLAT_APPLE_M4`, `PLAT_APPLE_M6` (`ACCEL_APPLE_SME2={0,1} × ACCEL_APPLE_METAL4={0,1}`) + `soc_tinycoral_ecg_1p18m_probe` golden PASS. |
| **PR 6: Fold in `opt/cuda` (NVIDIA GPU Dense-Tail)** | • Port `klu_cuda_dense_tail.{cu,h}` (`ACCEL_HAS_CUDA`) onto `KLUDenseTailOps`.<br>• Fix `configure.ac` & `src/Makefile.am`: remove global `LIBS` pollution, add `libklucuda.a` + `$(CUDA_LIBS)` to **all** KLU targets (`ngspice`, `libngspice`, `libspice`, `ngmultidec`), require `--enable-klu --enable-openmp` when `--enable-accel-cuda` is requested.<br>• Guard `cublasSetSmCountTarget()` with `#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120200`. | **Medium risk**. Gate: Linux x86-64/ARM64 builds with `--enable-accel-cuda` (both CLI & `--with-ngshared`) + `--disable-accel-cuda`; CUDA `fp32`/`ozaki`/`fp64` SLS golden PASS. |
| **PR 7: Centralized `opt_runtime.{c,h}` & 8 User-Facing Profiles** | • Implement `src/misc/opt_runtime.{c,h}` (`ngspice_opt_cfg_t`), CLI `--opt-profile=<name>`, `.option opt_profile=<name>`, `NGSPICE_OPT_PROFILE=<name>`, and all 7 env alias reconciliations.<br>• Migrate hot-path `getenv()` calls to read `g_ngspice_opt` fields.<br>• Archive/tag old sibling `opt/*` branches as deprecated once `opt/unified` passes full cross-platform regression & performance suite. | **Low–Medium risk**. Gate: All 8 profiles tested end-to-end; strict profile matches upstream golden; performance parity vs every leaf branch verified. |

### 5.2 CI Build-Matrix & Verification Gate (Mandatory per PR)

To guarantee permanent build-orthogonality across all cores, platforms, accelerators, and feature combinations:

| CI Axis | Required Configurations |
|---|---|
| **1. Layer 1 (`ARCH_*`/`ACCEL_*`) & Layer 2 (`PLAT_*`)** | • Single-core-class builds: `ARCH_ZEN4`, `ARCH_ZEN5`, `ARCH_X86_AVX2`, `ARCH_CORTEX_X925`, `ARCH_CORTEX_A725`, `ARCH_ARM64_SVE2`, `ARCH_ARM64_NEON`, `ARCH_PORTABLE`.<br>• Platform-optimized builds: `PLAT_EPYC_9B45` (verified under synthetic `hwloc` NPS1/NPS2/NPS4), `PLAT_EPYC_9684X`, `PLAT_RYZEN_9955HX`, `PLAT_N1X` (`2×HALF_N1X`), `PLAT_APPLE_M1` (`4×Firestorm + 4×Icestorm`), `PLAT_APPLE_M6` (`2×Super + 4×Performance + 6×Efficiency`, `SME2={0,1} × METAL4={0,1}`), `PLAT_GRACE_72C`.<br>• Accelerators: `ACCEL_CUDA_SM` (`nvcc` 12.2+ / 13.3+ on Linux x86-64 & ARM64), `ACCEL_APPLE_SME2`, `ACCEL_APPLE_METAL4`. |
| **2. Core & Scalar Invariants** | (a) `--disable-opt-general` (all opts OFF); (b) **`--disable-opt-simd` (`NGSPICE_OPT_SIMD=0`) on EVERY `ARCH_*` / `PLAT_*`** (must compile cleanly to 100% scalar with zero warnings); (c) `--disable-openmp`; (d) `--disable-xspice`; (e) `--disable-klu`; (f) `--with-ngshared` (shared library link check, incl. with `ACCEL_CUDA_SM=1`). |
| **3. Layer 3 (`NGSPICE_OPT_*`) Isolation** | Starting from unified default, toggle **each `NGSPICE_OPT_*` flag OFF one at a time** (`simd`, `bsim4-lut`, `bsim4-fp32`, `bsim4-mrlatent`, `bsim4-omp-gather`, `fast-devices`, `ac-batch`, `fast-tran`, `sparse-flat`, `klu-par`, `klu-jit`, `klu-dd`, `klu-dense-tail`, `klu-gpu-offload`, `pvt-vm`, `par-foreach`, `parareal`, `mna-compiler`, `msd-liberty`, `exp-fast`, `topology-affinity`, `spectre`, `nglib-cache`) and verify zero warnings + clean link + `tests/bsim4` pass. |
| **4. Packaging & Dist** | Out-of-tree `VPATH` build + `make distcheck` (catches any missing `noinst_HEADERS` or `EXTRA_DIST` immediately). |
| **5. Accuracy & Perf Smoke** | • `strict` vs `std-1t` vs `mt-hybrid`: golden waveform comparison (`compare_raw` PASS) across `opa1k_pvt16`, `pll_ring`, `sar12`, `sdm16`, `ti12`, `riscv`.<br>• `fast-1t`: mixed-signal accuracy envelope (`<= 1e-3` AC / bit-exact digital / `<= 2%` PLL).<br>• `sls-mc` / `sls-manycore` / `sls-gpu`: SLS #1/#2/#3 probe smoke + checkpoint determinism. |
