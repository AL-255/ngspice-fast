# ngspice `opt/universal` Optimization & Build Flag Guide

> **Branch**: `opt/universal` (unified branch collapsing `feat/spectre-compat`, `opt/zen4-transient`, `opt/apple-silicon-transient`, `opt/experiment-1T`, `opt/experiment-MT`, `opt/domain-decomposite`, and `opt/AHJ11488B`, with accelerator hooks for Apple SME2/Metal 4 and NVIDIA CUDA).  
> **Baseline**: Upstream stock `ngspice-47` (`master@a80f6e3e9`).

---

## Table of Contents

- [1. Overview and Quick Start (What Is New vs. Stock ngspice-47)](#1-overview-and-quick-start-what-is-new-vs-stock-ngspice-47)
  - [1.1 Summary of New Capabilities vs. Stock ngspice-47](#11-summary-of-new-capabilities-vs-stock-ngspice-47)
  - [1.2 The 3-Layer Orthogonal Build Architecture](#12-the-3-layer-orthogonal-build-architecture)
  - [1.3 Copy-Paste Build and Run Recipes](#13-copy-paste-build-and-run-recipes)
- [2. Layer 1: Core Microarchitecture and Accelerator Flags](#2-layer-1-core-microarchitecture-and-accelerator-flags)
  - [2.1 Core Microarchitecture Selection (`--with-arch`)](#21-core-microarchitecture-selection---with-arch)
  - [2.2 Single-Core vs. Multi-Core-Class Binaries](#22-single-core-vs-multi-core-class-binaries)
  - [2.3 Derived Capability Predicates (`ARCH_HAS_*` and `ARCH_OS_*`)](#23-derived-capability-predicates-arch_has_-and-arch_os_)
  - [2.4 Orthogonal Accelerator Flags (`--enable-accel-*`)](#24-orthogonal-accelerator-flags---enable-accel-)
- [3. Layer 2: Platform, Cluster, and NUMA Topology](#3-layer-2-platform-cluster-and-numa-topology)
  - [3.1 Platform Presets (`--with-platform`)](#31-platform-presets---with-platform)
  - [3.2 Compositional Clusters and NPSx NUMA Descriptors](#32-compositional-clusters-and-npsx-numa-descriptors)
  - [3.3 Runtime Auto-Discovery and `--with-hwloc`](#33-runtime-auto-discovery-and---with-hwloc)
- [4. Layer 3: Orthogonal Build Feature Flags (`--enable-opt-*`)](#4-layer-3-orthogonal-build-feature-flags---enable-opt-)
  - [4.1 Complete Catalog of All 24 `NGSPICE_OPT_*` Flags](#41-complete-catalog-of-all-24-ngspice_opt_-flags)
  - [4.2 Boolean Dispatch Matrix (`NGSPICE_OPT_* && ARCH_*/ACCEL_*`)](#42-boolean-dispatch-matrix-ngspice_opt_--arch_accel_)
  - [4.3 Strict Scalar Invariant (`--disable-opt-simd`) and `CFLAGS` Overrides](#43-strict-scalar-invariant---disable-opt-simd-and-cflags-overrides)
  - [4.4 Backward-Compatible Legacy Configure Aliases](#44-backward-compatible-legacy-configure-aliases)
- [5. User-Facing Runtime Profiles and CLI Options](#5-user-facing-runtime-profiles-and-cli-options)
  - [5.1 New CLI Flags and Netlist `.option` Knobs](#51-new-cli-flags-and-netlist-option-knobs)
  - [5.2 All 8 Runtime Task Profiles](#52-all-8-runtime-task-profiles)
  - [5.3 Precedence Rules and Graceful Degradation](#53-precedence-rules-and-graceful-degradation)
- [6. Complete Environment Variable and `.option` Reference](#6-complete-environment-variable-and-option-reference)
  - [6.1 BSIM4 Device Evaluation, SIMD, Bypass, and Surrogates](#61-bsim4-device-evaluation-simd-bypass-and-surrogates)
  - [6.2 Multirate, Latency, and Truncation](#62-multirate-latency-and-truncation)
  - [6.3 Linear Solvers (KLU, JIT, Domain Decomposition, Sparse)](#63-linear-solvers-klu-jit-domain-decomposition-sparse)
  - [6.4 AC, Transient, PVT-VM, Parareal, MNA Compiler, and MSD](#64-ac-transient-pvt-vm-parareal-mna-compiler-and-msd)
  - [6.5 Topology, Threading, Affinity, and macOS QoS](#65-topology-threading-affinity-and-macos-qos)
  - [6.6 Hardware Accelerators (Apple SME2, Metal 4, NVIDIA CUDA)](#66-hardware-accelerators-apple-sme2-metal-4-nvidia-cuda)
  - [6.7 Legacy Environment Variable Compatibility Aliases](#67-legacy-environment-variable-compatibility-aliases)
- [7. Compiler Flags, LTO/PGO, and Troubleshooting](#7-compiler-flags-ltopgo-and-troubleshooting)
  - [7.1 Recommended Compiler Flags (GCC 15 and Apple Clang)](#71-recommended-compiler-flags-gcc-15-and-apple-clang)
  - [7.2 Two-Stage LTO + PGO Build Workflow](#72-two-stage-lto--pgo-build-workflow)
  - [7.3 Verifying Active Flags and Live Topology (`ngspice -v`)](#73-verifying-active-flags-and-live-topology-ngspice--v)
  - [7.4 Overriding Individual Knobs and Troubleshooting](#74-overriding-individual-knobs-and-troubleshooting)

---

## 1. Overview and Quick Start (What Is New vs. Stock ngspice-47)

### 1.1 Summary of New Capabilities vs. Stock ngspice-47

Stock `ngspice-47` ships with single-threaded scalar BSIM4 evaluation, sequential KLU refactor/solve, linked-list Sparse 1.3, sequential `.control` `foreach` loops, and no runtime CPU topology awareness or task profiles. `opt/universal` adds **3 orthogonal build configuration layers**, **24 independently toggleable compile-time features**, **8 user-facing runtime task profiles**, and **live hardware topology discovery**:

| Area | Stock `ngspice-47` | `opt/universal` |
|---|---|---|
| **Build-time target selection** | Generic `CFLAGS` only | **Layer 1** (`--with-arch`, `--enable-accel-*`) + **Layer 2** (`--with-platform`, `--with-hwloc`) + **Layer 3** (24 `--enable-opt-*` switches) |
| **BSIM4v5/v6 device evaluation** | Scalar C (`b4v{5,6}ld.c`), per-device OpenMP | AVX-512 8-wide (`ARCH_ZEN4`/`ZEN5`), ARM64 6×128b fissioned SoA-12 + SVE `FEXPA` (`ARCH_CORTEX_X925`), 4-wide/2-wide NEON (`ARCH_APPLE_*`/`A725`), hybrid per-CPU runtime dispatch, L1/L2 bypass, Step0 delta-stamp, Zero-TLS/OMP-Gather, optional `exp_fast` FP32 & 2D digital LUT |
| **Linear solvers (KLU & Sparse)** | Serial KLU (`klu_refactor`/`klu_solve`); linked-list Sparse 1.3 | 3-tier parallel KLU + Wave 3/3B incremental & separator Schur delta + 64-band IR/Chord, lock-free wavefront `klu_sptrsv`, Two-Tier KLU JIT (x86-64 VEX & AArch64 `LDP+FMLS+STP`) + Flat-LU + FP32-IR, N-Way Schur & Hub-CCC V9 Domain Decomposition, Flat contiguous-CSC Sparse 1.3 |
| **Hardware accelerators** | None | Apple Silicon ARMv9.2+ SME2 FMOPA (`--enable-accel-sme2`), Apple Metal 4 Ozaki-II FP64 GPU (`--enable-accel-metal4`), NVIDIA CUDA dense-tail (`--enable-accel-cuda`) behind unified `KLUDenseTailOps` |
| **Analysis & frontend** | Sequential parse, AC, transient, `foreach` | Native Spectre `.scs` translator, `--precompile`/`.uselib` binary PDK cache, PVT-VM circuit stash + warm DCOP, fork-parallel `foreach`, Fork-Parareal time-parallel transient, batched SIMD AC, LTI-BDF2, MNA RC/SPEF compiler & Liberty mixed-signal digital partitioner (`exp_fast`) |
| **Topology & runtime UX** | None (`OMP_NUM_THREADS` only) | Live `libhwloc`/ACPI-sysfs/`sysctl` topology probe (NUMA `NPSx`, asymmetric L3, big.LITTLE `guided` scheduling, 1-LLC SpTRSV clamp, macOS tiered QoS) + **`--opt-profile`**, **`.option opt_profile`**, **`--list-opt-profiles`**, enhanced **`ngspice -v`** |

### 1.2 The 3-Layer Orthogonal Build Architecture

`opt/universal` strictly separates **what silicon ISA you compile for**, **how cores are organized on the machine**, and **which optimization features are enabled**:

```text
Layer 1: Core Microarchitecture & Accelerator ISA   (--with-arch=..., --enable-accel-*)
         ARCH_ZEN5, ARCH_CORTEX_X925, ARCH_APPLE_SUPER, ACCEL_APPLE_SME2, ACCEL_CUDA_SM, ...
         -> Never names a SoC product; never forces an optimization ON by itself.

Layer 2: Platform, Cluster & NUMA Topology          (--with-platform=..., --with-hwloc=auto)
         PLAT_N1X (2x HALF_N1X), PLAT_EPYC_9B45 (16x ELDORA NPS1/2/4), PLAT_APPLE_M6, ...
         -> Derives Layer 1 ARCH_* set at configure time; overridden by live OS probe at runtime.

Layer 3: Platform-Agnostic Feature Flags            (--enable-opt-* / --disable-opt-*)
         24 pure NGSPICE_OPT_* toggles (NGSPICE_OPT_SIMD, NGSPICE_OPT_KLU_JIT, ...)
         -> Hardware kernels compile iff:  NGSPICE_OPT_<FEATURE> && ARCH_<CAP> (or ACCEL_<CAP>)
         -> Guarantee: --disable-opt-simd compiles 100% scalar on EVERY core and platform.
```

### 1.3 Copy-Paste Build and Run Recipes

First generate `./configure` once from a clean checkout:

```bash
./autogen.sh
```

Then configure out-of-tree for your target system:

- **Auto-detect current host (recommended default)**:
  ```bash
  mkdir -p build && cd build
  ../configure --with-platform=auto --without-x --with-readline=no --disable-debug \
               --enable-klu --enable-openmp --enable-xspice --enable-cider --enable-osdi \
               CFLAGS="-O3 -mcpu=native -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"
  make -j"$(nproc)"
  ```
- **NVIDIA N1X / GB10 (`10x Cortex-X925 + 10x Cortex-A725`, hybrid runtime dispatch)**:
  ```bash
  ../configure --with-platform=n1x --without-x --with-readline=no --disable-debug \
               --enable-klu --enable-openmp --enable-xspice --enable-cider --enable-osdi \
               CFLAGS="-O3 -mcpu=native -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"
  # Run standard 1T / fast 1T / hybrid MT:
  ./src/ngspice --opt-profile=std-1t -b circuit.cir
  ./src/ngspice --opt-profile=fast-1t -b circuit.cir
  OMP_NUM_THREADS=10 ./src/ngspice --opt-profile=mt-hybrid -b circuit.cir
  ```
- **AMD EPYC 9B45 (Zen 5, 128c/256c, NPS1/NPS2/NPS4)**:
  ```bash
  ../configure --with-platform=epyc-9b45 --without-x --with-readline=no --disable-debug \
               --enable-klu --enable-openmp --enable-xspice --enable-cider --enable-osdi \
               CFLAGS="-O3 -march=znver5 -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"
  # 32-128c many-core SLS with Hub-CCC V9 Domain Decomposition:
  OMP_NUM_THREADS=64 ./src/ngspice --opt-profile=sls-manycore -b sls_deck.cir
  ```
- **AMD Ryzen 9955HX (Zen 5) / 7940HX (Zen 4)**:
  ```bash
  ../configure --with-platform=ryzen-9955hx --enable-klu --enable-openmp --enable-xspice \
               CFLAGS="-O3 -march=znver5 -flto=auto -ffp-contract=off"
  # or for Zen 4:
  ../configure --with-platform=ryzen-7940hx --enable-klu --enable-openmp --enable-xspice \
               CFLAGS="-O3 -march=znver4 -flto=auto -ffp-contract=off"
  ```
- **Apple Silicon M1 (`4x Firestorm + 4x Icestorm`) & M6 (`2x Super + 4x Perf + 6x Eff` + SME2/Metal 4)**:
  ```bash
  # Apple M1/M2/M3 (no SME2):
  ../configure --with-platform=apple-m1 --enable-klu --enable-openmp --enable-xspice \
               CFLAGS="-O3 -mcpu=native -ffp-contract=off"
  # Apple M6 (SME2 + Metal 4 auto-enabled on macOS):
  ../configure --with-platform=apple-m6 --enable-accel-sme2 --enable-accel-metal4 \
               --enable-klu --enable-openmp --enable-xspice \
               CFLAGS="-O3 -mcpu=native -ffp-contract=off"
  ./src/ngspice --opt-profile=sls-gpu -b sls_deck.cir
  ```
- **Homogeneous ARM64 Server (NVIDIA Grace 72c / Arm Neoverse V2)**:
  ```bash
  ../configure --with-platform=grace --enable-klu --enable-openmp --enable-xspice \
               CFLAGS="-O3 -mcpu=neoverse-v2 -flto=auto -ffp-contract=off"
  ```
- **Portable 100% Scalar Binary (zero SIMD intrinsics on any architecture)**:
  ```bash
  ../configure --with-arch=portable --disable-opt-simd --enable-klu --enable-openmp
  ```
- **Strict Golden Reference Verification (stock-equivalent math & tolerances)**:
  ```bash
  ./src/ngspice --opt-profile=strict -b circuit.cir
  ```

---

## 2. Layer 1: Core Microarchitecture and Accelerator Flags

Layer 1 (`src/include/ngspice/opt_config.h`, `configure.ac`) describes **CPU core microarchitectures** and **orthogonal accelerator ISAs**. Two cores share the same `ARCH_*` flag unless they differ in **ISA** or have a **major SIMD/pipeline performance difference** requiring distinct kernel codegen.

### 2.1 Core Microarchitecture Selection (`--with-arch`)

Pass a single core token, a comma-separated list (for heterogeneous binaries), or `auto` (default: derived from `--with-platform` or host CPU probe):

```bash
./configure --with-arch=<token>[,<token>...]
```

| `--with-arch` Token | `opt_config.h` Macro | Core / ISA Codename | Key ISA & Pipeline Characteristics |
|---|---|---|---|
| `portable` | `ARCH_PORTABLE` | Portable ISO C99 | Zero ISA assumptions (RISC-V, legacy CPUs, strict cross-compile) |
| `x86-avx2` | `ARCH_X86_AVX2` | Generic x86-64 AVX2/FMA3 | AVX2 + FMA3, no AVX-512 (e.g., Intel Broadwell, Skylake, Zen 2/3); enables x86 Tier-A KLU JIT |
| `x86-avx512` | `ARCH_X86_AVX512` | Generic x86-64 AVX-512 | Generic AVX-512F/DQ/BW/VL (e.g., Intel Golden Cove / Granite Rapids) |
| `zen4` | `ARCH_ZEN4` | AMD Zen 4 (*Persephone* / *Dionysus*) | Double-pumped 256-bit AVX-512 FPU, 32 KiB L1d, 1 MiB L2 |
| `zen5` | `ARCH_ZEN5` | AMD Zen 5 (*Nirvana* / *Prometheus*) | Native full-width 512-bit AVX-512 FPU (`ARCH_HAS_NATIVE_512B`), 48 KiB L1d, 1 MiB L2 |
| `arm64-neon` | `ARCH_ARM64_NEON` | Generic ARMv8 AArch64 NEON | 128-bit NEON without SVE/SME2; low-footprint 2-wide default |
| `arm64-sve2` | `ARCH_ARM64_SVE2` | Server ARMv9 SVE2 (e.g., Neoverse V2 *Demeter*) | 4×128-bit FP/ASIMD pipes + SVE/SVE2 `FEXPA` |
| `cortex-a725` | `ARCH_CORTEX_A725` | Arm Cortex-A725 (*Chaberton*, MIDR `0xd87`) | ARMv9.2 + SVE2 `FEXPA`, **2×128-bit** FP pipes, 512 KiB L2 (2-wide NEON wins over SoA-12) |
| `cortex-x925` | `ARCH_CORTEX_X925` | Arm Cortex-X925 (*Blackhawk*, MIDR `0xd85`) | ARMv9.2 + SVE2 `FEXPA`, **6×128-bit** FP pipes, 2 MiB L2 (saturates 9-stage fissioned `BSIM4Soa24` & 6×128b JIT) |
| `apple-icestorm` | `ARCH_APPLE_ICESTORM` | Apple *Icestorm* / *Blizzard* / *Sawtooth* | ARMv8.5/8.6 E-core, 2×128-bit NEON, no SME2 |
| `apple-firestorm` | `ARCH_APPLE_FIRESTORM` | Apple *Firestorm* / *Avalanche* / *Everest* | ARMv8.5/8.6 P-core (M1/M2/M3), 4×128-bit NEON, no SME2 |
| `apple-efficiency` | `ARCH_APPLE_EFFICIENCY` | Apple ARMv9.2 Efficiency Core (M4/M5/M6) | ARMv9.2 E-core, 2×128-bit NEON |
| `apple-performance` | `ARCH_APPLE_PERFORMANCE` | Apple ARMv9.2 Performance Core (M6 middle tier) | ARMv9.2 + 4×128-bit NEON + SME2 |
| `apple-super` | `ARCH_APPLE_SUPER` | Apple ARMv9.2 Super Core (M4 P-core / M5–M6 Super) | ARMv9.2 + 4×128-bit NEON + SME2, top QoS tier |

### 2.2 Single-Core vs. Multi-Core-Class Binaries

- **Single-Core-Class Static Build**: Passing e.g. `--with-arch=cortex-a725` sets `ARCH_CORTEX_A725=1` alone (`ARCH_IS_MULTI_CORE_CLASS=0`). The compiler omits the 6×128b `bsim4_soa12_arm64.h` kernel entirely and emits only the lean 2-wide NEON + SVE `FEXPA` path. Passing `--with-arch=cortex-x925` compiles only the 6×128b path.
- **Multi-Core-Class Hybrid Build**: Passing `--with-platform=n1x` (or `--with-arch=cortex-x925,cortex-a725`) sets both `ARCH_CORTEX_X925=1` and `ARCH_CORTEX_A725=1`, activating `ARCH_IS_MULTI_CORE_CLASS=1`. At runtime, each thread checks `ngspice_current_cpu_arch()` (~2 ns via vDSO `sched_getcpu()` + `topo->cpu_arch[]`) and dispatches Cortex-X925 threads to 6×128b `BSIM4Soa24` / 12-wide LUT / 24-wide FP32, while Cortex-A725 threads run the low-footprint 2-wide NEON / 1-wide LUT / 4-wide FP32 path.

### 2.3 Derived Capability Predicates (`ARCH_HAS_*` and `ARCH_OS_*`)

`opt_config.h` computes ISO C99-safe capability macros clamped against actual compiler ISA support (zero `-Wexpansion-to-defined` warnings):

| Derived Macro | Definition |
|---|---|
| `ARCH_X86_ANY_AVX512` | `ARCH_ZEN4 \|\| ARCH_ZEN5 \|\| ARCH_X86_AVX512` |
| `ARCH_APPLE_LARGE_ANY` | `ARCH_APPLE_FIRESTORM \|\| ARCH_APPLE_SUPER \|\| ARCH_APPLE_PERFORMANCE` |
| `ARCH_APPLE_ANY` | `ARCH_APPLE_LARGE_ANY \|\| ARCH_APPLE_ICESTORM \|\| ARCH_APPLE_EFFICIENCY` |
| `ARCH_ARM64_ANY` | `ARCH_CORTEX_X925 \|\| ARCH_CORTEX_A725 \|\| ARCH_ARM64_SVE2 \|\| ARCH_ARM64_NEON \|\| ARCH_APPLE_ANY` |
| `ARCH_HAS_AVX512` | `ARCH_X86_ANY_AVX512` && compiler `__AVX512F__` && `__GNUC__` |
| `ARCH_HAS_NATIVE_512B` | `ARCH_HAS_AVX512 && ARCH_ZEN5` |
| `ARCH_HAS_AVX2` | `(ARCH_X86_ANY_AVX512 \|\| ARCH_X86_AVX2)` && compiler `__AVX2__` |
| `ARCH_HAS_NEON` | `ARCH_ARM64_ANY` && compiler `__aarch64__` && `__ARM_NEON` |
| `ARCH_HAS_6X128_PIPES` | `ARCH_HAS_NEON && ARCH_CORTEX_X925` |
| `ARCH_HAS_4X128_PIPES` | `ARCH_HAS_NEON && (ARCH_APPLE_LARGE_ANY \|\| ARCH_ARM64_SVE2)` |
| `ARCH_HAS_2X128_PIPES` | `ARCH_HAS_NEON && (ARCH_CORTEX_A725 \|\| ARCH_APPLE_ICESTORM \|\| ARCH_APPLE_EFFICIENCY \|\| ARCH_ARM64_NEON)` |
| `ARCH_HAS_SVE_FEXPA` | `ARCH_HAS_NEON && (ARCH_CORTEX_X925 \|\| ARCH_CORTEX_A725 \|\| ARCH_ARM64_SVE2)` && compiler `__ARM_FEATURE_SVE` |
| `ARCH_IS_MULTI_CORE_CLASS` | `1` when `>= 2` distinct heterogeneous core microarchitectures are enabled |
| `ARCH_OS_APPLE` / `ARCH_OS_LINUX` | `1` on macOS (`__APPLE__`) / Linux (`__linux__`), else `0` |

### 2.4 Orthogonal Accelerator Flags (`--enable-accel-*`)

Accelerators are decoupled from CPU core `ARCH_*` flags so they can be toggled independently:

| Configure Flag | Default | `opt_config.h` Macro | Derived Capability | Notes |
|---|---|---|---|---|
| `--enable-accel-sme2` / `--disable-accel-sme2` | `auto` (`yes` on macOS + `ARCH_APPLE_SUPER`/`PERFORMANCE`, else `no`) | `ACCEL_APPLE_SME2` | `ACCEL_HAS_SME2` (requires `__APPLE__`, `__ARM_FEATURE_SME2`, `__ARM_FEATURE_LOCALLY_STREAMING`) | Apple ARMv9.2+ FP64 FMOPA dense-tail KLU (`klu_apple_sme2.h`) |
| `--enable-accel-metal4` / `--disable-accel-metal4` | `auto` (`yes` on macOS ARM64 + `ARCH_APPLE_SUPER`/`PERFORMANCE`, `no` on Linux) | `ACCEL_APPLE_METAL4` | `ACCEL_HAS_METAL4` (requires `__APPLE__ && __aarch64__`) | Metal 4 Neural-Accelerator Ozaki-II FP64 GPU offload hook |
| `--enable-accel-cuda` / `--disable-accel-cuda` | `no` | `ACCEL_CUDA_SM` | `ACCEL_HAS_CUDA` | Requires `--enable-klu --enable-openmp` and `nvcc`; sets `OPT_CUDA` Automake conditional without polluting global `LIBS` |
| `--with-cuda=DIR` | `/usr/local/cuda` | *(build var)* | — | CUDA toolkit root directory |
| `--with-cuda-arch=ARCH` | `native` | *(build var)* | — | NVCC target arch (e.g., `sm_120`, `sm_90`, `native`) |

---

## 3. Layer 2: Platform, Cluster, and NUMA Topology

Layer 2 (`src/include/ngspice/opt_topology.h`, `src/include/ngspice/opt_omp.h`, `src/misc/misc_time.c`) models how Layer 1 cores assemble into **clusters (CCDs/DSUs), shared caches, and NUMA domains** — replacing every hardcoded core-count hack (`5t`/`8t`/`10t`) with declarative platform descriptors + live OS auto-discovery.

### 3.1 Platform Presets (`--with-platform`)

```bash
./configure --with-platform=<plat>
```

| `--with-platform` Token | `PLAT_*` ID | Derived Layer 1 `ARCH_*` (when `--with-arch=auto`) | Compositional Hardware Topology |
|---|---|---|---|
| `auto` *(default)* | *(detected)* | Auto-probed via `/proc/cpuinfo` MIDR/CPUID or macOS `sysctl` | Detects N1X (`0xd85`+`0xd87`), Grace (`0xd4f` >=32c), EPYC 9B45/9684X, Ryzen 9955HX/7940HX, Xeon Broadwell, Apple M1/M5/M6 |
| `generic` | `PLAT_GENERIC` (`0`) | Host-CPU generic (`x86-avx2`/`avx512`/`arm64-neon`/`sve2`/`portable`) | Generic fallback; relies on runtime topology discovery |
| `epyc-9b45` | `PLAT_EPYC_9B45` (`1`) | `ARCH_ZEN5` | `16 x CLUSTER_ELDORA` (128c/256t, 512 MiB L3, 12-ch DDR5; `NPS1`/`NPS2`/`NPS4`) |
| `epyc-9684x` | `PLAT_EPYC_9684X` (`2`) | `ARCH_ZEN4` | `12 x CLUSTER_DURANGO_X3D` (96c/192t, 1,152 MiB 3D V-Cache L3, 12-ch DDR5; `NPS1`/`NPS2`/`NPS4`) |
| `ryzen-9955hx` | `PLAT_RYZEN_9955HX` (`3`) | `ARCH_ZEN5` | `2 x CLUSTER_ELDORA` (16c/32t, 64 MiB L3, 2-ch DDR5, `NPS1`) |
| `ryzen-7940hx` | `PLAT_RYZEN_7940HX` (`4`) | `ARCH_ZEN4` | `2 x CLUSTER_DURANGO` (16c/32t, 64 MiB L3, 2-ch DDR5, `NPS1`) |
| `xeon-broadwell` | `PLAT_XEON_E5_1650V4` (`5`) | `ARCH_X86_AVX2` | `1 x CLUSTER_BROADWELL_6C` (6c/12t, 15 MiB L3, 4-ch DDR4, `NPS1`) |
| `n1x` | `PLAT_N1X` (`6`) | `ARCH_CORTEX_X925`, `ARCH_CORTEX_A725` | `HALF_N1X_C0 (8 MiB L3) + HALF_N1X_C1 (16 MiB L3)` (10×X925 + 10×A725, 256-bit LPDDR5X UMA) |
| `apple-m1` | `PLAT_APPLE_M1` (`7`) | `ARCH_APPLE_FIRESTORM`, `ARCH_APPLE_ICESTORM` | `APPLE_M1_P (4c, 12M L2) + APPLE_M1_E (4c, 4M L2)`, 8 MiB SLC UMA |
| `apple-m6` *(aliases: `apple-m4`, `apple-m5`)* | `PLAT_APPLE_M6` (`8`) | `ARCH_APPLE_SUPER`, `ARCH_APPLE_PERFORMANCE`, `ARCH_APPLE_EFFICIENCY` *(M4/M5: Super + Eff)* | `APPLE_M6_SP (2x Super + 4x Perf, 20M shared L2 + 2x1.5M priv) + APPLE_M6_E (6x Eff, 4M L2)`, 16 MiB SLC UMA |
| `grace` | `PLAT_GRACE_72C` (`9`) | `ARCH_ARM64_SVE2` | `1 x CLUSTER_GRACE_72C` (72c, 114 MiB mesh L3, 512-bit LPDDR5X) |

### 3.2 Compositional Clusters and NPSx NUMA Descriptors

In `src/include/ngspice/opt_topology.h`, every platform is built from standard cluster and NUMA initializers:

- **Cluster blocks**: `CLUSTER_DURANGO` (`8x ZEN4`, 32 MiB L3), `CLUSTER_DURANGO_X3D` (`8x ZEN4`, 96 MiB L3), `CLUSTER_ELDORA` (`8x ZEN5`, 32 MiB L3, 48 KiB L1d), `CLUSTER_HALF_N1X_C0` (`5x X925 + 5x A725`, 8 MiB L3), `CLUSTER_HALF_N1X_C1` (`5x X925 + 5x A725`, 16 MiB L3), `CLUSTER_APPLE_M1_{P,E}`, `CLUSTER_APPLE_M6_{SP,E}`, `CLUSTER_BROADWELL_6C`, `CLUSTER_GRACE_72C`.
- **NUMA descriptors**: `OPT_NPS1(cores, ch, uma)`, `OPT_NPS2(cores, ch, uma)`, `OPT_NPS4(cores, ch, uma)` encode active BIOS NUMA partitioning (`nps_mode`, `numa_nodes`, `cores_per_node`, `mem_channels_per_node`, `is_uma`).

### 3.3 Runtime Auto-Discovery and `--with-hwloc`

```bash
./configure --with-hwloc=auto   # auto (default) | yes | no
```

- `--with-hwloc=auto` checks for `<hwloc.h>` and `-lhwloc`. If present, defines `HAVE_LIBHWLOC=1` and links `$(HWLOC_LIBS)` cleanly into all binaries and shared libraries. If absent, builds cleanly with zero errors using built-in OS probes.
- At startup, `ngspice_get_topo()` runs one-time live discovery in order:
  1. **`libhwloc`** (when `HAVE_LIBHWLOC=1`): reads OS ACPI (`PPTT`/`SRAT`/`SLIT`/`HMAT`) and `hwloc_cpukinds`.
  2. **Built-in Linux sysfs probe**: reads `/sys/devices/system/node/node*` (live NPS1/2/4 mode), `/sys/devices/system/cpu/cpu*/cache/index3/{size,shared_cpu_list}` (CCD/DSU L3 domains & asymmetric L3 preference), `cpu_capacity` / `cpufreq/cpuinfo_max_freq`, and `midr_el1`/CPUID, intersected with `sched_getaffinity()`.
  3. **Built-in macOS `sysctl` probe**: reads `hw.nperflevels`, `hw.perflevel{0,1,2}.physicalcpu`, and `hw.l2cachesize` (handling both 2-tier M1–M5 and 3-tier M6).
  4. **Static fallback**: falls back cleanly to compile-time `NGSPICE_DEFAULT_PLATFORM`.
- **What this drives automatically**:
  - `ngspice_topo_primary_llc_big_cores()` clamps latency-bound SpTRSV/IR/Chord teams to the largest single-LLC big-core domain (`5` on N1X Cluster-1's 16 MiB L3, `8` on Zen 4/5 CCD, `6` on Apple M6 Super+Perf, `72` on Grace).
  - `ngspice_topo_is_hybrid()` switches OpenMP loops to `schedule(guided)` on hybrid CPUs and `schedule(static)` on homogeneous CPUs.
  - `ranked_cpus[]` orders big/Super cores inside the largest LLC first for affinity healing and big-core-first placement.

---

## 4. Layer 3: Orthogonal Build Feature Flags (`--enable-opt-*`)

Every optimization subsystem in `opt/universal` has its own platform-agnostic `--enable-opt-<feature>` / `--disable-opt-<feature>` toggle (corresponding to `NGSPICE_OPT_<FEATURE>` in `opt_config.h`).

### 4.1 Complete Catalog of All 24 `NGSPICE_OPT_*` Flags

| # | `./configure` Flag | `opt_config.h` Macro | Default | Prerequisites | Stock `ngspice-47` vs. Enabled Behavior |
|---:|---|---|---|---|---|
| 1 | `--enable-opt-general` | `NGSPICE_OPT_GENERAL` | `yes` | None | Master baseline for portable C99/OpenMP optimizations (fast parser/hash lookup, lazy KLU scatter, `CKTterr` weights, `OldCKTstate0` guard). `--disable-opt-general` turns off all tracking features below. |
| 2 | `--enable-opt-simd` | `NGSPICE_OPT_SIMD` | `yes` | Layer 1 `ARCH_HAS_*` | Master SIMD toggle across BSIM4, AC, KLU, DD, and NI. **`--disable-opt-simd` forces 100% scalar codegen on every core/platform.** |
| 3 | `--enable-opt-exp-fast` | `NGSPICE_OPT_EXP_FAST` | tracks `general` | None | Enables `.option exp_fast` / `NGSPICE_EXP_FAST`, `COMPFAST` multirate, relaxed digital tolerances, coarse AC, and gates `bsim4-lut`/`bsim4-fp32`/`mna-compiler`/`msd-liberty`. |
| 4 | `--enable-opt-bsim4-lut` | `NGSPICE_OPT_BSIM4_LUT` | tracks `exp-fast` | `exp-fast` | 2D Bicubic Hermite Digital LUT surrogate (`bsim4_lut_{avx512,arm64}.h`) for rail-tied digital MOSFETs in `exp_fast` mode. |
| 5 | `--enable-opt-bsim4-fp32` | `NGSPICE_OPT_BSIM4_FP32` | tracks `exp-fast` | `exp-fast` | FP32 RHS-only BSIM4 evaluator (`bsim4_{avx512,arm64}_fp32.h`) for Chord/`exp_fast` transient iterations. |
| 6 | `--enable-opt-bsim4-mrlatent` | `NGSPICE_OPT_BSIM4_MRLATENT` | tracks `general` | None | Multi-rate BSIM4 quiescent latent freeze (`mrLatent`) and Step0 delta-stamping (`stamp_mode=5`). |
| 7 | `--enable-opt-bsim4-omp-gather` | `NGSPICE_OPT_BSIM4_OMP_GATHER` | tracks `general` | `USE_OMP` | OpenMP gather-based BSIM4 matrix stamping (`b4v{5,6}_omp_gather.h`). |
| 8 | `--enable-opt-fast-devices` | `NGSPICE_OPT_FAST_DEVICES` | tracks `general` | None | Pre-baked constant RES, flat/deferred CAP, fast ASRC/DIO/VSRC/ISRC/VCVS, and unified OpenMP `CKTload` + `CKTloadRhsOnly`. |
| 9 | `--enable-opt-ac-batch` | `NGSPICE_OPT_AC_BATCH` | tracks `general` | `KLU` | Batched 8-frequency SIMD AC solver (`ac_v8d` in `acan.c`; stock solves 1 frequency at a time). |
| 10 | `--enable-opt-fast-tran` | `NGSPICE_OPT_FAST_TRAN` | tracks `general` | None | LTI-BDF2 fast transient, time-axis predictor & zero-reject controller, active-node `CKTtrunc`, Shamanskii/Chord Newton, binary checkpointing. |
| 11 | `--enable-opt-sparse-flat` | `NGSPICE_OPT_SPARSE_FLAT` | tracks `general` | None | Flat contiguous-CSC numeric refactor/solve & slab-linear `spClear` for Sparse 1.3 (2.3–4.2× faster than stock linked-list Sparse). |
| 12 | `--enable-opt-klu-par` | `NGSPICE_OPT_KLU_PAR` | tracks `general` | `KLU && USE_OMP` | 3-tier parallel `KLU_refactor`, Wave 3/3B incremental & separator Schur delta, lock-free wavefront `klu_sptrsv`, 64-band L2-banded IR/Chord, `>64c` thread cap lift. |
| 13 | `--enable-opt-klu-jit` | `NGSPICE_OPT_KLU_JIT` | `auto` (tracks `general`) | `KLU` | Two-tier KLU runtime JIT (Tier-A x86-64 VEX / AArch64 `LDP+FMLS+STP`, Linux `mmap` & macOS `MAP_JIT`) + Tier-B Flat-CSC/CSR + Linear-First AMD + FP32+FP64-IR. |
| 14 | `--enable-opt-klu-dd` | `NGSPICE_OPT_KLU_DD` | tracks `general` | `KLU && USE_OMP` | N-Way Schur-Complement Domain Decomposition & Hub-CCC V8/V9 Fused Persistent-Team GMRES (`klu_dd.h`, `klu_dd_methods.h`). |
| 15 | `--enable-opt-klu-dense-tail` | `NGSPICE_OPT_KLU_DENSE_TAIL` | tracks `klu-par` | `KLU` | Shared dense-tail trailing Schur host orchestrator & `KLUDenseTailOps` vtable (`klu_dense_tail_host.h`) for SME2 / GPU backends. |
| 16 | `--enable-opt-klu-gpu-offload` | `NGSPICE_OPT_KLU_GPU_OFFLOAD` | `auto` (`yes` iff `klu-dense-tail` and CUDA/Metal4) | `klu-dense-tail` | Enables GPU backend dispatch (`ACCEL_CUDA_SM` or `ACCEL_APPLE_METAL4`) inside `KLUDenseTailOps`. |
| 17 | `--enable-opt-pvt-vm` | `NGSPICE_OPT_PVT_VM` | tracks `general` | None | Compiled-circuit 2048-LRU stash, probe-only output fast-path, and warm DCOP reuse across multi-corner sweeps. |
| 18 | `--enable-opt-par-foreach` | `NGSPICE_OPT_PAR_FOREACH` | `auto` (tracks `general`) | POSIX && `USE_OMP` | Fork-parallel `.control` `foreach` engine (`control_par_foreach.h`) for parallel PVT corner sweeping. |
| 19 | `--enable-opt-parareal` | `NGSPICE_OPT_PARAREAL` | `auto` (tracks `general`) | POSIX && `USE_OMP` | Fork-Parareal time-parallel transient engine (`dctran_parareal.h`) for single-long-run small/medium circuits. |
| 20 | `--enable-opt-mna-compiler` | `NGSPICE_OPT_MNA_COMPILER` | tracks `exp-fast` | None | Pre-execution RC/SPEF netlist contraction compiler (`mna_compiler.{c,h}`). |
| 21 | `--enable-opt-msd-liberty` | `NGSPICE_OPT_MSD_LIBERTY` | tracks `exp-fast` | `XSPICE` | Liberty std-cell-to-XSPICE mixed-signal digital partitioner (`ms_dig_part.{c,h}`; cleanly clamped to `0` when `--disable-xspice`). |
| 22 | `--enable-opt-topology-affinity` | `NGSPICE_OPT_TOPOLOGY_AFFINITY` | tracks `general` | None | Live `OptPlatformTopology` discovery (`hwloc`/sysfs/`sysctl`), affinity healing, CCD/NUMA rebind, macOS QoS, and adaptive `ngspice_cpu_relax()`. |
| 23 | `--enable-opt-spectre` | `NGSPICE_OPT_SPECTRE` | `yes` | None | Native Spectre `.scs` netlist/model translator (`inp_spectre.{c,h}`) and OSDI compatibility fixes. |
| 24 | `--enable-opt-nglib-cache` | `NGSPICE_OPT_NGLIB_CACHE` | `auto` (tracks `general`) | `!_WIN32` | Offline PDK precompiler (`--precompile`, interactive `precompile`, `.uselib` binary deck cache in `nglib_cache.h`). |

### 4.2 Boolean Dispatch Matrix (`NGSPICE_OPT_* && ARCH_*/ACCEL_*`)

Every hardware-specialized kernel is gated by the product of its **Layer 3 feature flag** and its **Layer 1 capability predicate**:

| Kernel / Subsystem | Exact Boolean Gate | Selected Backend | Fallback When Feature = `0` |
|---|---|---|---|
| **BSIM4 FP64 (x86)** | `NGSPICE_OPT_SIMD && ARCH_HAS_AVX512` | 8-wide AVX-512 `bsim4_avx512_core.h` | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 (X925)** | `NGSPICE_OPT_SIMD && ARCH_HAS_6X128_PIPES` | 9-stage fissioned 6×128b `BSIM4Soa24` + `_sg` + optional `ARCH_HAS_SVE_FEXPA` | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 (4-wide)** | `NGSPICE_OPT_SIMD && ARCH_HAS_4X128_PIPES` | 4-wide (`2x float64x2_t`) NEON `bsim4_apple_core.h` (`B4A_W=4`) | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP64 (2-wide)** | `NGSPICE_OPT_SIMD && ARCH_HAS_2X128_PIPES` | Low-footprint 2-wide NEON `bsim4_apple_core.h` (`B4A_W=2`) + optional `ARCH_HAS_SVE_FEXPA` | Scalar `b4v{5,6}ld.c` |
| **BSIM4 FP32** | `NGSPICE_OPT_BSIM4_FP32 && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | 8-wide AVX-512 or ARM64 24-wide (`6X128`) / 4-wide NEON FP32 | Exact FP64 evaluator |
| **BSIM4 Digital LUT** | `NGSPICE_OPT_BSIM4_LUT && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | 8-wide AVX-512 or ARM64 12-wide (`6X128`) / 1-wide LUT | Exact BSIM4 evaluator |
| **Batched Multi-Freq AC** | `NGSPICE_OPT_AC_BATCH && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | 8-freq AVX-512 or 4×2-freq NEON `ac_v8d` | Scalar AC |
| **KLU Tier-A JIT** | `NGSPICE_OPT_KLU_JIT && (ARCH_HAS_AVX2 \|\| ARCH_HAS_NEON)` | x86-64 VEX or AArch64 `LDP+FMLS+STP` runtime emitter | Standard `KLU_refactor`/`KLU_solve` |
| **KLU Tier-B Flat-LU** | `NGSPICE_OPT_KLU_JIT && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | AVX-512 or 6×128b/4×128b NEON Flat-CSC/CSR | Scalar Flat-CSC/CSR |
| **KLU Refactor / SpTRSV** | `NGSPICE_OPT_KLU_PAR && NGSPICE_OPT_SIMD && ARCH_HAS_NEON` | 6×128b NEON scatter/scale + 0-`ins` 12-acc / `deg<12` 4-acc | 4× scalar unrolled KLU |
| **KLU Domain Decomp** | `NGSPICE_OPT_KLU_DD && NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | AVX-512 or 6×128b NEON Hub-CCC V9 GMRES | Scalar Hub-CCC V9 GMRES |
| **KLU Dense-Tail SME2** | `NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2` | Apple SME2 FP64 FMOPA (`klu_apple_sme2.h`) | Wave 3B CPU separator |
| **KLU GPU Offload** | `NGSPICE_OPT_KLU_GPU_OFFLOAD && (ACCEL_HAS_CUDA \|\| ACCEL_HAS_METAL4)` | NVIDIA CUDA or Apple Metal 4 Ozaki-II FP64 | CPU SME2 or Wave 3B CPU |
| **`NIconvTest` SIMD** | `NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 \|\| ARCH_HAS_NEON)` | 8-wide AVX-512 or 6×128b/2×128b NEON | Scalar `NIconvTest` |

### 4.3 Strict Scalar Invariant (`--disable-opt-simd`) and `CFLAGS` Overrides

- Passing `--disable-opt-simd` guarantees `NGSPICE_OPT_SIMD=0` across **every** `--with-arch` and `--with-platform` combination, compiling out all AVX-512/NEON/SVE SIMD paths while keeping Layer 1 metadata and all portable Layer 3 optimizations intact.
- Every `NGSPICE_OPT_*`, `ARCH_*`, and `ACCEL_*` macro in `opt_config.h` is wrapped in `#ifndef`, so individual flags can also be overridden at compile time via `CFLAGS` (e.g., `CFLAGS="-O3 -DNGSPICE_OPT_KLU_DD=0"`).

### 4.4 Backward-Compatible Legacy Configure Aliases

Existing build scripts from earlier `opt/*` branches continue to work without modification:

| Legacy `./configure` Flag | Mapped Equivalent in `opt/universal` |
|---|---|
| `--enable-opt-zen4` / `--disable-opt-zen4` | `--with-arch=zen4 --enable-opt-simd` (adds `-march=znver4 -mtune=znver4` if unset) / `--disable-opt-simd` on x86-64 |
| `--enable-opt-apple` / `--disable-opt-apple` | ARM64 NEON + `-mcpu=native` if unset / `--disable-opt-simd` on AArch64 |
| `--enable-opt-apple-sme2` | `--enable-accel-sme2` |
| `--enable-opt-apple-m5` / `--enable-opt-apple-m6` | `--with-platform=apple-m5` / `--with-platform=apple-m6` |
| `--enable-opt-cuda` | `--enable-accel-cuda` |

---

## 5. User-Facing Runtime Profiles and CLI Options

### 5.1 New CLI Flags and Netlist `.option` Knobs

Compared to stock `ngspice-47`, `opt/universal` adds the following command-line flags (`src/main.c`), interactive commands (`src/frontend/commands.c`), and netlist `.option` directives (`src/spicelib/analysis/cktsopt.c`):

| Interface | Syntax | Purpose |
|---|---|---|
| **CLI** | `ngspice --opt-profile=<name> ...` | Select one of the 8 runtime task profiles (highest precedence over `NGSPICE_OPT_PROFILE`) |
| **CLI** | `ngspice --list-opt-profiles` | Print all 8 profiles, aliases, and one-line descriptions, then exit |
| **CLI** | `ngspice --precompile=<out.nglib> <in.spice>` | Precompile a PDK library file into a fast binary `.nglib` cache |
| **CLI** | `ngspice -v` / `ngspice -f` | Prints standard version banner **plus** `opt/universal` Layer 1/2/3 build info and live `OptPlatformTopology` |
| **Interactive** | `precompile <out.nglib> <in.spice>` | Precompile a PDK library from the interactive prompt |
| **Netlist directive** | `.uselib <file.nglib>` | Load a precompiled binary PDK library cache |
| **Netlist `.option`** | `.option opt_profile=<name>` | Apply a runtime task profile from inside a netlist (syncs `TSKexpFast`/`CKTexpFast`) |
| **Netlist `.option`** | `.option exp_fast=0\|1` *(or `set exp_fast=1`)* | Toggle experimental fast mixed-signal mode (available iff `NGSPICE_OPT_EXP_FAST=1`) |
| **Environment** | `NGSPICE_OPT_PROFILE=<name>` | Select default task profile via environment variable |

### 5.2 All 8 Runtime Task Profiles

Implemented in `src/misc/opt_runtime.c` (`ngspice_opt_apply_profile()`):

| Profile Name | Aliases | Accuracy Class | Effective Preset Knobs Applied (via non-overwriting defaults) | Best Workload Fit |
|---|---|---|---|---|
| **`strict`** | `std-ref`, `std_ref` | **Strict-Exact** | `NGSPICE_EXP_FAST=0`, `NGSPICE_NO_KLU_JIT=1`, `NGSPICE_KLU_FP32=0`, `NGSPICE_NO_KLU_INC=1`, `NGSPICE_NO_CHORD=1`, `NGSPICE_NO_DD=1`, `NGSPICE_NO_PARAREAL=1`, `NGSPICE_NO_MR_LATENT=1`, `NGSPICE_NO_MR_COMPFAST=1`, `NGSPICE_NO_BSIM4_FP32=1`, `NGSPICE_NO_FP32_BSIM4=1`, `NGSPICE_NO_BSIM4_LUT=1`, `NGSPICE_STRICT_IEEE_DIV=1` | Golden reference sign-off & regression baselines (`<= 1e-14` vs stock `ngspice-47`) |
| **`std-1t`** | `std_1t` | **Strict-Exact** | `NGSPICE_EXP_FAST=0`, `NGSPICE_KLU_FP32=0`, `NGSPICE_NO_DD=1`, `NGSPICE_NO_PARAREAL=1`, `NGSPICE_NO_BSIM4_FP32=1`, `NGSPICE_NO_FP32_BSIM4=1`, `NGSPICE_NO_BSIM4_LUT=1`, `NGSPICE_MR_LATENT=1`, `NGSPICE_MR_TRUNC=1` (keeps FP64 SIMD, KLU Tier-A/B JIT, strict Chord, exact `ac_v8d`, LTI-BDF2 active) | Standard-accuracy single-thread analog/mixed-signal & small/medium VLSI |
| **`fast-1t`** | `fast_1t`, `exp_fast`, `exp-fast` | **`exp_fast`** (`<= 1e-3` AC / bit-exact SAR & SDM / `<= 2%` PLL) | `NGSPICE_EXP_FAST=1`, `NGSPICE_KLU_FP32=1`, `NGSPICE_NO_DD=1`, `NGSPICE_NO_PARAREAL=1` (activates MNA RC/SPEF compiler, Liberty MSD digital partitioner, BSIM4 LUT/FP32, equilibrated KLU FP32+FP64-IR, relaxed digital tolerances, `COMPFAST`, coarse AC) | Fast 1T mixed-signal & digital-heavy design exploration (3.5–4×+ speedup over `std-1t`) |
| **`pvt-batch`** | `pvt_batch` | **Strict-Exact** *(or `exp_fast` if `NGSPICE_EXP_FAST=1` already set)* | Inherits `std-1t` (unless `NGSPICE_EXP_FAST=1`), `NGSPICE_NO_DD=1`, `NGSPICE_NO_PARAREAL=1`; keeps PVT-VM 2048-LRU circuit stash, probe-only output, warm DCOP, and fork-parallel `foreach` enabled | Multi-corner PVT / Monte Carlo `.control foreach` sweeps (`opa1k_pvt16`, PDK corners) |
| **`mt-hybrid`** | `mt_hybrid` | **Strict-Exact** | `NGSPICE_EXP_FAST=0`, `NGSPICE_NO_DD=1`; uses live topology 1-LLC big-core SpTRSV clamp, `schedule(guided)` on hybrid CPUs, per-CPU core-class SIMD dispatch, affinity heal, and Apple QoS (exact KLU refactor; override `NGSPICE_KLU_INC_REL=1.5e-3` for quasi-Newton on very large decks) | Medium circuits (5k–200k eqns) on hybrid 4–20c workstations/laptops (N1X, Apple M1/M6) |
| **`sls-mc`** | `sls_mc` | **Exact-After-IR** | `NGSPICE_EXP_FAST=0`, `NGSPICE_NO_DD=1`, `NGSPICE_NO_PARAREAL=1`, `NGSPICE_KLU_INC_REL=1.5e-3` (Wave 3B incremental + separator Schur delta + 64-band IR/Chord + Step0 + zero-TLS BSIM4) | Super-large-scale (100k–2M+ eqns) transient on 8–32c servers/desktops |
| **`sls-manycore`** | `sls_manycore`, `sls-dd`, `sls_dd` | **Exact-After-IR** (`<= 1e-12` V-norm + exact KLU fallback) | `NGSPICE_EXP_FAST=0`, `NGSPICE_DD=1`, `NGSPICE_DD_METHOD=hub_ccc_v9`, `NGSPICE_NO_PARAREAL=1`, `NGSPICE_KLU_INC_REL=1.5e-3` | Super-large-scale (1M+ eqns) on 32–256c many-core servers (EPYC 9B45/9684X, Grace) |
| **`sls-gpu`** | `sls_gpu` | **Strict-Exact** (Apple SME2/Metal 4 & CUDA `fp64`) / **Exact-After-IR** (CUDA `fp32`/`ozaki`) | Inherits `sls-mc`, plus `NGSPICE_CUDA_MODE=fp32`, `NGSPICE_CUDA_TAIL_DENS=40` (when CUDA compiled in) or Apple Metal 4 + SME2 dense-tail (when Metal 4/SME2 compiled in) | Super-large-scale circuits with dense trailing Schur tail (`S >= 128`) on NVIDIA GPU or Apple Silicon |

### 5.3 Precedence Rules and Graceful Degradation

- **Deterministic Precedence**:
  `CLI (--opt-profile) / .option opt_profile` > `Explicit user environment variable` > `Profile preset default` > `Built-in default`
- Because `ngspice_opt_apply_profile()` applies preset defaults with `setenv(key, val, 0)` (never overwriting an already-set env var), power users can layer any single override on top of a profile:
  ```bash
  NGSPICE_KLU_INC_REL=0 ./src/ngspice --opt-profile=sls-mc -b deck.cir
  ```
- **Graceful Degradation**: If a profile requests a feature compiled out at build time (e.g., `fast-1t` with `NGSPICE_OPT_EXP_FAST=0`, `sls-manycore` with `NGSPICE_OPT_KLU_DD=0`, or `sls-gpu` on a CPU-only build), `opt_runtime.c` prints a single `[ngspice-opt]` notice to `stderr` and degrades cleanly to the nearest compiled-in profile (`std-1t` or `sls-mc`).

---

## 6. Complete Environment Variable and `.option` Reference

### 6.1 BSIM4 Device Evaluation, SIMD, Bypass, and Surrogates

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_BSIM4_SIMD` | `0\|1` (default `1`) | Master runtime toggle for BSIM4 AVX-512 / ARM64 NEON / SoA-12 SIMD |
| `NGSPICE_BSIM4_FP32` | `0\|1` (default `1` in `exp_fast`) | Toggle FP32 RHS-only BSIM4 evaluator |
| `NGSPICE_BSIM4_LUT` | `0\|1` (default `1` in `exp_fast`) | Toggle 2D Bicubic Hermite Digital LUT surrogate |
| `NGSPICE_NO_BLOCK_BYPASS` | `1` to disable | Disable 2-level stationary-voltage L1/L2 BSIM4 block bypass cache |
| `NGSPICE_AVX_BYPASS_TOL` | float | Override L1/L2 BSIM4 bypass voltage tolerance |
| `NGSPICE_NO_LANE_COMPACT` | `1` to disable | Disable active-lane compaction in SIMD BSIM4 packs |
| `NGSPICE_AVX_COMPACT_MAX` | int | Max active-lane count for SIMD lane compaction |
| `NGSPICE_TOPO_SORT` | `0\|1` | Enable/disable topological sorting of BSIM4 pack instances |
| `NGSPICE_NO_STEP0` / `NGSPICE_NO_STEP0_PRED` | `1` to disable | Disable Step0 delta-stamping (`stamp_mode=5`) or Step0 predictor |
| `NGSPICE_FP32_ALLOW_ANA` | `0\|1` | Allow FP32 RHS evaluator on analog (non-rail) BSIM4 devices in `exp_fast` |
| `NGSPICE_SC_FP32_ITERS` | int | Max FP32 iterations per step for switched-capacitor circuits |
| `NGSPICE_LUT_PEX_MIN_N` | int | Minimum circuit node count threshold for PEX digital LUT activation |
| `NGSPICE_EXP_DIG_BYPASS_TOL` / `NGSPICE_EXP_DIG_RAIL_TOL` | float | Digital-node bypass & rail-clamping voltage tolerances in `exp_fast` |
| `NGSPICE_NO_RAIL_CLAMP` | `1` to disable | Disable digital rail voltage clamping in `NIiter` (`exp_fast`) |

### 6.2 Multirate, Latency, and Truncation

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_MR_LATENT` / `NGSPICE_NO_MR_LATENT` | `0\|1` | Enable/disable per-instance quiescent MOSFET latent freeze |
| `NGSPICE_MR_LATENT_VTOL` / `_ITOL` / `_STREAK` | float / float / int | Voltage tol, current tol, and quiescent streak threshold for `mrLatent` |
| `NGSPICE_MR_LATENT_DIG_VTOL` / `_DIG_ITOL` | float | Relaxed digital-node `mrLatent` tolerances in `exp_fast` |
| `NGSPICE_MR_PACK` / `NGSPICE_NO_MR_PACK` | `0\|1` (default `1`) | Enable/disable multirate active-pack filtering |
| `NGSPICE_MR_TRUNC` / `NGSPICE_NO_MR_TRUNC` | `0\|1` (default `1`) | Enable/disable active-node/device multirate `CKTtrunc` |
| `NGSPICE_MR_DEFCAP` / `NGSPICE_NO_MR_DEFCAP` | `0\|1` (default `1`) | Enable/disable deferred nodal CAP integration |
| `NGSPICE_CAPMR_MAXSTEP` | float | Max timestep threshold for capacitor multirate history cache (`exp_fast`) |
| `NGSPICE_MR_COMPFAST` / `NGSPICE_NO_MR_COMPFAST` | `0\|1` | Enable/disable `COMPFAST` active-submatrix micro-stepping |
| `NGSPICE_MR_CF_{M,MIN_N,MAX_N,MAXFRAC,VTOL,EDGE_EPS,WAKE,STATS}` | tuning params | Fine-tuning & diagnostics for `COMPFAST` active-submatrix multirate |
| `NGSPICE_MR_STATS` / `NGSPICE_DIAG_REJ` | `1` to print | Print multirate latency/bypass and step-rejection diagnostics |

### 6.3 Linear Solvers (KLU, JIT, Domain Decomposition, Sparse)

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_NO_SPARSE_FLAT` | `1` to disable | Fall back from flat contiguous-CSC Sparse 1.3 to stock linked-list Sparse |
| `NGSPICE_NO_PAR_KLU` / `NGSPICE_NO_PARTIAL_KLU` | `1` to disable | Disable 3-tier parallel `KLU_refactor` or partial-block parallel refactor |
| `NGSPICE_NO_KLU_INC` / `NGSPICE_NO_KLU_IR` | `1` to disable | Disable Wave 3/3B incremental refactor or L2-banded iterative refinement |
| `NGSPICE_KLU_INC_{REL,REL_FORCE,AZ_REL,LX_REL,LX_ABS}` | float | Relative/absolute thresholds for incremental KLU column skip & separator delta |
| `NGSPICE_STRICT_IEEE_DIV` *(alias: `NGSPICE_KLU_STRICT_DIV`)* | `1` to enable | Force strict IEEE-754 division instead of reciprocal `ref_inv_udiag` multiply in `KLU_solve` |
| `NGSPICE_KLU_MAX_THREADS` / `NGSPICE_SPTRSV_THREADS` | int | Cap thread count for parallel `KLU_refactor` or wavefront `klu_sptrsv` |
| `NGSPICE_KLU_PROF` | `1` to enable | Print detailed per-phase KLU refactor/solve/IR/dense-tail timing profile |
| `NGSPICE_NO_KLU_JIT` / `NGSPICE_NO_KLU_LINFIRST` | `1` to disable | Disable Two-Tier KLU JIT/Flat-LU or Linear-First AMD ordering |
| `NGSPICE_KLU_FP32` | `0\|1` | Enable equilibrated FP32 LU + FP64 KCL delta-residual IR inside KLU JIT |
| `NGSPICE_KLU_LINFIRST_MIN_N` | int | Minimum matrix size for Linear-First AMD ordering |
| `NGSPICE_KLU_JIT_{FLAT_LU_KB,FLAT_SOLVE_KB,LX_REL,MIN_HOT,REL,STATS}` | int / float | Tier-A/B code-size cutoffs, incremental thresholds, and JIT telemetry |
| `NGSPICE_DD` / `NGSPICE_NO_DD` | `0\|1` | Force-enable or disable KLU Domain Decomposition |
| `NGSPICE_DD_METHOD` | `v1\|v8\|hub_ccc_v9` | Select DD solver (`v1` dense Schur, `v8` tree-KLU, `hub_ccc_v9` fused GMRES) |
| `NGSPICE_DD_{DOMAINS,MAX_SEP,HUB_DEG,GMRES_TOL,RELTOL,DROP,COARSE,COLORED,COLORS,TREE,PROBES,SPARSE_CAP,DIAG}` | tuning params | Subdomain count, hub tearing degree, GMRES voltage-norm tolerance, and diagnostics |

### 6.4 AC, Transient, PVT-VM, Parareal, MNA Compiler, and MSD

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_EXP_FAST` | `0\|1` (default `0`) | Global toggle for `exp_fast` mode (equivalent to `.option exp_fast=1`) |
| `NGSPICE_NO_FAST_AC` | `1` to disable | Disable batched 8-frequency SIMD AC solver (`ac_v8d`) |
| `NGSPICE_NO_CHORD` / `NGSPICE_TA_CHORD` / `NGSPICE_CHORD_STATS` | `0\|1` | Control Shamanskii/Chord Newton iterations & print Chord stats |
| `NGSPICE_SUPER_CHORD_{MAX,NONCON,I1_NC,NC_STREAK}` | int | Super-VLSI (`N >= 100k`) CTS clock-edge noncon chord reuse parameters |
| `NGSPICE_EXP_DIG_{RELTOL,VNTOL}` | float | Digital-node `NIconvTest` relative & absolute tolerances (`exp_fast`) |
| `NGSPICE_TRAN_CKPT_{IN,OUT}` / `NGSPICE_TRAN_TRACE` | path / `1` | Binary transient checkpoint load/save paths & iteration trace |
| `NGSPICE_NO_CIRC_STASH` / `NGSPICE_NO_PROBE_FAST` / `NGSPICE_PVT_PROF` | `1` | Disable PVT-VM 2048-LRU circuit stash / probe-only fast-path or print PVT profile |
| `NGSPICE_NO_PVT_PAR` / `NGSPICE_PVT_PAR_DIAG` | `1` | Disable fork-parallel `foreach` or print worker diagnostics |
| `NGSPICE_PARAREAL` / `NGSPICE_NO_PARAREAL` | `0\|1` | Force-enable or disable Fork-Parareal time-parallel transient |
| `NGSPICE_PARAREAL_{P,K,TOL,OVERLAP,COARSE_FAST,COARSE_RELTOL,DIAG}` | int / float | Time-slice count `P`, max iterations `K`, convergence tol, overlap, and coarse solver tuning |
| `NGSPICE_MNA_STATS` / `NGSPICE_SDM_{DIG_TAU,PASS_RLIM,RC_MASK}` | `1` / float | MNA RC/SPEF compiler telemetry and contraction thresholds |
| `NGSPICE_NO_MSD` / `NGSPICE_MS_LEAF_GATE` | `1` | Disable Liberty mixed-signal digital partitioner or toggle leaf-gate matching |
| `NGSPICE_SETUP_PROF` | `1` | Print parser/subckt/KLU setup breakdown |
| `NGSPICE_OSDI_DIR` / `OPENVAF` | path | Directory for compiled `.osdi` models / OpenVAF compiler path (Spectre compat) |

### 6.5 Topology, Threading, Affinity, and macOS QoS

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_AFFINITY_MODE` | `auto\|off\|ccd\|heal\|qos` (default `auto`) | Unified runtime control for CCD rebind, Linux thread affinity healing, and macOS QoS |
| `NGSPICE_LOAD_MAX_THREADS` | int | Cap OpenMP thread count during `CKTload` device evaluation |
| `NGSPICE_MT_DIAG` | `1` | Print live topology, thread-clamp, and OpenMP affinity diagnostics |
| `NGSPICE_NO_APPLE_SPTRSV_CLAMP` | `1` to disable | Bypass Apple Silicon large-core thread clamping in `klu_sptrsv` |
| `OMP_NUM_THREADS`, `OMP_PLACES`, `OMP_PROC_BIND` | OpenMP std | Standard OpenMP thread count & placement (`OMP_PROC_BIND=close` recommended) |
| `KMP_BLOCKTIME`, `OMP_WAIT_POLICY` | OpenMP std | `libomp` spin-wait blocktime (auto-tuned to 1 ms on macOS unless explicitly set) |

### 6.6 Hardware Accelerators (Apple SME2, Metal 4, NVIDIA CUDA)

| Variable | Values / Default | Purpose |
|---|---|---|
| `NGSPICE_NO_APPLE_SME2_KLU` | `1` to disable | Disable Apple SME2 FMOPA dense-tail KLU offload |
| `NGSPICE_SME2_{MAX_TAIL,MIN_COL_PCT,MIN_CUM_PCT}` | int / float | Tune trailing dense-tail window size & density thresholds |
| `NGSPICE_NO_APPLE_METAL_KLU` / `NGSPICE_NO_APPLE_METAL_LU` | `1` to disable | Disable Metal 4 GPU GEMM or hybrid CPU-SME2 + GPU-Metal blocked LU |
| `NGSPICE_METAL_{MAX_GPU_CORES,LU_GPU_PCT,HEAVY_DEN}` | int / float | Persistent-TG GPU core cap, CPU/GPU LU split %, and density threshold |
| `NGSPICE_NO_CUDA_KLU` / `NGSPICE_NO_CUDA_TRSV` | `1` to disable | Disable CUDA dense-tail KLU offload or GPU triangular solve |
| `NGSPICE_CUDA_MODE` | `tf32\|fp32\|ozaki\|fp64` (default `tf32` on `sm >= 8.0`, else `fp32`) | Select CUDA dense-tail precision (`tf32`/`fp32`+IR, cuBLAS 13+ Ozaki-II FP64, or native IEEE FP64) |
| `NGSPICE_CUDA_{MIN_TAIL,MAX_TAIL,TAIL_DENS}` | int (`512`, `6144`, `20`) | Min/max separator suffix dimension `S` and density % (blocks `< 512` cleanly auto-skip GPU to avoid tiny-tail overhead/instability) |
| `NGSPICE_CUDA_{OZAKI_BITS,SM_COUNT,NO_UM}` | int / `1` | Ozaki mantissa bits (48–96), `cublasSetSmCountTarget` SM cap, or disable Unified Memory zero-copy fast path |

### 6.7 Legacy Environment Variable Compatibility Aliases

`opt_runtime.c` reconciles all 7 legacy env-var naming and polarity differences automatically at startup:

| Canonical Unified Variable | Retained Legacy Alias(es) | Reconciliation Rule |
|---|---|---|
| `NGSPICE_BSIM4_FP32=0\|1` | `NGSPICE_NO_BSIM4_FP32`, `NGSPICE_NO_FP32_BSIM4` | Setting `=0` or either `NO_*=1` sets both `NO_*=1` uniformly on x86 & ARM64 |
| `NGSPICE_BSIM4_SIMD=0\|1` | `NGSPICE_NO_SIMD`, `NGSPICE_NO_AVX512`, `NGSPICE_NO_NEON` | Setting `=0` or any `NO_*=1` disables SIMD uniformly across both AVX-512 & ARM64 |
| `NGSPICE_MR_PACK=0\|1` | `NGSPICE_NO_MR_PACK` | `MR_PACK=0` and `NO_MR_PACK=1` stay synchronized |
| `NGSPICE_BSIM4_LUT=0\|1` | `NGSPICE_NO_BSIM4_LUT` | `BSIM4_LUT=0` sets `NO_BSIM4_LUT=1` |
| `NGSPICE_AFFINITY_MODE=auto\|off\|...` | `NGSPICE_NO_CCD_REBIND`, `NGSPICE_NO_ARM64_REBIND`, `NGSPICE_NO_APPLE_QOS` | `off`/`0` sets all three `NO_*=1` flags |
| `NGSPICE_DD`, `NGSPICE_PARAREAL`, `NGSPICE_MR_*` | `NGSPICE_NO_DD`, `NGSPICE_NO_PARAREAL`, `NGSPICE_NO_MR_*` | Explicit `NO_*=1` or `=0` always wins (fail-safe) |
| `NGSPICE_CUDA_MODE=fp32\|ozaki\|fp64` | `NGSPICE_CUDA_FP64_NATIVE` | `NGSPICE_CUDA_FP64_NATIVE=1` maps to `NGSPICE_CUDA_MODE=fp64` |

---

## 7. Compiler Flags, LTO/PGO, and Troubleshooting

### 7.1 Recommended Compiler Flags (GCC 15 and Apple Clang)

- **Important IEEE-754 FMA rule (`-ffp-contract=off`)**: Always include **`-ffp-contract=off`** alongside `-O3`! Unrestricted FMA contraction can alter KLU residual rounding and transient Newton step counts on sensitive mixed-signal/UIC circuits.
- **Linux GCC 15 (x86-64 Zen 4/5 or ARM64 N1X/Grace)**:
  ```bash
  CFLAGS="-O3 -mcpu=native -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"   # ARM64
  CFLAGS="-O3 -march=native -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"  # x86-64
  ```
- **macOS Apple Clang (Apple Silicon M1–M6)**:
  ```bash
  CFLAGS="-O3 -mcpu=native -fno-math-errno -fno-trapping-math -ffp-contract=off"
  ```

### 7.2 Two-Stage LTO + PGO Build Workflow

Profile-Guided Optimization (PGO) adds **5–12%** across BSIM4 evaluation, KLU refactor, and transient control loops:

```bash
BASE_CFLAGS="-O3 -mcpu=native -flto=auto -fno-math-errno -fno-trapping-math -ffp-contract=off"
PGO_DIR=/tmp/ngspice-pgo-data

# Stage 1: Instrumented build
mkdir -p build-pgo-gen && cd build-pgo-gen
../configure --with-platform=auto --without-x --with-readline=no --disable-debug \
             --enable-klu --enable-openmp --enable-xspice --enable-cider --enable-osdi \
             CFLAGS="$BASE_CFLAGS -fprofile-generate=$PGO_DIR" \
             LDFLAGS="-flto=auto -fprofile-generate=$PGO_DIR"
make -j"$(nproc)"

# Train on representative std + exp_fast + MT decks (using installed or local binary)
./src/ngspice --opt-profile=std-1t -b train_analog.cir
./src/ngspice --opt-profile=fast-1t -b train_mixed_signal.cir
OMP_NUM_THREADS=4 ./src/ngspice --opt-profile=mt-hybrid -b train_large.cir

# Stage 2: Profile-use LTO build (verify zero libgcov symbols afterward)
cd .. && mkdir -p build-pgo-use && cd build-pgo-use
../configure --with-platform=auto --without-x --with-readline=no --disable-debug \
             --enable-klu --enable-openmp --enable-xspice --enable-cider --enable-osdi \
             CFLAGS="$BASE_CFLAGS -fprofile-use=$PGO_DIR -fprofile-correction" \
             LDFLAGS="-flto=auto -fprofile-use=$PGO_DIR"
make -j"$(nproc)" && make install
```

### 7.3 Verifying Active Flags and Live Topology (`ngspice -v`)

Run `ngspice -v` to inspect the exact compiled Layer 1/2/3 flags and the live runtime `OptPlatformTopology` detected on your host:

```text
opt/universal build: Platform=PLAT_N1X  Core ARCH=[CORTEX_A725,CORTEX_X925]  Accel=[SME2=0,Metal4=0,CUDA=0]
  Opts: general=1 simd=1 exp_fast=1 klu_par=1 klu_jit=1 klu_dd=1 dense_tail=1 gpu=0 pvt_vm=1 par_foreach=1 parareal=1 mna=1 msd=1 topo=1
  Live Topology: PLAT_N1X (cores=20 big=10 primary_llc_big=5 hybrid=1 NPS1 nodes=1)
```

Run `ngspice --list-opt-profiles` to print all 8 task profiles and their aliases at any time.

### 7.4 Overriding Individual Knobs and Troubleshooting

- **Isolating a numerical discrepancy**: Run with `--opt-profile=strict` first. If `strict` matches golden and `std-1t` or `fast-1t` differs, bisect by overriding individual knobs (e.g., `NGSPICE_NO_KLU_JIT=1`, `NGSPICE_BSIM4_SIMD=0`, `NGSPICE_NO_CHORD=1`, `NGSPICE_STRICT_IEEE_DIV=1`).
- **Debugging multi-core placement on hybrid or NUMA systems**: Set `NGSPICE_MT_DIAG=1` to print the probed core ranking, active `NPSx` NUMA nodes, and per-phase thread clamps. On Linux hybrid CPUs (like N1X), pin big cores in cluster order using `OMP_PLACES` + `OMP_PROC_BIND=close` (e.g., `OMP_PLACES="{15},{16},{17},{18},{19},{5},{6},{7},{8},{9}"` for `10t`).
- **Disabling `exp_fast` completely in production builds**: Configure with `--disable-opt-exp-fast`. Both `.option exp_fast` and all surrogate paths (`bsim4-lut`, `bsim4-fp32`, `mna-compiler`, `msd-liberty`) are cleanly compiled out, and `--opt-profile=fast-1t` automatically degrades to `std-1t` with a diagnostic notice.
- **Headless Linux builds without GNU Readline or X11**: Pass `--without-x --with-readline=no` to `./configure`.
