/*
 * opt_config.h -- 3-Layer Orthogonal Build Configuration for opt/universal
 *
 * Layer 1 -- Core Microarchitecture & Accelerator ISA (ARCH_* and ACCEL_*):
 *   Identifies ONLY CPU core microarchitectures and accelerator ISAs (never
 *   SoC marketing names) and NEVER forces an optimization feature ON by itself.
 *
 *   CPU Cores (--with-arch=... or derived from --with-platform=...):
 *     ARCH_PORTABLE
 *     ARCH_X86_AVX2, ARCH_X86_AVX512, ARCH_ZEN4, ARCH_ZEN5
 *     ARCH_ARM64_NEON, ARCH_ARM64_SVE2, ARCH_CORTEX_A725, ARCH_CORTEX_X925
 *     ARCH_APPLE_ICESTORM, ARCH_APPLE_FIRESTORM,
 *     ARCH_APPLE_EFFICIENCY, ARCH_APPLE_PERFORMANCE, ARCH_APPLE_SUPER
 *
 *   Accelerators (--enable-accel-{sme2,metal4,cuda}):
 *     ACCEL_APPLE_SME2, ACCEL_APPLE_METAL4, ACCEL_CUDA_SM
 *
 * Layer 2 -- Platform Topology Descriptor IDs (PLAT_*):
 *   Composes Layer 1 cores into clusters/caches/NUMA domains (runtime topology
 *   discovery via libhwloc / Linux sysfs / macOS sysctl overrides at startup).
 *     PLAT_GENERIC, PLAT_EPYC_9B45, PLAT_EPYC_9684X, PLAT_RYZEN_9955HX,
 *     PLAT_RYZEN_7940HX, PLAT_XEON_E5_1650V4, PLAT_N1X, PLAT_APPLE_M1,
 *     PLAT_APPLE_M6, PLAT_GRACE_72C
 *
 * Layer 3 -- Platform-Agnostic Feature Flags (NGSPICE_OPT_*):
 *   All 24 orthogonal feature toggles (--enable-opt-* / --disable-opt-*).
 *   Hardware-specialized kernels are gated by:
 *     NGSPICE_OPT_<FEATURE> && ARCH_<CAP> (or ACCEL_<CAP>)
 *   Guarantee: NGSPICE_OPT_SIMD=0 compiles 100% scalar on EVERY ARCH_* and PLAT_*.
 */
#ifndef NGSPICE_OPT_CONFIG_H
#define NGSPICE_OPT_CONFIG_H

/* =========================================================================
 * Compiler / OS Capability Predicates (ISO C99-safe, zero expansion-to-defined)
 * ========================================================================= */
#if defined(__APPLE__)
#  define NG_COMPILER_IS_APPLE 1
#else
#  define NG_COMPILER_IS_APPLE 0
#endif

#if defined(__linux__)
#  define NG_COMPILER_IS_LINUX 1
#else
#  define NG_COMPILER_IS_LINUX 0
#endif

#if defined(_WIN32)
#  define NG_COMPILER_IS_WIN32 1
#else
#  define NG_COMPILER_IS_WIN32 0
#endif

#if defined(__AVX512F__) && defined(__GNUC__)
#  define NG_COMPILER_HAS_AVX512 1
#else
#  define NG_COMPILER_HAS_AVX512 0
#endif

#if defined(__AVX2__)
#  define NG_COMPILER_HAS_AVX2 1
#else
#  define NG_COMPILER_HAS_AVX2 0
#endif

#if defined(__aarch64__)
#  define NG_COMPILER_IS_AARCH64 1
#else
#  define NG_COMPILER_IS_AARCH64 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#  define NG_COMPILER_HAS_NEON 1
#else
#  define NG_COMPILER_HAS_NEON 0
#endif

#if defined(__ARM_FEATURE_SVE)
#  define NG_COMPILER_HAS_SVE 1
#else
#  define NG_COMPILER_HAS_SVE 0
#endif

#if defined(__APPLE__) && defined(__ARM_FEATURE_SME2) && defined(__ARM_FEATURE_LOCALLY_STREAMING)
#  define NG_COMPILER_HAS_SME2 1
#else
#  define NG_COMPILER_HAS_SME2 0
#endif

#if defined(KLU)
#  define NG_BUILD_HAS_KLU 1
#else
#  define NG_BUILD_HAS_KLU 0
#endif

#if defined(USE_OMP)
#  define NG_BUILD_HAS_OMP 1
#else
#  define NG_BUILD_HAS_OMP 0
#endif

#if defined(XSPICE)
#  define NG_BUILD_HAS_XSPICE 1
#else
#  define NG_BUILD_HAS_XSPICE 0
#endif

/* =========================================================================
 * Layer 2 -- Platform Topology Identifiers (PLAT_*)
 * ========================================================================= */
#define PLAT_GENERIC         0
#define PLAT_EPYC_9B45       1
#define PLAT_EPYC_9684X      2
#define PLAT_RYZEN_9955HX    3
#define PLAT_RYZEN_7940HX    4
#define PLAT_XEON_E5_1650V4  5
#define PLAT_N1X             6
#define PLAT_APPLE_M1        7
#define PLAT_APPLE_M6        8
#define PLAT_GRACE_72C       9

#ifndef NGSPICE_DEFAULT_PLATFORM
#  ifdef CONFIG_DEFAULT_PLATFORM
#    define NGSPICE_DEFAULT_PLATFORM CONFIG_DEFAULT_PLATFORM
#  else
#    define NGSPICE_DEFAULT_PLATFORM PLAT_GENERIC
#  endif
#endif

/* =========================================================================
 * Layer 1 -- Core Microarchitecture Flags (ARCH_*)
 * ========================================================================= */
#if defined(CONFIG_ARCH_PORTABLE) || defined(CONFIG_ARCH_X86_AVX2) || \
    defined(CONFIG_ARCH_X86_AVX512) || defined(CONFIG_ARCH_ZEN4) || \
    defined(CONFIG_ARCH_ZEN5) || defined(CONFIG_ARCH_ARM64_NEON) || \
    defined(CONFIG_ARCH_ARM64_SVE2) || defined(CONFIG_ARCH_CORTEX_A725) || \
    defined(CONFIG_ARCH_CORTEX_X925) || defined(CONFIG_ARCH_APPLE_ICESTORM) || \
    defined(CONFIG_ARCH_APPLE_FIRESTORM) || defined(CONFIG_ARCH_APPLE_EFFICIENCY) || \
    defined(CONFIG_ARCH_APPLE_PERFORMANCE) || defined(CONFIG_ARCH_APPLE_SUPER)
#  define NG_HAVE_CONFIG_ARCH 1
#else
#  define NG_HAVE_CONFIG_ARCH 0
#endif

#ifndef ARCH_PORTABLE
#  ifdef CONFIG_ARCH_PORTABLE
#    define ARCH_PORTABLE CONFIG_ARCH_PORTABLE
#  elif !NG_HAVE_CONFIG_ARCH && !NG_COMPILER_HAS_AVX512 && !NG_COMPILER_HAS_AVX2 && !NG_COMPILER_HAS_NEON
#    define ARCH_PORTABLE 1
#  else
#    define ARCH_PORTABLE 0
#  endif
#endif

#ifndef ARCH_X86_AVX2
#  ifdef CONFIG_ARCH_X86_AVX2
#    define ARCH_X86_AVX2 CONFIG_ARCH_X86_AVX2
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_AVX2 && !NG_COMPILER_HAS_AVX512
#    define ARCH_X86_AVX2 1
#  else
#    define ARCH_X86_AVX2 0
#  endif
#endif

#ifndef ARCH_X86_AVX512
#  ifdef CONFIG_ARCH_X86_AVX512
#    define ARCH_X86_AVX512 CONFIG_ARCH_X86_AVX512
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_AVX512
#    define ARCH_X86_AVX512 1
#  else
#    define ARCH_X86_AVX512 0
#  endif
#endif

#ifndef ARCH_ZEN4
#  ifdef CONFIG_ARCH_ZEN4
#    define ARCH_ZEN4 CONFIG_ARCH_ZEN4
#  else
#    define ARCH_ZEN4 0
#  endif
#endif

#ifndef ARCH_ZEN5
#  ifdef CONFIG_ARCH_ZEN5
#    define ARCH_ZEN5 CONFIG_ARCH_ZEN5
#  else
#    define ARCH_ZEN5 0
#  endif
#endif

#ifndef ARCH_ARM64_NEON
#  ifdef CONFIG_ARCH_ARM64_NEON
#    define ARCH_ARM64_NEON CONFIG_ARCH_ARM64_NEON
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_NEON && !NG_COMPILER_IS_APPLE && !NG_COMPILER_HAS_SVE
#    define ARCH_ARM64_NEON 1
#  else
#    define ARCH_ARM64_NEON 0
#  endif
#endif

#ifndef ARCH_ARM64_SVE2
#  ifdef CONFIG_ARCH_ARM64_SVE2
#    define ARCH_ARM64_SVE2 CONFIG_ARCH_ARM64_SVE2
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_NEON && !NG_COMPILER_IS_APPLE && NG_COMPILER_HAS_SVE
#    define ARCH_ARM64_SVE2 1
#  else
#    define ARCH_ARM64_SVE2 0
#  endif
#endif

#ifndef ARCH_CORTEX_A725
#  ifdef CONFIG_ARCH_CORTEX_A725
#    define ARCH_CORTEX_A725 CONFIG_ARCH_CORTEX_A725
#  else
#    define ARCH_CORTEX_A725 0
#  endif
#endif

#ifndef ARCH_CORTEX_X925
#  ifdef CONFIG_ARCH_CORTEX_X925
#    define ARCH_CORTEX_X925 CONFIG_ARCH_CORTEX_X925
#  else
#    define ARCH_CORTEX_X925 0
#  endif
#endif

#ifndef ARCH_APPLE_ICESTORM
#  ifdef CONFIG_ARCH_APPLE_ICESTORM
#    define ARCH_APPLE_ICESTORM CONFIG_ARCH_APPLE_ICESTORM
#  else
#    define ARCH_APPLE_ICESTORM 0
#  endif
#endif

#ifndef ARCH_APPLE_FIRESTORM
#  ifdef CONFIG_ARCH_APPLE_FIRESTORM
#    define ARCH_APPLE_FIRESTORM CONFIG_ARCH_APPLE_FIRESTORM
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_NEON && NG_COMPILER_IS_APPLE && !NG_COMPILER_HAS_SME2
#    define ARCH_APPLE_FIRESTORM 1
#  else
#    define ARCH_APPLE_FIRESTORM 0
#  endif
#endif

#ifndef ARCH_APPLE_EFFICIENCY
#  ifdef CONFIG_ARCH_APPLE_EFFICIENCY
#    define ARCH_APPLE_EFFICIENCY CONFIG_ARCH_APPLE_EFFICIENCY
#  else
#    define ARCH_APPLE_EFFICIENCY 0
#  endif
#endif

#ifndef ARCH_APPLE_PERFORMANCE
#  ifdef CONFIG_ARCH_APPLE_PERFORMANCE
#    define ARCH_APPLE_PERFORMANCE CONFIG_ARCH_APPLE_PERFORMANCE
#  else
#    define ARCH_APPLE_PERFORMANCE 0
#  endif
#endif

#ifndef ARCH_APPLE_SUPER
#  ifdef CONFIG_ARCH_APPLE_SUPER
#    define ARCH_APPLE_SUPER CONFIG_ARCH_APPLE_SUPER
#  elif !NG_HAVE_CONFIG_ARCH && NG_COMPILER_HAS_NEON && NG_COMPILER_IS_APPLE && NG_COMPILER_HAS_SME2
#    define ARCH_APPLE_SUPER 1
#  else
#    define ARCH_APPLE_SUPER 0
#  endif
#endif

/* =========================================================================
 * Layer 1 -- Orthogonal Accelerator ISAs (ACCEL_*)
 * ========================================================================= */
#ifndef ACCEL_APPLE_SME2
#  ifdef APPLE_OPT_SME2
#    define ACCEL_APPLE_SME2 APPLE_OPT_SME2
#  elif defined(CONFIG_ACCEL_APPLE_SME2)
#    define ACCEL_APPLE_SME2 CONFIG_ACCEL_APPLE_SME2
#  elif NG_COMPILER_HAS_SME2 && (ARCH_APPLE_SUPER || ARCH_APPLE_PERFORMANCE)
#    define ACCEL_APPLE_SME2 1
#  else
#    define ACCEL_APPLE_SME2 0
#  endif
#endif

#ifndef ACCEL_APPLE_METAL4
#  ifdef CONFIG_ACCEL_APPLE_METAL4
#    define ACCEL_APPLE_METAL4 CONFIG_ACCEL_APPLE_METAL4
#  elif NG_COMPILER_IS_APPLE && NG_COMPILER_IS_AARCH64 && (ARCH_APPLE_SUPER || ARCH_APPLE_PERFORMANCE)
#    define ACCEL_APPLE_METAL4 1
#  else
#    define ACCEL_APPLE_METAL4 0
#  endif
#endif

#ifndef ACCEL_CUDA_SM
#  ifdef CONFIG_ACCEL_CUDA_SM
#    define ACCEL_CUDA_SM CONFIG_ACCEL_CUDA_SM
#  elif defined(CONFIG_OPT_CUDA)
#    define ACCEL_CUDA_SM CONFIG_OPT_CUDA
#  else
#    define ACCEL_CUDA_SM 0
#  endif
#endif

/* =========================================================================
 * Derived Layer 1 Capability Macros
 * ========================================================================= */
#define ARCH_X86_ANY_AVX512     (ARCH_ZEN4 || ARCH_ZEN5 || ARCH_X86_AVX512)
#define ARCH_APPLE_LARGE_ANY    (ARCH_APPLE_FIRESTORM || ARCH_APPLE_SUPER || ARCH_APPLE_PERFORMANCE)
#define ARCH_APPLE_ANY          (ARCH_APPLE_LARGE_ANY || ARCH_APPLE_ICESTORM || ARCH_APPLE_EFFICIENCY)
#define ARCH_ARM64_ANY          (ARCH_CORTEX_X925 || ARCH_CORTEX_A725 || ARCH_ARM64_SVE2 || ARCH_ARM64_NEON || ARCH_APPLE_ANY)

#define ARCH_HAS_AVX512         (ARCH_X86_ANY_AVX512 && NG_COMPILER_HAS_AVX512)
#define ARCH_HAS_NATIVE_512B    (ARCH_HAS_AVX512 && ARCH_ZEN5)
#define ARCH_HAS_AVX2           ((ARCH_X86_ANY_AVX512 || ARCH_X86_AVX2) && NG_COMPILER_HAS_AVX2)
#define ARCH_HAS_NEON           (ARCH_ARM64_ANY && NG_COMPILER_HAS_NEON)
#define ARCH_HAS_6X128_PIPES    (ARCH_HAS_NEON && ARCH_CORTEX_X925)
#define ARCH_HAS_4X128_PIPES    (ARCH_HAS_NEON && (ARCH_APPLE_LARGE_ANY || ARCH_ARM64_SVE2))
#define ARCH_HAS_2X128_PIPES    (ARCH_HAS_NEON && (ARCH_CORTEX_A725 || ARCH_APPLE_ICESTORM || ARCH_APPLE_EFFICIENCY || ARCH_ARM64_NEON))
#define ARCH_HAS_SVE_FEXPA      (ARCH_HAS_NEON && (ARCH_CORTEX_X925 || ARCH_CORTEX_A725 || ARCH_ARM64_SVE2) && NG_COMPILER_HAS_SVE)

#define ACCEL_HAS_SME2          (ACCEL_APPLE_SME2 && NG_COMPILER_HAS_SME2)
#define ACCEL_HAS_METAL4        (ACCEL_APPLE_METAL4 && NG_COMPILER_IS_APPLE && NG_COMPILER_IS_AARCH64)
#define ACCEL_HAS_CUDA          (ACCEL_CUDA_SM)

/* Multi-core-class binary predicate (true when >= 2 distinct core microarchitectures are compiled in) */
#define ARCH_IS_MULTI_CORE_CLASS \
    (((ARCH_CORTEX_X925) + (ARCH_CORTEX_A725) + (ARCH_APPLE_FIRESTORM) + (ARCH_APPLE_ICESTORM) + \
      (ARCH_APPLE_SUPER) + (ARCH_APPLE_PERFORMANCE) + (ARCH_APPLE_EFFICIENCY)) > 1)

#define ARCH_OS_APPLE           NG_COMPILER_IS_APPLE
#define ARCH_OS_LINUX           NG_COMPILER_IS_LINUX
#define ARCH_OS_WIN32           NG_COMPILER_IS_WIN32

/* =========================================================================
 * Layer 3 -- Platform-Agnostic Feature Flags (24 NGSPICE_OPT_* Toggles)
 * ========================================================================= */

/* 1. Master portable optimization baseline */
#ifndef NGSPICE_OPT_GENERAL
#  ifdef CONFIG_OPT_GENERAL
#    define NGSPICE_OPT_GENERAL CONFIG_OPT_GENERAL
#  else
#    define NGSPICE_OPT_GENERAL 1
#  endif
#endif

/* 2. Master SIMD toggle (0 => 100% scalar on EVERY ARCH_* and PLAT_*) */
#ifndef NGSPICE_OPT_SIMD
#  ifdef CONFIG_OPT_SIMD
#    define NGSPICE_OPT_SIMD CONFIG_OPT_SIMD
#  else
#    define NGSPICE_OPT_SIMD 1
#  endif
#endif

/* 3. Experimental fast mixed-signal mode (.option exp_fast / NGSPICE_EXP_FAST) */
#ifndef NGSPICE_OPT_EXP_FAST
#  ifdef CONFIG_OPT_EXP_FAST
#    define NGSPICE_OPT_EXP_FAST CONFIG_OPT_EXP_FAST
#  else
#    define NGSPICE_OPT_EXP_FAST NGSPICE_OPT_GENERAL
#  endif
#endif

/* 4. BSIM4 2D Bicubic Hermite Digital LUT surrogate */
#ifndef NGSPICE_OPT_BSIM4_LUT
#  ifdef CONFIG_OPT_BSIM4_LUT
#    define NGSPICE_OPT_BSIM4_LUT CONFIG_OPT_BSIM4_LUT
#  else
#    define NGSPICE_OPT_BSIM4_LUT NGSPICE_OPT_EXP_FAST
#  endif
#endif
#if NGSPICE_OPT_BSIM4_LUT && !NGSPICE_OPT_EXP_FAST
#  undef NGSPICE_OPT_BSIM4_LUT
#  define NGSPICE_OPT_BSIM4_LUT 0
#endif

/* 5. BSIM4 FP32 RHS-only evaluator */
#ifndef NGSPICE_OPT_BSIM4_FP32
#  ifdef CONFIG_OPT_BSIM4_FP32
#    define NGSPICE_OPT_BSIM4_FP32 CONFIG_OPT_BSIM4_FP32
#  else
#    define NGSPICE_OPT_BSIM4_FP32 NGSPICE_OPT_EXP_FAST
#  endif
#endif
#if NGSPICE_OPT_BSIM4_FP32 && !NGSPICE_OPT_EXP_FAST
#  undef NGSPICE_OPT_BSIM4_FP32
#  define NGSPICE_OPT_BSIM4_FP32 0
#endif

/* 6. BSIM4 multi-rate latent freeze & Step0 delta-stamp */
#ifndef NGSPICE_OPT_BSIM4_MRLATENT
#  ifdef CONFIG_OPT_BSIM4_MRLATENT
#    define NGSPICE_OPT_BSIM4_MRLATENT CONFIG_OPT_BSIM4_MRLATENT
#  else
#    define NGSPICE_OPT_BSIM4_MRLATENT NGSPICE_OPT_GENERAL
#  endif
#endif

/* 7. BSIM4 OpenMP gather stamping mode (b4v{5,6}_omp_gather.h) */
#ifndef NGSPICE_OPT_BSIM4_OMP_GATHER
#  ifdef CONFIG_OPT_BSIM4_OMP_GATHER
#    define NGSPICE_OPT_BSIM4_OMP_GATHER CONFIG_OPT_BSIM4_OMP_GATHER
#  else
#    define NGSPICE_OPT_BSIM4_OMP_GATHER NGSPICE_OPT_GENERAL
#  endif
#endif

/* 8. Fast passive/behavioral devices & unified CKTload */
#ifndef NGSPICE_OPT_FAST_DEVICES
#  ifdef CONFIG_OPT_FAST_DEVICES
#    define NGSPICE_OPT_FAST_DEVICES CONFIG_OPT_FAST_DEVICES
#  else
#    define NGSPICE_OPT_FAST_DEVICES NGSPICE_OPT_GENERAL
#  endif
#endif

/* 9. Batched multi-frequency AC solver (requires KLU) */
#ifndef NGSPICE_OPT_AC_BATCH
#  ifdef CONFIG_OPT_AC_BATCH
#    define NGSPICE_OPT_AC_BATCH CONFIG_OPT_AC_BATCH
#  else
#    define NGSPICE_OPT_AC_BATCH (NGSPICE_OPT_GENERAL && NG_BUILD_HAS_KLU)
#  endif
#endif
#if NGSPICE_OPT_AC_BATCH && !NG_BUILD_HAS_KLU
#  undef NGSPICE_OPT_AC_BATCH
#  define NGSPICE_OPT_AC_BATCH 0
#endif

/* 10. Fast transient engine (LTI-BDF2, TA-Pred/ZR-Ctrl, active trunc, Chord, ckpt) */
#ifndef NGSPICE_OPT_FAST_TRAN
#  ifdef CONFIG_OPT_FAST_TRAN
#    define NGSPICE_OPT_FAST_TRAN CONFIG_OPT_FAST_TRAN
#  else
#    define NGSPICE_OPT_FAST_TRAN NGSPICE_OPT_GENERAL
#  endif
#endif

/* 11. Flat contiguous-CSC Sparse 1.3 solver */
#ifndef NGSPICE_OPT_SPARSE_FLAT
#  ifdef CONFIG_OPT_SPARSE_FLAT
#    define NGSPICE_OPT_SPARSE_FLAT CONFIG_OPT_SPARSE_FLAT
#  else
#    define NGSPICE_OPT_SPARSE_FLAT NGSPICE_OPT_GENERAL
#  endif
#endif

/* 12. Parallel KLU refactor, Wave 3/3B, klu_sptrsv, 64-band IR/Chord (requires KLU & OMP) */
#ifndef NGSPICE_OPT_KLU_PAR
#  ifdef CONFIG_OPT_KLU_PAR
#    define NGSPICE_OPT_KLU_PAR CONFIG_OPT_KLU_PAR
#  else
#    define NGSPICE_OPT_KLU_PAR (NGSPICE_OPT_GENERAL && NG_BUILD_HAS_KLU && NG_BUILD_HAS_OMP)
#  endif
#endif
#if NGSPICE_OPT_KLU_PAR && !(NG_BUILD_HAS_KLU && NG_BUILD_HAS_OMP)
#  undef NGSPICE_OPT_KLU_PAR
#  define NGSPICE_OPT_KLU_PAR 0
#endif

/* 13. Two-tier KLU runtime JIT & Flat-LU (requires KLU) */
#ifndef NGSPICE_OPT_KLU_JIT
#  ifdef CONFIG_OPT_KLU_JIT
#    define NGSPICE_OPT_KLU_JIT CONFIG_OPT_KLU_JIT
#  else
#    define NGSPICE_OPT_KLU_JIT (NGSPICE_OPT_GENERAL && NG_BUILD_HAS_KLU)
#  endif
#endif
#if NGSPICE_OPT_KLU_JIT && !NG_BUILD_HAS_KLU
#  undef NGSPICE_OPT_KLU_JIT
#  define NGSPICE_OPT_KLU_JIT 0
#endif

/* 14. N-Way Schur Domain Decomposition & Hub-CCC V8/V9 GMRES (requires KLU & OMP) */
#ifndef NGSPICE_OPT_KLU_DD
#  ifdef CONFIG_OPT_KLU_DD
#    define NGSPICE_OPT_KLU_DD CONFIG_OPT_KLU_DD
#  else
#    define NGSPICE_OPT_KLU_DD (NGSPICE_OPT_GENERAL && NG_BUILD_HAS_KLU && NG_BUILD_HAS_OMP)
#  endif
#endif
#if NGSPICE_OPT_KLU_DD && !(NG_BUILD_HAS_KLU && NG_BUILD_HAS_OMP)
#  undef NGSPICE_OPT_KLU_DD
#  define NGSPICE_OPT_KLU_DD 0
#endif

/* 15. Dense-tail trailing Schur host orchestrator & KLUDenseTailOps (requires KLU) */
#ifndef NGSPICE_OPT_KLU_DENSE_TAIL
#  ifdef CONFIG_OPT_KLU_DENSE_TAIL
#    define NGSPICE_OPT_KLU_DENSE_TAIL CONFIG_OPT_KLU_DENSE_TAIL
#  else
#    define NGSPICE_OPT_KLU_DENSE_TAIL NGSPICE_OPT_KLU_PAR
#  endif
#endif
#if NGSPICE_OPT_KLU_DENSE_TAIL && !NG_BUILD_HAS_KLU
#  undef NGSPICE_OPT_KLU_DENSE_TAIL
#  define NGSPICE_OPT_KLU_DENSE_TAIL 0
#endif

/* 16. GPU backend dispatch inside KLUDenseTailOps (requires KLU_DENSE_TAIL) */
#ifndef NGSPICE_OPT_KLU_GPU_OFFLOAD
#  ifdef CONFIG_OPT_KLU_GPU_OFFLOAD
#    define NGSPICE_OPT_KLU_GPU_OFFLOAD CONFIG_OPT_KLU_GPU_OFFLOAD
#  else
#    define NGSPICE_OPT_KLU_GPU_OFFLOAD (NGSPICE_OPT_KLU_DENSE_TAIL && (ACCEL_HAS_CUDA || ACCEL_HAS_METAL4))
#  endif
#endif
#if NGSPICE_OPT_KLU_GPU_OFFLOAD && !NGSPICE_OPT_KLU_DENSE_TAIL
#  undef NGSPICE_OPT_KLU_GPU_OFFLOAD
#  define NGSPICE_OPT_KLU_GPU_OFFLOAD 0
#endif

/* 17. PVT-VM compiled-circuit stash, probe-only output, warm DCOP */
#ifndef NGSPICE_OPT_PVT_VM
#  ifdef CONFIG_OPT_PVT_VM
#    define NGSPICE_OPT_PVT_VM CONFIG_OPT_PVT_VM
#  else
#    define NGSPICE_OPT_PVT_VM NGSPICE_OPT_GENERAL
#  endif
#endif

/* 18. Fork-parallel PVT foreach (requires POSIX & OMP) */
#ifndef NGSPICE_OPT_PAR_FOREACH
#  ifdef CONFIG_OPT_PAR_FOREACH
#    define NGSPICE_OPT_PAR_FOREACH CONFIG_OPT_PAR_FOREACH
#  else
#    define NGSPICE_OPT_PAR_FOREACH (NGSPICE_OPT_GENERAL && !NG_COMPILER_IS_WIN32 && NG_BUILD_HAS_OMP)
#  endif
#endif
#if NGSPICE_OPT_PAR_FOREACH && (NG_COMPILER_IS_WIN32 || !NG_BUILD_HAS_OMP)
#  undef NGSPICE_OPT_PAR_FOREACH
#  define NGSPICE_OPT_PAR_FOREACH 0
#endif

/* 19. Fork-Parareal time-parallel transient (requires POSIX & OMP) */
#ifndef NGSPICE_OPT_PARAREAL
#  ifdef CONFIG_OPT_PARAREAL
#    define NGSPICE_OPT_PARAREAL CONFIG_OPT_PARAREAL
#  else
#    define NGSPICE_OPT_PARAREAL (NGSPICE_OPT_GENERAL && !NG_COMPILER_IS_WIN32 && NG_BUILD_HAS_OMP)
#  endif
#endif
#if NGSPICE_OPT_PARAREAL && (NG_COMPILER_IS_WIN32 || !NG_BUILD_HAS_OMP)
#  undef NGSPICE_OPT_PARAREAL
#  define NGSPICE_OPT_PARAREAL 0
#endif

/* 20. Pre-execution RC/SPEF netlist contraction (mna_compiler) */
#ifndef NGSPICE_OPT_MNA_COMPILER
#  ifdef CONFIG_OPT_MNA_COMPILER
#    define NGSPICE_OPT_MNA_COMPILER CONFIG_OPT_MNA_COMPILER
#  else
#    define NGSPICE_OPT_MNA_COMPILER NGSPICE_OPT_EXP_FAST
#  endif
#endif

/* 21. Liberty std-cell-to-XSPICE digital partitioner (requires XSPICE) */
#ifndef NGSPICE_OPT_MSD_LIBERTY
#  ifdef CONFIG_OPT_MSD_LIBERTY
#    define NGSPICE_OPT_MSD_LIBERTY CONFIG_OPT_MSD_LIBERTY
#  else
#    define NGSPICE_OPT_MSD_LIBERTY (NGSPICE_OPT_EXP_FAST && NG_BUILD_HAS_XSPICE)
#  endif
#endif
#if NGSPICE_OPT_MSD_LIBERTY && !NG_BUILD_HAS_XSPICE
#  undef NGSPICE_OPT_MSD_LIBERTY
#  define NGSPICE_OPT_MSD_LIBERTY 0
#endif

/* 22. Runtime topology discovery, CCD/NUMA rebind, affinity heal, QoS, spin-wait */
#ifndef NGSPICE_OPT_TOPOLOGY_AFFINITY
#  ifdef CONFIG_OPT_TOPOLOGY_AFFINITY
#    define NGSPICE_OPT_TOPOLOGY_AFFINITY CONFIG_OPT_TOPOLOGY_AFFINITY
#  else
#    define NGSPICE_OPT_TOPOLOGY_AFFINITY NGSPICE_OPT_GENERAL
#  endif
#endif

/* 23. Native Spectre (.scs) parser & OSDI compatibility */
#ifndef NGSPICE_OPT_SPECTRE
#  ifdef CONFIG_OPT_SPECTRE
#    define NGSPICE_OPT_SPECTRE CONFIG_OPT_SPECTRE
#  else
#    define NGSPICE_OPT_SPECTRE 1
#  endif
#endif

/* 24. Explicit PDK precompiler (--precompile / .uselib binary cache) */
#ifndef NGSPICE_OPT_NGLIB_CACHE
#  ifdef CONFIG_OPT_NGLIB_CACHE
#    define NGSPICE_OPT_NGLIB_CACHE CONFIG_OPT_NGLIB_CACHE
#  else
#    define NGSPICE_OPT_NGLIB_CACHE (NGSPICE_OPT_GENERAL && !NG_COMPILER_IS_WIN32)
#  endif
#endif
#if NGSPICE_OPT_NGLIB_CACHE && NG_COMPILER_IS_WIN32
#  undef NGSPICE_OPT_NGLIB_CACHE
#  define NGSPICE_OPT_NGLIB_CACHE 0
#endif

/* =========================================================================
 * Transition Aliases (keep all existing call sites compiling cleanly while
 * Wave U2 migrates each subsystem to explicit NGSPICE_OPT_* && ARCH_/ACCEL_)
 * ========================================================================= */
#ifndef NGSPICE_OPT_ZEN4
#  define NGSPICE_OPT_ZEN4 (NGSPICE_OPT_SIMD && ARCH_HAS_AVX512)
#elif NGSPICE_OPT_ZEN4 && !(NGSPICE_OPT_SIMD && NG_COMPILER_HAS_AVX512)
#  undef NGSPICE_OPT_ZEN4
#  define NGSPICE_OPT_ZEN4 0
#endif

#ifndef NGSPICE_OPT_APPLE
#  define NGSPICE_OPT_APPLE (NGSPICE_OPT_SIMD && ARCH_HAS_NEON)
#elif NGSPICE_OPT_APPLE && !(NGSPICE_OPT_SIMD && NG_COMPILER_HAS_NEON)
#  undef NGSPICE_OPT_APPLE
#  define NGSPICE_OPT_APPLE 0
#endif

#ifndef NGSPICE_OPT_ARM64
#  define NGSPICE_OPT_ARM64 NGSPICE_OPT_APPLE
#elif NGSPICE_OPT_ARM64 && !NGSPICE_OPT_APPLE
#  undef NGSPICE_OPT_ARM64
#  define NGSPICE_OPT_ARM64 0
#endif

#ifndef NGSPICE_OPT_BSIM4_SIMD
#  define NGSPICE_OPT_BSIM4_SIMD (NGSPICE_OPT_SIMD && (ARCH_HAS_AVX512 || ARCH_HAS_NEON))
#endif

#ifndef NGSPICE_OPT_APPLE_SME2
#  define NGSPICE_OPT_APPLE_SME2 (NGSPICE_OPT_KLU_DENSE_TAIL && ACCEL_HAS_SME2)
#elif NGSPICE_OPT_APPLE_SME2 && !(NGSPICE_OPT_KLU_DENSE_TAIL && NG_COMPILER_HAS_SME2)
#  undef NGSPICE_OPT_APPLE_SME2
#  define NGSPICE_OPT_APPLE_SME2 0
#endif

#ifndef NGSPICE_OPT_APPLE_METAL
#  define NGSPICE_OPT_APPLE_METAL (NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_METAL4)
#elif NGSPICE_OPT_APPLE_METAL && !(NGSPICE_OPT_KLU_GPU_OFFLOAD && NG_COMPILER_IS_APPLE && NG_COMPILER_IS_AARCH64)
#  undef NGSPICE_OPT_APPLE_METAL
#  define NGSPICE_OPT_APPLE_METAL 0
#endif

#ifndef NGSPICE_OPT_CUDA
#  define NGSPICE_OPT_CUDA (NGSPICE_OPT_KLU_GPU_OFFLOAD && ACCEL_HAS_CUDA)
#endif

#ifndef NGSPICE_OPT_APPLE_M5
#  ifdef APPLE_OPT_M5
#    define NGSPICE_OPT_APPLE_M5 (APPLE_OPT_M5 && NGSPICE_OPT_APPLE_SME2)
#  else
#    define NGSPICE_OPT_APPLE_M5 (NGSPICE_OPT_APPLE_SME2 && (ARCH_APPLE_SUPER || ARCH_APPLE_PERFORMANCE))
#  endif
#endif

#ifndef NGSPICE_OPT_APPLE_M6
#  ifdef APPLE_OPT_M6
#    define NGSPICE_OPT_APPLE_M6 (APPLE_OPT_M6 && NGSPICE_OPT_APPLE_M5)
#  else
#    define NGSPICE_OPT_APPLE_M6 (NGSPICE_OPT_APPLE_M5 && ARCH_APPLE_PERFORMANCE)
#  endif
#endif

/* =========================================================================
 * Portable Aligned Allocation Helpers (POSIX posix_memalign / Win32 _aligned_malloc)
 * Always free pointers allocated via ng_posix_memalign() with ng_aligned_free().
 * ========================================================================= */
#ifdef _WIN32
#  include <stddef.h>
#  include <malloc.h>
static inline int
ng_posix_memalign(void **memptr, size_t alignment, size_t size)
{
    if (!memptr)
        return 22;
    size_t sz = (size > 0) ? size : alignment;
    void *p = _aligned_malloc(sz, alignment);
    if (!p) {
        *memptr = NULL;
        return 12;
    }
    *memptr = p;
    return 0;
}
static inline void
ng_aligned_free(void *ptr)
{
    if (ptr)
        _aligned_free(ptr);
}
#else
#  define ng_posix_memalign(memptr, alignment, size) posix_memalign((memptr), (alignment), (size))
#  define ng_aligned_free(ptr)                       free((ptr))
#endif

#endif /* NGSPICE_OPT_CONFIG_H */
