/*
 * opt_omp.h -- Unified Topology-Driven OpenMP Threading, Affinity, QoS & Spin-Wait
 *
 * Replaces scattered platform #ifdefs, ELF weak symbols, and hardcoded N1X/Zen
 * thread clamps with direct, portable, topology-driven entry points implemented
 * in src/misc/misc_time.c. Compiles cleanly when !USE_OMP or
 * !NGSPICE_OPT_TOPOLOGY_AFFINITY.
 */
#ifndef NGSPICE_OPT_OMP_H
#define NGSPICE_OPT_OMP_H

#include "ngspice/opt_config.h"
#include "ngspice/opt_topology.h"

#if !defined(_WIN32)
#include <sched.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Direct (non-weak) topology & thread-placement API (implemented in misc_time.c) */
void   ngspice_ensure_big_first(void);
void   ngspice_heal_thread_affinity(void);
int    ngspice_topo_big_core_count(void);
int    ngspice_topo_primary_llc_big_cores(void);
int    ngspice_topo_is_hybrid(void);
int    ngspice_topo_clamp_load_threads(int nt, int n_eqns);

/* Apple Silicon QoS & large-core query (callable outside #ifdef USE_OMP; no-op on non-Apple) */
void   ngspice_apple_init_qos(void);
int    ngspice_apple_large_cores(void);

/* Portable high-resolution ARM64 cntvct_el0 timer (Linux/macOS/WinARM64; falls back to seconds()) */
double ngspice_arm64_wtime(void);

/* Portable monotonic wall-clock timer in seconds (QPC on Windows, clock_gettime on POSIX) */
double ngspice_mono_now_sec(void);

/* Unified adaptive spin-wait / CPU relax primitive (x86 pause, ARM64 isb, fallback yield) */
static inline void
ngspice_cpu_relax(unsigned int spin, unsigned int yield_mask)
{
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");
#elif defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
#if !defined(_WIN32)
    if (yield_mask != 0u && (spin & yield_mask) == yield_mask)
        sched_yield();
#else
    (void)spin;
    (void)yield_mask;
#endif
}

/* Transition inline aliases so existing call sites stay clean and non-weak */
static inline void ngspice_arm64_heal_thread_affinity(void) { ngspice_heal_thread_affinity(); }
static inline void ngspice_arm64_ensure_big_first(void)     { ngspice_ensure_big_first(); }
static inline int  ngspice_arm64_big_core_count(void)       { return ngspice_topo_big_core_count(); }

#ifdef __cplusplus
}
#endif

#endif /* NGSPICE_OPT_OMP_H */
