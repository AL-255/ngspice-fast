/*
 * opt_topology.h -- Layer 2 Hierarchical Platform, Cluster & NUMA Topology
 *
 * Composes Layer 1 CPU core microarchitectures (OptCoreArchId / ARCH_*) into
 * standard hwloc/ACPI/NPSx clusters, shared cache domains, and NUMA topologies.
 *
 * At startup, ngspice_get_topo() performs one-time live discovery via:
 *   1. Optional libhwloc (HAVE_LIBHWLOC: ACPI PPTT/SRAT/SLIT/HMAT + cpukinds)
 *   2. Built-in Linux sysfs (/sys/devices/system/node, cache/index*, cpu_capacity,
 *      cpufreq/cpuinfo_max_freq, regs/identification/midr_el1, CPUID) intersected
 *      with sched_getaffinity()
 *   3. Built-in macOS sysctlbyname("hw.nperflevels", "hw.perflevel*.physicalcpu",
 *      "hw.l2cachesize")
 * falling back cleanly to the compile-time NGSPICE_DEFAULT_PLATFORM descriptor.
 */
#ifndef NGSPICE_OPT_TOPOLOGY_H
#define NGSPICE_OPT_TOPOLOGY_H

#include "ngspice/opt_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OPT_TOPO_MAX_CLUSTERS 32
#define OPT_TOPO_MAX_CPUS     512

/* Layer 1 Core Microarchitecture ID (indexed by Layer 2 topology & runtime dispatch) */
typedef enum {
    OPT_ARCH_PORTABLE = 0,
    OPT_ARCH_X86_AVX2,
    OPT_ARCH_X86_AVX512,
    OPT_ARCH_ZEN4,
    OPT_ARCH_ZEN5,
    OPT_ARCH_ARM64_NEON,
    OPT_ARCH_ARM64_SVE2,
    OPT_ARCH_CORTEX_A725,
    OPT_ARCH_CORTEX_X925,
    OPT_ARCH_APPLE_ICESTORM,
    OPT_ARCH_APPLE_FIRESTORM,
    OPT_ARCH_APPLE_EFFICIENCY,
    OPT_ARCH_APPLE_PERFORMANCE,
    OPT_ARCH_APPLE_SUPER
} OptCoreArchId;

typedef struct {
    OptCoreArchId arch_id;         /* Layer 1 core microarchitecture */
    int           count;           /* Physical cores of this class in this cluster */
    int           smt_ways;        /* Hardware threads per core (1 or 2) */
    int           perf_tier;       /* hwloc cpukind rank: 0=eff/little, 1=perf/big, 2=super */
    int           l1i_kib;         /* Private L1 instruction cache (KiB) */
    int           l1d_kib;         /* Private L1 data cache (KiB) */
    int           l2_priv_kib;     /* Private L2 cache per core (KiB, 0 if cluster-shared) */
} OptCoreGroupDesc;

typedef struct {
    const char      *name;         /* "ELDORA", "DURANGO_X3D", "HALF_N1X_C1", "APPLE_M6_SP" */
    int              n_groups;     /* Number of core groups in this cluster (1..3) */
    OptCoreGroupDesc groups[3];    /* Up to 3 core tiers per cluster */
    int              l2_shared_kib;/* Shared cluster L2 (Apple: 12288 / 20480 KiB; 0 if priv) */
    int              l3_shared_kib;/* Shared cluster L3 (32768 / 98304 / 8192 / 16384 KiB) */
} OptClusterDesc;

typedef struct {
    int nps_mode;                  /* 1, 2, or 4 (NPS1 / NPS2 / NPS4) */
    int numa_nodes;                /* NUMA domains per socket (or total live nodes) */
    int cores_per_node;            /* Physical cores per NUMA domain */
    int mem_channels_per_node;     /* Memory channels (or 32-bit UMA sub-channels) per domain */
    int is_uma;                    /* 1 on unified-memory SoCs (Apple Silicon / N1X) */
} OptNumaDesc;

typedef struct {
    const char     *platform_name;           /* "EPYC_9B45", "N1X", "APPLE_M6", etc. */
    int             platform_id;             /* PLAT_* enum value */
    int             sockets;                 /* Physical packages / sockets */
    int             n_clusters_per_socket;   /* CCDs / DSUs / core complexes per socket */
    OptClusterDesc  clusters[OPT_TOPO_MAX_CLUSTERS];
    int             slc_kib;                 /* System-Level Cache (Apple SLC; 0 on x86/N1X) */
    OptNumaDesc     active_numa;             /* Active BIOS/OS NPSx(nodes, cores, channels) */
    int             is_hybrid;               /* 1 iff >= 2 distinct perf_tiers exist */
    int             primary_llc_big_cores;   /* Largest single-LLC big/perf core count */
    int             big_core_count;          /* Total big / large (Super+Perf or X925) cores */
    int             super_core_count;        /* Top-tier Super core count (Apple M6=2; else big) */
    int             total_phys_cores;        /* Total usable physical cores */
    int             ranked_cpus[OPT_TOPO_MAX_CPUS]; /* OS CPU IDs sorted: highest tier + largest LLC first */
    int             n_ranked_cpus;           /* Valid entries in ranked_cpus[] */
    OptCoreArchId   cpu_arch[OPT_TOPO_MAX_CPUS];    /* Per-OS-CPU runtime Layer 1 arch_id */
    int             runtime_probed;          /* 1=live hwloc/sysfs/sysctl, 0=static PLAT_* default */
} OptPlatformTopology;

/* =========================================================================
 * Compositional Cluster & NPSx Building-Block Initializers
 * ========================================================================= */
#define OPT_NPS_DESC(nps, nodes, cpn, chpn, uma) \
    { (nps), (nodes), (cpn), (chpn), (uma) }

#define OPT_NPS1(cores, ch, uma)  OPT_NPS_DESC(1, 1, (cores), (ch), (uma))
#define OPT_NPS2(cores, ch, uma)  OPT_NPS_DESC(2, 2, (cores), (ch), (uma))
#define OPT_NPS4(cores, ch, uma)  OPT_NPS_DESC(4, 4, (cores), (ch), (uma))

/* AMD Zen 4 (Persephone) & Zen 5 (Nirvana) CCDs */
#define CLUSTER_DURANGO \
    { "DURANGO", 1, { { OPT_ARCH_ZEN4, 8, 2, 1, 32, 32, 1024 } }, 0, 32768 }

#define CLUSTER_DURANGO_X3D \
    { "DURANGO_X3D", 1, { { OPT_ARCH_ZEN4, 8, 2, 1, 32, 32, 1024 } }, 0, 98304 }

#define CLUSTER_ELDORA \
    { "ELDORA", 1, { { OPT_ARCH_ZEN5, 8, 2, 1, 32, 48, 1024 } }, 0, 32768 }

/* NVIDIA N1X / GB10 asymmetric DSU clusters (2x HALF_N1X = 10x X925 + 10x A725) */
#define CLUSTER_HALF_N1X(nm, l3_kib) \
    { (nm), 2, { { OPT_ARCH_CORTEX_X925, 5, 1, 1, 64, 64, 2048 }, \
                 { OPT_ARCH_CORTEX_A725, 5, 1, 0, 64, 64,  512 } }, 0, (l3_kib) }

#define CLUSTER_HALF_N1X_C0  CLUSTER_HALF_N1X("HALF_N1X_C0", 8192)
#define CLUSTER_HALF_N1X_C1  CLUSTER_HALF_N1X("HALF_N1X_C1", 16384)

/* Apple Silicon core clusters */
#define CLUSTER_APPLE_M1_P \
    { "APPLE_M1_P", 1, { { OPT_ARCH_APPLE_FIRESTORM, 4, 1, 1, 192, 128, 0 } }, 12288, 0 }

#define CLUSTER_APPLE_M1_E \
    { "APPLE_M1_E", 1, { { OPT_ARCH_APPLE_ICESTORM, 4, 1, 0, 128, 64, 0 } }, 4096, 0 }

#define CLUSTER_APPLE_M6_SP \
    { "APPLE_M6_SP", 2, { { OPT_ARCH_APPLE_SUPER, 2, 1, 2, 192, 128, 1536 }, \
                          { OPT_ARCH_APPLE_PERFORMANCE, 4, 1, 1, 192, 128, 0 } }, 20480, 0 }

#define CLUSTER_APPLE_M6_E \
    { "APPLE_M6_E", 1, { { OPT_ARCH_APPLE_EFFICIENCY, 6, 1, 0, 128, 64, 0 } }, 4096, 0 }

/* Server / Workstation reference clusters */
#define CLUSTER_BROADWELL_6C \
    { "BROADWELL_6C", 1, { { OPT_ARCH_X86_AVX2, 6, 2, 1, 32, 32, 256 } }, 0, 15360 }

#define CLUSTER_GRACE_72C \
    { "GRACE_72C", 1, { { OPT_ARCH_ARM64_SVE2, 72, 1, 1, 64, 64, 1024 } }, 0, 116736 }

/* Runtime Topology Discovery & Query API (implemented in src/misc/misc_time.c) */
const OptPlatformTopology *ngspice_get_topo(void);
OptCoreArchId              ngspice_current_cpu_arch(void);
const char                *ngspice_arch_id_name(OptCoreArchId arch_id);
const char                *ngspice_platform_name(int plat_id);

#ifdef __cplusplus
}
#endif

#endif /* NGSPICE_OPT_TOPOLOGY_H */
