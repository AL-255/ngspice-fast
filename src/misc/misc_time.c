/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
**********/

/*
 * Date and time utility functions
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "ngspice/ngspice.h"
#include "ngspice/opt_omp.h"
#include <string.h>
#include <stdint.h>
#if defined(__linux__)
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <stdlib.h>
#endif
#if defined(HAS_WINGUI) || defined(__MINGW32__) || defined(_MSC_VER)
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#ifndef HAVE_GETTIMEOFDAY
#include <winsock2.h>
#include <stdint.h> // portable: uint64_t   MSVC: __int64

/*/ MSVC defines this in winsock2.h!?
typedef struct timeval {
    long tv_sec;
    long tv_usec;
} timeval;
*/
int gettimeofday(struct timeval * tp, void * unused)
{
    NG_IGNORE(unused);
    // Note: some broken versions only have 8 trailing zero's, the correct epoch has 9 trailing zero's
    // This magic number is the number of 100 nanosecond intervals since January 1, 1601 (UTC)
    // until 00:00:00 January 1, 1970
    static const uint64_t EPOCH = ((uint64_t) 116444736000000000ULL);

    SYSTEMTIME  system_time;
    FILETIME    file_time;
    uint64_t    time;

    GetSystemTime( &system_time );
    SystemTimeToFileTime( &system_time, &file_time );
    time =  ((uint64_t)file_time.dwLowDateTime )      ;
    time += ((uint64_t)file_time.dwHighDateTime) << 32;

    tp->tv_sec  = (long) ((time - EPOCH) / 10000000L);
    tp->tv_usec = (long) (system_time.wMilliseconds * 1000);
    return 0;
}
#endif
#endif

#ifdef HAVE_LIBHWLOC
#include <hwloc.h>
#endif

#include "misc_time.h"

#ifdef USE_OMP
#include <omp.h>
#endif

#ifdef HAVE_CLOCK_GETTIME
#include <time.h>

static inline double
mono_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#if NGSPICE_OPT_GENERAL && ARCH_ARM64_ANY && defined(__aarch64__)
static double s_arm64_cnt_inv_freq = 0.0;

double
ngspice_arm64_wtime(void)
{
    uint64_t cnt;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(cnt));
    if (__builtin_expect(s_arm64_cnt_inv_freq == 0.0, 0)) {
        uint64_t frq;
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frq));
        s_arm64_cnt_inv_freq = (frq > 0) ? (1.0 / (double)frq) : 1.0e-9;
    }
    return (double)cnt * s_arm64_cnt_inv_freq;
}
#else
double
ngspice_arm64_wtime(void)
{
    return seconds();
}
#endif

double
ngspice_mono_now_sec(void)
{
#if defined(_WIN32)
    static double s_qpc_inv_freq = 0.0;
    LARGE_INTEGER cnt;
    if (s_qpc_inv_freq == 0.0) {
        LARGE_INTEGER freq;
        if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0)
            s_qpc_inv_freq = 1.0 / (double)freq.QuadPart;
        else
            s_qpc_inv_freq = 1.0e-9;
    }
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * s_qpc_inv_freq;
#elif defined(HAVE_CLOCK_GETTIME)
    return mono_now_sec();
#else
    return seconds();
#endif
}

/* Return the date. Return value is static data. */

char *
datestring(void)
{

#ifdef HAVE_LOCALTIME
    static char tbuf[45];
    struct tm *tp;
    char *ap;
    size_t i;

    time_t tloc;
    time(&tloc);
    tp = localtime(&tloc);
    ap = asctime(tp);
    (void) sprintf(tbuf, "%.20s", ap);
    (void) strcat(tbuf, ap + 19);
    i = strlen(tbuf);
    tbuf[i - 1] = '\0';
    return (tbuf);

#else

    return ("today");

#endif
}

/* return time interval in seconds and milliseconds */

PerfTime timebegin;

void timediff(PerfTime *now, PerfTime *begin, int *sec, int *msec)
{

    *msec = (int) now->milliseconds - (int) begin->milliseconds;
    *sec = (int) now->seconds - (int) begin->seconds;
    if (*msec < 0) {
      *msec += 1000;
      (*sec)--;
    }
    return;

}

/*
 * How many seconds have elapsed in running time.
 * This is the routine called in IFseconds
 */

double
seconds(void)
{
#if NGSPICE_OPT_GENERAL && ARCH_ARM64_ANY && defined(__aarch64__)
    return ngspice_arm64_wtime() - timebegin.secs;
#elif defined(HAVE_QUERYPERFORMANCECOUNTER)
    // Windows (MSC and mingw) specific implementation
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return ((double)counter.QuadPart / frequency.QuadPart - timebegin.secs);
#elif defined(HAVE_CLOCK_GETTIME)
    return mono_now_sec() - timebegin.secs;
#elif defined(USE_OMP)
    // Usage of OpenMP time function
    return(omp_get_wtime() - timebegin.secs);
#elif defined(HAVE_GETTIMEOFDAY)
    // Usage of gettimeofday
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (tv.tv_sec + tv.tv_usec / 1e6 - timebegin.secs);
#elif defined(HAVE_FTIME)
    // Usage of ftime
    struct timeb tb;
    PerfTime timenow;
    int sec, msec;
    ftime(&tb);
    timenow.seconds = tb.time;
    timenow.milliseconds = tb.millitm;
    timediff(&timenow, &timebegin, &sec, &msec);
    return(sec + (double) msec / 1000.0);
#elif defined(HAVE_TIMES)
    // Usage of times
    struct tms tmsbuf;
    clock_t ticks = times(&tmsbuf);
    return((double) tmsbuf.tms_utime / HZ);
#elif defined(HAVE_GETRUSAGE)
    // Usage of getrusage
    struct rusage ruse;
    getrusage(RUSAGE_SELF, &ruse);
    return ((double)ruse.ru_utime.tv_sec + (double) ruse.ru_utime.tv_usec / 1000000.0);
#else
    #error "No timer function available."
#endif
}

void perf_timer_get_time(PerfTime *time)
{
    time->secs = seconds();
    time->seconds = (int)time->secs;
    time->milliseconds = (int)((time->secs - time->seconds) * 1000.0);

}

/* =========================================================================
 * Layer 2 -- Runtime Topology Discovery (hwloc / Linux sysfs / macOS sysctl)
 *            and Unified Affinity / QoS Primitives (opt_topology.h, opt_omp.h)
 * ========================================================================= */

const char *
ngspice_arch_id_name(OptCoreArchId arch_id)
{
    switch (arch_id) {
    case OPT_ARCH_PORTABLE:          return "portable";
    case OPT_ARCH_X86_AVX2:          return "x86-avx2";
    case OPT_ARCH_X86_AVX512:        return "x86-avx512";
    case OPT_ARCH_ZEN4:              return "zen4 (Persephone)";
    case OPT_ARCH_ZEN5:              return "zen5 (Nirvana)";
    case OPT_ARCH_ARM64_NEON:        return "arm64-neon";
    case OPT_ARCH_ARM64_SVE2:        return "arm64-sve2";
    case OPT_ARCH_CORTEX_A725:       return "cortex-a725 (Chaberton)";
    case OPT_ARCH_CORTEX_X925:       return "cortex-x925 (Blackhawk)";
    case OPT_ARCH_APPLE_ICESTORM:    return "apple-icestorm";
    case OPT_ARCH_APPLE_FIRESTORM:   return "apple-firestorm";
    case OPT_ARCH_APPLE_EFFICIENCY:  return "apple-efficiency";
    case OPT_ARCH_APPLE_PERFORMANCE: return "apple-performance";
    case OPT_ARCH_APPLE_SUPER:       return "apple-super";
    default:                         return "unknown";
    }
}

const char *
ngspice_platform_name(int plat_id)
{
    switch (plat_id) {
    case PLAT_EPYC_9B45:       return "EPYC_9B45";
    case PLAT_EPYC_9684X:      return "EPYC_9684X";
    case PLAT_RYZEN_9955HX:    return "RYZEN_9955HX";
    case PLAT_RYZEN_7940HX:    return "RYZEN_7940HX";
    case PLAT_XEON_E5_1650V4:  return "XEON_E5_1650V4";
    case PLAT_N1X:             return "N1X";
    case PLAT_APPLE_M1:        return "APPLE_M1";
    case PLAT_APPLE_M6:        return "APPLE_M6";
    case PLAT_GRACE_72C:       return "GRACE_72C";
    case PLAT_GENERIC:
    default:                   return "GENERIC";
    }
}

static OptCoreArchId
opt_default_compile_arch(void)
{
#if ARCH_ZEN5
    return OPT_ARCH_ZEN5;
#elif ARCH_ZEN4
    return OPT_ARCH_ZEN4;
#elif ARCH_X86_AVX512
    return OPT_ARCH_X86_AVX512;
#elif ARCH_X86_AVX2
    return OPT_ARCH_X86_AVX2;
#elif ARCH_CORTEX_X925
    return OPT_ARCH_CORTEX_X925;
#elif ARCH_CORTEX_A725
    return OPT_ARCH_CORTEX_A725;
#elif ARCH_ARM64_SVE2
    return OPT_ARCH_ARM64_SVE2;
#elif ARCH_APPLE_SUPER
    return OPT_ARCH_APPLE_SUPER;
#elif ARCH_APPLE_PERFORMANCE
    return OPT_ARCH_APPLE_PERFORMANCE;
#elif ARCH_APPLE_FIRESTORM
    return OPT_ARCH_APPLE_FIRESTORM;
#elif ARCH_APPLE_EFFICIENCY
    return OPT_ARCH_APPLE_EFFICIENCY;
#elif ARCH_APPLE_ICESTORM
    return OPT_ARCH_APPLE_ICESTORM;
#elif ARCH_ARM64_NEON
    return OPT_ARCH_ARM64_NEON;
#else
    return OPT_ARCH_PORTABLE;
#endif
}

static void
opt_topo_fill_platform_default(OptPlatformTopology *t, int plat_id)
{
    memset(t, 0, sizeof(*t));
    t->platform_id = plat_id;
    t->platform_name = ngspice_platform_name(plat_id);
    t->sockets = 1;

    OptCoreArchId def_arch = opt_default_compile_arch();
    for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++)
        t->cpu_arch[i] = def_arch;

    switch (plat_id) {
    case PLAT_EPYC_9B45: {
        OptClusterDesc c = CLUSTER_ELDORA;
        t->n_clusters_per_socket = 16;
        for (int i = 0; i < 16; i++) t->clusters[i] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(128, 12, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 8;
        t->big_core_count = 128;
        t->super_core_count = 128;
        t->total_phys_cores = 128;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_ZEN5;
        break;
    }
    case PLAT_EPYC_9684X: {
        OptClusterDesc c = CLUSTER_DURANGO_X3D;
        t->n_clusters_per_socket = 12;
        for (int i = 0; i < 12; i++) t->clusters[i] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(96, 12, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 8;
        t->big_core_count = 96;
        t->super_core_count = 96;
        t->total_phys_cores = 96;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_ZEN4;
        break;
    }
    case PLAT_RYZEN_9955HX: {
        OptClusterDesc c = CLUSTER_ELDORA;
        t->n_clusters_per_socket = 2;
        t->clusters[0] = c;
        t->clusters[1] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(16, 2, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 8;
        t->big_core_count = 16;
        t->super_core_count = 16;
        t->total_phys_cores = 16;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_ZEN5;
        break;
    }
    case PLAT_RYZEN_7940HX: {
        OptClusterDesc c = CLUSTER_DURANGO;
        t->n_clusters_per_socket = 2;
        t->clusters[0] = c;
        t->clusters[1] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(16, 2, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 8;
        t->big_core_count = 16;
        t->super_core_count = 16;
        t->total_phys_cores = 16;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_ZEN4;
        break;
    }
    case PLAT_XEON_E5_1650V4: {
        OptClusterDesc c = CLUSTER_BROADWELL_6C;
        t->n_clusters_per_socket = 1;
        t->clusters[0] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(6, 4, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 6;
        t->big_core_count = 6;
        t->super_core_count = 6;
        t->total_phys_cores = 6;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_X86_AVX2;
        break;
    }
    case PLAT_N1X: {
        OptClusterDesc c0 = CLUSTER_HALF_N1X_C0;
        OptClusterDesc c1 = CLUSTER_HALF_N1X_C1;
        t->n_clusters_per_socket = 2;
        t->clusters[0] = c0;
        t->clusters[1] = c1;
        t->active_numa = (OptNumaDesc)OPT_NPS1(20, 8, 1);
        t->is_hybrid = 1;
        t->primary_llc_big_cores = 5;
        t->big_core_count = 10;
        t->super_core_count = 10;
        t->total_phys_cores = 20;
        for (int i = 0; i < 20; i++)
            t->cpu_arch[i] = ((i % 10) >= 5) ? OPT_ARCH_CORTEX_X925 : OPT_ARCH_CORTEX_A725;
        break;
    }
    case PLAT_APPLE_M1: {
        OptClusterDesc cp = CLUSTER_APPLE_M1_P;
        OptClusterDesc ce = CLUSTER_APPLE_M1_E;
        t->n_clusters_per_socket = 2;
        t->clusters[0] = cp;
        t->clusters[1] = ce;
        t->slc_kib = 8192;
        t->active_numa = (OptNumaDesc)OPT_NPS1(8, 4, 1);
        t->is_hybrid = 1;
        t->primary_llc_big_cores = 4;
        t->big_core_count = 4;
        t->super_core_count = 4;
        t->total_phys_cores = 8;
        for (int i = 0; i < 8; i++)
            t->cpu_arch[i] = (i < 4) ? OPT_ARCH_APPLE_FIRESTORM : OPT_ARCH_APPLE_ICESTORM;
        break;
    }
    case PLAT_APPLE_M6: {
        OptClusterDesc csp = CLUSTER_APPLE_M6_SP;
        OptClusterDesc ce  = CLUSTER_APPLE_M6_E;
        t->n_clusters_per_socket = 2;
        t->clusters[0] = csp;
        t->clusters[1] = ce;
        t->slc_kib = 16384;
        t->active_numa = (OptNumaDesc)OPT_NPS1(12, 4, 1);
        t->is_hybrid = 1;
        t->primary_llc_big_cores = 6;
        t->big_core_count = 6;
        t->super_core_count = 2;
        t->total_phys_cores = 12;
        for (int i = 0; i < 12; i++) {
            if (i < 2) t->cpu_arch[i] = OPT_ARCH_APPLE_SUPER;
            else if (i < 6) t->cpu_arch[i] = OPT_ARCH_APPLE_PERFORMANCE;
            else t->cpu_arch[i] = OPT_ARCH_APPLE_EFFICIENCY;
        }
        break;
    }
    case PLAT_GRACE_72C: {
        OptClusterDesc c = CLUSTER_GRACE_72C;
        t->n_clusters_per_socket = 1;
        t->clusters[0] = c;
        t->active_numa = (OptNumaDesc)OPT_NPS1(72, 16, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = 72;
        t->big_core_count = 72;
        t->super_core_count = 72;
        t->total_phys_cores = 72;
        for (int i = 0; i < OPT_TOPO_MAX_CPUS; i++) t->cpu_arch[i] = OPT_ARCH_ARM64_SVE2;
        break;
    }
    case PLAT_GENERIC:
    default: {
        int n = 1;
#ifdef USE_OMP
        n = omp_get_num_procs();
        if (n < 1) n = 1;
#endif
        t->n_clusters_per_socket = 1;
        t->clusters[0].name = "GENERIC";
        t->clusters[0].n_groups = 1;
        t->clusters[0].groups[0].arch_id = def_arch;
        t->clusters[0].groups[0].count = n;
        t->clusters[0].groups[0].smt_ways = 1;
        t->clusters[0].groups[0].perf_tier = 1;
        t->active_numa = (OptNumaDesc)OPT_NPS1(n, 2, 0);
        t->is_hybrid = 0;
        t->primary_llc_big_cores = n;
        t->big_core_count = n;
        t->super_core_count = n;
        t->total_phys_cores = n;
        break;
    }
    }
}

static OptPlatformTopology s_topo;
static int s_topo_ready = 0;

#if defined(__linux__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
static int s_linux_hetero_rank_ok = 0;
static int s_linux_rebound_nt = 0;

static long
opt_read_sys_long(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    long v = 0;
    char buf[64];
    if (fgets(buf, sizeof(buf), f)) {
        v = strtol(buf, NULL, 10);
        if (strchr(buf, 'K') || strchr(buf, 'k'))
            v *= 1024L;
        else if (strchr(buf, 'M') || strchr(buf, 'm'))
            v *= 1024L * 1024L;
    }
    fclose(f);
    return v;
}

static unsigned long
opt_read_sys_hex(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    unsigned long v = 0;
    char buf[64];
    if (fgets(buf, sizeof(buf), f))
        v = strtoul(buf, NULL, 0);
    fclose(f);
    return v;
}

static OptCoreArchId
opt_detect_linux_cpu_arch(int cpu_id, OptCoreArchId fallback)
{
#if defined(__aarch64__)
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu_id);
    unsigned long midr = opt_read_sys_hex(path);
    if (midr != 0) {
        unsigned int impl = (unsigned int)((midr >> 24) & 0xffu);
        unsigned int part = (unsigned int)((midr >> 4) & 0xfffu);
        if (impl == 0x41u) {
            if (part == 0xd85u) return OPT_ARCH_CORTEX_X925;
            if (part == 0xd87u) return OPT_ARCH_CORTEX_A725;
            if (part == 0xd4fu || part == 0xd84u) return OPT_ARCH_ARM64_SVE2;
        }
    }
#elif defined(__x86_64__)
    (void)cpu_id;
    unsigned int eax = 1, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid"
                         : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx));
    unsigned int base_fam = (eax >> 8) & 0xfu;
    unsigned int ext_fam  = (eax >> 20) & 0xffu;
    unsigned int fam = (base_fam == 0xfu) ? (base_fam + ext_fam) : base_fam;
    if (fam == 0x1au) return OPT_ARCH_ZEN5;
    if (fam == 0x19u) return OPT_ARCH_ZEN4;
#else
    (void)cpu_id;
#endif
    return fallback;
}

static int
opt_linux_affinity_disabled(void)
{
    if (getenv("NGSPICE_NO_ARM64_REBIND") != NULL)
        return 1;
    const char *m = getenv("NGSPICE_AFFINITY_MODE");
    if (m && (strcmp(m, "off") == 0 || strcmp(m, "0") == 0))
        return 1;
    return 0;
}

static void
opt_topo_probe_linux(OptPlatformTopology *t)
{
    int cpus[OPT_TOPO_MAX_CPUS];
    int ncpus = 0;

    /* Collect available CPUs: union of all OpenMP places when libgomp/libomp
     * initialized places (since OMP_PROC_BIND=close pins main thread's
     * sched_getaffinity() to place 0 alone before our probe runs!), falling
     * back to sched_getaffinity() when np <= 1. Keep explicit_places strictly
     * to control whether automatic big-first rebinding is allowed. */
#ifdef USE_OMP
    const char *pl = getenv("OMP_PLACES");
    int explicit_places = (pl && pl[0] &&
                           strcmp(pl, "cores") != 0 &&
                           strcmp(pl, "threads") != 0 &&
                           strcmp(pl, "sockets") != 0);
    {
        int np = omp_get_num_places();
        if (np > 1) {
            unsigned char cpu_seen[OPT_TOPO_MAX_CPUS];
            memset(cpu_seen, 0, sizeof(cpu_seen));
            for (int p = 0; p < np && ncpus < OPT_TOPO_MAX_CPUS; p++) {
                int n = omp_get_place_num_procs(p);
                if (n > 0 && n <= 64) {
                    int ids[64];
                    omp_get_place_proc_ids(p, ids);
                    for (int k = 0; k < n && ncpus < OPT_TOPO_MAX_CPUS; k++) {
                        int id = ids[k];
                        if (id >= 0 && id < OPT_TOPO_MAX_CPUS && !cpu_seen[id]) {
                            cpu_seen[id] = 1;
                            cpus[ncpus++] = id;
                        }
                    }
                }
            }
        }
    }
#else
    int explicit_places = 0;
#endif

    if (ncpus <= 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            int lim = (CPU_SETSIZE < OPT_TOPO_MAX_CPUS) ? CPU_SETSIZE : OPT_TOPO_MAX_CPUS;
            for (int c = 0; c < lim && ncpus < OPT_TOPO_MAX_CPUS; c++) {
                if (CPU_ISSET(c, &mask))
                    cpus[ncpus++] = c;
            }
        }
    }
    if (ncpus <= 0)
        return;

    long perf[OPT_TOPO_MAX_CPUS];
    long l3sz[OPT_TOPO_MAX_CPUS];
    int  l3id[OPT_TOPO_MAX_CPUS];
    int  node_seen[64];
    memset(node_seen, 0, sizeof(node_seen));
    int n_numa_nodes = 0;

    long max_p = 0, min_p = 0x7fffffffL;
    long max_l3 = 0, min_l3 = 0x7fffffffL;
    OptCoreArchId def_arch = opt_default_compile_arch();

    for (int i = 0; i < ncpus; i++) {
        int c = cpus[i];
        char path[160];

        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        long pval = opt_read_sys_long(path);
        if (pval <= 0) {
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            pval = opt_read_sys_long(path);
        }
        perf[i] = pval;

        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/cache/index3/size", c);
        l3sz[i] = opt_read_sys_long(path);

        l3id[i] = c;
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", c);
        FILE *fp = fopen(path, "r");
        if (fp) {
            char buf[64];
            if (fgets(buf, sizeof(buf), fp))
                l3id[i] = atoi(buf);
            fclose(fp);
        }

        for (int nd = 0; nd < 64; nd++) {
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/node%d", c, nd);
            if (access(path, F_OK) == 0) {
                if (!node_seen[nd]) {
                    node_seen[nd] = 1;
                    n_numa_nodes++;
                }
                break;
            }
        }

        if (c >= 0 && c < OPT_TOPO_MAX_CPUS)
            t->cpu_arch[c] = opt_detect_linux_cpu_arch(c, def_arch);

        if (perf[i] > max_p) max_p = perf[i];
        if (perf[i] < min_p) min_p = perf[i];
        if (l3sz[i] > max_l3) max_l3 = l3sz[i];
        if (l3sz[i] < min_l3) min_l3 = l3sz[i];
    }

    /* Sort usable CPUs descending by (perf, L3_size, -cpu_id) */
    for (int i = 0; i < ncpus; i++) {
        for (int j = i + 1; j < ncpus; j++) {
            if (perf[j] > perf[i] ||
                (perf[j] == perf[i] && l3sz[j] > l3sz[i]) ||
                (perf[j] == perf[i] && l3sz[j] == l3sz[i] && cpus[j] < cpus[i])) {
                int tc = cpus[i]; cpus[i] = cpus[j]; cpus[j] = tc;
                long tp = perf[i]; perf[i] = perf[j]; perf[j] = tp;
                long tl = l3sz[i]; l3sz[i] = l3sz[j]; l3sz[j] = tl;
                int ti = l3id[i]; l3id[i] = l3id[j]; l3id[j] = ti;
            }
        }
    }

    int is_perf_hybrid = (max_p > min_p && min_p > 0);
    int is_asym_cache  = (max_l3 > min_l3 && min_l3 > 0);
    int n_big = 0;
    for (int i = 0; i < ncpus; i++) {
        t->ranked_cpus[i] = cpus[i];
        if (!is_perf_hybrid || perf[i] == max_p)
            n_big++;
    }
    t->n_ranked_cpus = ncpus;
    t->total_phys_cores = ncpus;
    t->is_hybrid = is_perf_hybrid;
    t->big_core_count = (n_big > 0) ? n_big : ncpus;
    t->super_core_count = t->big_core_count;

    /* Compute largest big-core count within a single L3 domain (preferring largest L3) */
    int best_llc_big = 0;
    long best_llc_sz = -1;
    for (int i = 0; i < ncpus; i++) {
        if (is_perf_hybrid && perf[i] != max_p)
            continue;
        int id = l3id[i];
        int cnt = 0;
        for (int j = 0; j < ncpus; j++) {
            if ((!is_perf_hybrid || perf[j] == max_p) && l3id[j] == id)
                cnt++;
        }
        if (l3sz[i] > best_llc_sz || (l3sz[i] == best_llc_sz && cnt > best_llc_big)) {
            best_llc_sz = l3sz[i];
            best_llc_big = cnt;
        }
    }
    if (best_llc_big > 0)
        t->primary_llc_big_cores = best_llc_big;

    if (n_numa_nodes > 0) {
        t->active_numa.numa_nodes = n_numa_nodes;
        t->active_numa.cores_per_node = (ncpus >= n_numa_nodes) ? (ncpus / n_numa_nodes) : ncpus;
        t->active_numa.nps_mode = (t->sockets > 0 && n_numa_nodes >= t->sockets)
                                  ? (n_numa_nodes / t->sockets) : n_numa_nodes;
    }

#ifdef HAVE_LIBHWLOC
    {
        hwloc_topology_t htopo;
        if (hwloc_topology_init(&htopo) == 0) {
            if (hwloc_topology_load(htopo) == 0) {
                int npkg = hwloc_get_nbobjs_by_type(htopo, HWLOC_OBJ_PACKAGE);
                int nnode = hwloc_get_nbobjs_by_type(htopo, HWLOC_OBJ_NUMANODE);
                if (npkg > 0)
                    t->sockets = npkg;
                if (nnode > 0) {
                    t->active_numa.numa_nodes = nnode;
                    if (t->sockets > 0 && nnode >= t->sockets)
                        t->active_numa.nps_mode = nnode / t->sockets;
                }
            }
            hwloc_topology_destroy(htopo);
        }
    }
#endif

    if ((is_perf_hybrid || is_asym_cache) && !explicit_places && !opt_linux_affinity_disabled())
        s_linux_hetero_rank_ok = 1;
    t->runtime_probed = 1;
}
#endif /* __linux__ && NGSPICE_OPT_TOPOLOGY_AFFINITY */

#if defined(__APPLE__)
static int s_apple_qos_allowed = 1;
#ifdef USE_OMP
static int s_apple_qos_nt = 0;
extern void kmp_set_blocktime(int) __attribute__((weak_import));
#endif

static void
opt_topo_probe_apple(OptPlatformTopology *t)
{
    int nlevels = 0;
    size_t sz = sizeof(int);
    int phys = 0;
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, NULL, 0) == 0 && phys > 0)
        t->total_phys_cores = phys;

    sz = sizeof(int);
    if (sysctlbyname("hw.nperflevels", &nlevels, &sz, NULL, 0) == 0 && nlevels > 1) {
        int p0 = 0, p1 = 0;
        sz = sizeof(int);
        (void)sysctlbyname("hw.perflevel0.physicalcpu", &p0, &sz, NULL, 0);
        int large = p0;
        if (nlevels >= 3) {
            sz = sizeof(int);
            (void)sysctlbyname("hw.perflevel1.physicalcpu", &p1, &sz, NULL, 0);
            large += p1;
        }
        t->is_hybrid = 1;
        t->super_core_count = (p0 > 0) ? p0 : t->super_core_count;
        t->big_core_count = (large > 0) ? large : t->big_core_count;
        t->primary_llc_big_cores = t->big_core_count;
        t->runtime_probed = 1;
    } else if (phys > 0) {
        t->is_hybrid = 0;
        t->big_core_count = phys;
        t->super_core_count = phys;
        t->primary_llc_big_cores = phys;
        t->runtime_probed = 1;
    }
}

void
ngspice_apple_init_qos(void)
{
#if NGSPICE_OPT_TOPOLOGY_AFFINITY
    if (getenv("NGSPICE_NO_APPLE_QOS") != NULL) {
        s_apple_qos_allowed = 0;
        return;
    }
    const char *m = getenv("NGSPICE_AFFINITY_MODE");
    if (m && (strcmp(m, "off") == 0 || strcmp(m, "0") == 0)) {
        s_apple_qos_allowed = 0;
        return;
    }
    qos_class_t cur_qos = QOS_CLASS_UNSPECIFIED;
    int rel_prio = 0;
    if (pthread_get_qos_class_np(pthread_self(), &cur_qos, &rel_prio) == 0) {
        /* Never override explicit taskpolicy -c utility / background clamps */
        if (cur_qos == QOS_CLASS_UTILITY || cur_qos == QOS_CLASS_BACKGROUND) {
            s_apple_qos_allowed = 0;
            return;
        }
    }
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

__attribute__((constructor))
static void
ngspice_apple_init_qos_ctor(void)
{
    ngspice_apple_init_qos();
}

int
ngspice_apple_large_cores(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    return t->is_hybrid ? t->big_core_count : 0;
}

#ifdef USE_OMP
static inline void
ngspice_apple_set_tid_qos(int tid, int large, int super)
{
#if NGSPICE_OPT_TOPOLOGY_AFFINITY
    if (!s_apple_qos_allowed || getenv("NGSPICE_NO_APPLE_QOS") != NULL)
        return;
    if (large > 0 && tid >= large)
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, -2);
    else if (super > 0 && tid >= super)
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, -1);
    else
        (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
    (void)tid; (void)large; (void)super;
#endif
}

static void
ngspice_apple_ensure_omp_qos(int nt)
{
#if NGSPICE_OPT_TOPOLOGY_AFFINITY
    if (nt <= 1 || s_apple_qos_nt >= nt || omp_in_parallel())
        return;
    if (!s_apple_qos_allowed || getenv("NGSPICE_NO_APPLE_QOS") != NULL)
        return;
    const OptPlatformTopology *t = ngspice_get_topo();
    int large = t->is_hybrid ? t->big_core_count : 0;
    int super = t->super_core_count;
    if (kmp_set_blocktime != NULL &&
        getenv("KMP_BLOCKTIME") == NULL && getenv("OMP_WAIT_POLICY") == NULL) {
        kmp_set_blocktime(1);
    }
    #pragma omp parallel num_threads(nt)
    {
        ngspice_apple_set_tid_qos(omp_get_thread_num(), large, super);
    }
    s_apple_qos_nt = nt;
#else
    (void)nt;
#endif
}
#endif /* USE_OMP */
#else /* !__APPLE__ */
void
ngspice_apple_init_qos(void)
{
}

int
ngspice_apple_large_cores(void)
{
    return 0;
}
#endif /* __APPLE__ */

#if defined(_WIN32) && NGSPICE_OPT_TOPOLOGY_AFFINITY
static int s_win32_hetero_rank_ok = 0;
static int s_win32_rebound_nt = 0;

static int
opt_win32_affinity_disabled(void)
{
    const char *e;
    e = getenv("NGSPICE_NO_ARM64_REBIND");
    if (e && e[0] && strcmp(e, "0") != 0)
        return 1;
    e = getenv("NGSPICE_NO_CCD_REBIND");
    if (e && e[0] && strcmp(e, "0") != 0)
        return 1;
    e = getenv("NGSPICE_AFFINITY_MODE");
    if (e && (strcmp(e, "off") == 0 || strcmp(e, "0") == 0))
        return 1;
    return 0;
}

static void
opt_topo_probe_win32(OptPlatformTopology *t)
{
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    int have_mask = (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0);
    int n_avail = 0;
    int avail[OPT_TOPO_MAX_CPUS];
    int eff[OPT_TOPO_MAX_CPUS];
    int l3_id[OPT_TOPO_MAX_CPUS];
    int l3_kb[OPT_TOPO_MAX_CPUS];

    if (have_mask && proc_mask != 0) {
        for (int c = 0; c < 64 && n_avail < OPT_TOPO_MAX_CPUS; c++) {
            if (proc_mask & ((DWORD_PTR)1u << c)) {
                avail[n_avail] = c;
                eff[n_avail] = 0;
                l3_id[n_avail] = 0;
                l3_kb[n_avail] = 0;
                n_avail++;
            }
        }
    } else {
        int np = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        if (np < 1) np = 1;
        if (np > OPT_TOPO_MAX_CPUS) np = OPT_TOPO_MAX_CPUS;
        for (int c = 0; c < np; c++) {
            avail[c] = c;
            eff[c] = 0;
            l3_id[c] = 0;
            l3_kb[c] = 0;
        }
        n_avail = np;
    }

    if (n_avail <= 0)
        return;

    int max_eff = 0, min_eff = 1000000;
    int n_l3_total = 0;
    int have_eff = 0;

#ifdef HAVE_LIBHWLOC
    {
        hwloc_topology_t htopo;
        if (hwloc_topology_init(&htopo) == 0) {
            if (hwloc_topology_load(htopo) == 0) {
                int npkg = hwloc_get_nbobjs_by_type(htopo, HWLOC_OBJ_PACKAGE);
                int nnode = hwloc_get_nbobjs_by_type(htopo, HWLOC_OBJ_NUMANODE);
                int nl3 = hwloc_get_nbobjs_by_type(htopo, HWLOC_OBJ_L3CACHE);
                if (npkg > 0)
                    t->sockets = npkg;
                if (nnode > 0) {
                    t->active_numa.numa_nodes = nnode;
                    t->active_numa.cores_per_node = (n_avail + nnode - 1) / nnode;
                    if (t->sockets > 0 && nnode >= t->sockets)
                        t->active_numa.nps_mode = nnode / t->sockets;
                }
                n_l3_total = nl3;
                for (int k = 0; k < nl3; k++) {
                    hwloc_obj_t obj = hwloc_get_obj_by_type(htopo, HWLOC_OBJ_L3CACHE, (unsigned)k);
                    if (!obj || !obj->cpuset) continue;
                    int kb = (int)(obj->attr->cache.size >> 10);
                    for (int i = 0; i < n_avail; i++) {
                        if (hwloc_bitmap_isset(obj->cpuset, (unsigned)avail[i])) {
                            l3_id[i] = k;
                            l3_kb[i] = kb;
                        }
                    }
                }
                int nkinds = hwloc_cpukinds_get_nr(htopo, 0);
                if (nkinds > 0) {
                    hwloc_bitmap_t kset = hwloc_bitmap_alloc();
                    if (kset) {
                        for (int k = 0; k < nkinds; k++) {
                            int keff = 0;
                            if (hwloc_cpukinds_get_info(htopo, (unsigned)k, kset, &keff, NULL, NULL, 0) == 0) {
                                if (keff < 0) keff = 0;
                                have_eff = 1;
                                for (int i = 0; i < n_avail; i++) {
                                    if (hwloc_bitmap_isset(kset, (unsigned)avail[i]))
                                        eff[i] = keff;
                                }
                            }
                        }
                        hwloc_bitmap_free(kset);
                    }
                }
            }
            hwloc_topology_destroy(htopo);
        }
    }
#endif

    for (int i = 0; i < n_avail; i++) {
        if (eff[i] > max_eff) max_eff = eff[i];
        if (eff[i] < min_eff) min_eff = eff[i];
    }

    int is_hybrid = (have_eff && max_eff > min_eff) ? 1 : 0;
    int big_cnt = 0;
    int l3_big_cnt[OPT_TOPO_MAX_CLUSTERS];
    memset(l3_big_cnt, 0, sizeof(l3_big_cnt));

    for (int i = 0; i < n_avail; i++) {
        int c = avail[i];
        int is_big = (!is_hybrid || eff[i] == max_eff);
        if (is_big) {
            big_cnt++;
            int lid = (l3_id[i] >= 0 && l3_id[i] < OPT_TOPO_MAX_CLUSTERS) ? l3_id[i] : 0;
            l3_big_cnt[lid]++;
        }
        if (c >= 0 && c < OPT_TOPO_MAX_CPUS) {
            if (t->platform_id == PLAT_N1X)
                t->cpu_arch[c] = is_big ? OPT_ARCH_CORTEX_X925 : OPT_ARCH_CORTEX_A725;
            else
                t->cpu_arch[c] = opt_default_compile_arch();
        }
    }

    int primary_big = 0;
    int n_clusters = (n_l3_total > 0 && n_l3_total <= OPT_TOPO_MAX_CLUSTERS) ? n_l3_total : 1;
    for (int k = 0; k < n_clusters; k++) {
        if (l3_big_cnt[k] > primary_big)
            primary_big = l3_big_cnt[k];
    }
    if (primary_big <= 0)
        primary_big = big_cnt > 0 ? big_cnt : n_avail;

    /* Rank CPUs: highest efficiency tier first, then largest L3 big cluster, then L3 ID, then CPU ID */
    int ord[OPT_TOPO_MAX_CPUS];
    for (int i = 0; i < n_avail; i++)
        ord[i] = i;
    for (int a = 0; a < n_avail; a++) {
        for (int b = a + 1; b < n_avail; b++) {
            int ia = ord[a], ib = ord[b];
            int swap = 0;
            if (eff[ib] != eff[ia]) {
                swap = (eff[ib] > eff[ia]);
            } else if (l3_kb[ib] != l3_kb[ia]) {
                swap = (l3_kb[ib] > l3_kb[ia]);
            } else {
                int la = (l3_id[ia] >= 0 && l3_id[ia] < OPT_TOPO_MAX_CLUSTERS) ? l3_id[ia] : 0;
                int lb = (l3_id[ib] >= 0 && l3_id[ib] < OPT_TOPO_MAX_CLUSTERS) ? l3_id[ib] : 0;
                if (l3_big_cnt[lb] != l3_big_cnt[la])
                    swap = (l3_big_cnt[lb] > l3_big_cnt[la]);
                else if (la != lb)
                    swap = (lb < la);
                else
                    swap = (avail[ib] < avail[ia]);
            }
            if (swap) {
                ord[a] = ib;
                ord[b] = ia;
            }
        }
    }

    t->total_phys_cores = n_avail;
    t->is_hybrid = is_hybrid;
    t->big_core_count = big_cnt > 0 ? big_cnt : n_avail;
    t->super_core_count = t->big_core_count;
    t->primary_llc_big_cores = primary_big;
    t->n_ranked_cpus = n_avail;
    for (int i = 0; i < n_avail; i++)
        t->ranked_cpus[i] = avail[ord[i]];
    t->runtime_probed = 1;

    const char *env_places = getenv("OMP_PLACES");
    int explicit_places = (env_places && env_places[0] != '\0');
    if (is_hybrid && !explicit_places && !opt_win32_affinity_disabled())
        s_win32_hetero_rank_ok = 1;
}
#endif /* _WIN32 && NGSPICE_OPT_TOPOLOGY_AFFINITY */

const OptPlatformTopology *
ngspice_get_topo(void)
{
    if (__builtin_expect(__atomic_load_n(&s_topo_ready, __ATOMIC_ACQUIRE), 1))
        return &s_topo;

    OptPlatformTopology tmp;
    opt_topo_fill_platform_default(&tmp, NGSPICE_DEFAULT_PLATFORM);
#if defined(__linux__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
    opt_topo_probe_linux(&tmp);
#elif defined(__APPLE__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
    opt_topo_probe_apple(&tmp);
#elif defined(_WIN32) && NGSPICE_OPT_TOPOLOGY_AFFINITY
    opt_topo_probe_win32(&tmp);
#endif
    s_topo = tmp;
    __atomic_store_n(&s_topo_ready, 1, __ATOMIC_RELEASE);
    return &s_topo;
}

OptCoreArchId
ngspice_current_cpu_arch(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
#if defined(__linux__)
    int c = sched_getcpu();
    if (c >= 0 && c < OPT_TOPO_MAX_CPUS)
        return t->cpu_arch[c];
#elif defined(_WIN32)
    int c = (int)GetCurrentProcessorNumber();
    if (c >= 0 && c < OPT_TOPO_MAX_CPUS)
        return t->cpu_arch[c];
#endif
    return t->cpu_arch[0];
}

int
ngspice_topo_big_core_count(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    return (t->big_core_count > 0) ? t->big_core_count : 1;
}

int
ngspice_topo_primary_llc_big_cores(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    return (t->primary_llc_big_cores > 0) ? t->primary_llc_big_cores : ngspice_topo_big_core_count();
}

int
ngspice_topo_is_hybrid(void)
{
    return ngspice_get_topo()->is_hybrid;
}

int
ngspice_topo_clamp_load_threads(int nt, int n_eqns)
{
#if NGSPICE_OPT_TOPOLOGY_AFFINITY
    static int s_env_init = 0, s_env_cap = 0;
    if (!s_env_init) {
        const char *e = getenv("NGSPICE_LOAD_MAX_THREADS");
        if (e && e[0])
            s_env_cap = atoi(e);
        s_env_init = 1;
    }
    if (s_env_cap > 0)
        return (nt > s_env_cap) ? s_env_cap : nt;

    const OptPlatformTopology *t = ngspice_get_topo();
    int small_cap = (t->primary_llc_big_cores > 0) ? t->primary_llc_big_cores : 1;
    int big_cap   = (t->big_core_count > 0) ? t->big_core_count : small_cap;
    /* Keep small circuits (< 25k eqns) inside a single L3/LLC domain whenever the
     * active CPU set spans multiple LLC clusters (including big-core-only pins across
     * 2 clusters like N1X cpus 15-19,5-9 or multi-CCD x86), while clamping medium
     * circuits (< 150k eqns) to big cores only on true hybrid CPU sets. */
    if (n_eqns < 25000 && small_cap < t->total_phys_cores && nt > small_cap)
        return small_cap;
    if (t->is_hybrid && n_eqns < 150000 && nt > big_cap)
        return big_cap;
#else
    (void)n_eqns;
#endif
    return nt;
}

#if defined(__linux__) && defined(USE_OMP) && NGSPICE_OPT_TOPOLOGY_AFFINITY
/* Move ONLY the single main thread onto the #1 big+largest-L3 core at startup
 * when libgomp already pinned it to cpu 0 (0 worker threads spawned -> 100% fork-safe!). */
__attribute__((constructor))
static void
ngspice_linux_pin_main_ctor(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    if (!s_linux_hetero_rank_ok || t->n_ranked_cpus <= 1)
        return;
    if (omp_get_num_places() > 1) {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(t->ranked_cpus[0], &one);
        (void)sched_setaffinity(0, sizeof(one), &one);
    }
}

void
ngspice_heal_thread_affinity(void)
{
    if (!s_linux_hetero_rank_ok)
        return;
    const OptPlatformTopology *t = ngspice_get_topo();
    int tid = omp_get_thread_num();
    if (tid >= 0 && tid < t->n_ranked_cpus) {
        int want = t->ranked_cpus[tid];
        if (__builtin_expect(sched_getcpu() != want, 0)) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(want, &one);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
    }
}

void
ngspice_ensure_big_first(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    if (!s_linux_hetero_rank_ok || t->n_ranked_cpus <= 1 || omp_in_parallel())
        return;
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || max_t == s_linux_rebound_nt)
        return;
    int n_bind = (max_t < t->n_ranked_cpus) ? max_t : t->n_ranked_cpus;
    #pragma omp parallel num_threads(max_t)
    {
        int tid = omp_get_thread_num();
        if (tid < n_bind) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(t->ranked_cpus[tid], &one);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
    }
    s_linux_rebound_nt = max_t;
}
#elif defined(_WIN32) && defined(USE_OMP) && NGSPICE_OPT_TOPOLOGY_AFFINITY
void
ngspice_heal_thread_affinity(void)
{
    if (!s_win32_hetero_rank_ok)
        return;
    const OptPlatformTopology *t = ngspice_get_topo();
    int tid = omp_get_thread_num();
    if (tid >= 0 && tid < t->n_ranked_cpus) {
        int want = t->ranked_cpus[tid];
        if (want >= 0 && want < 64 &&
            __builtin_expect((int)GetCurrentProcessorNumber() != want, 0)) {
            (void)SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1u << want);
        }
    }
}

void
ngspice_ensure_big_first(void)
{
    const OptPlatformTopology *t = ngspice_get_topo();
    if (!s_win32_hetero_rank_ok || t->n_ranked_cpus <= 1 || omp_in_parallel())
        return;
    int max_t = omp_get_max_threads();
    if (max_t <= 1 || max_t == s_win32_rebound_nt)
        return;
    int n_bind = (max_t < t->n_ranked_cpus) ? max_t : t->n_ranked_cpus;
    #pragma omp parallel num_threads(max_t)
    {
        int tid = omp_get_thread_num();
        if (tid < n_bind) {
            int want = t->ranked_cpus[tid];
            if (want >= 0 && want < 64)
                (void)SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1u << want);
        }
    }
    s_win32_rebound_nt = max_t;
}
#else
void
ngspice_heal_thread_affinity(void)
{
}

void
ngspice_ensure_big_first(void)
{
}
#endif

#ifdef USE_OMP
#include "ngspice/cktdefs.h"

static const void *s_omp_ckt = NULL;
static int s_omp_max_t = 0;
static int s_omp_peak_work = 0;
static int s_omp_peak_nz = 0;
static int s_omp_team_nt = 1;

#if defined(__linux__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
static int s_orig_saved = 0;
static cpu_set_t s_orig_cpuset;
static int s_disc_max_t = 0;
static int s_n_native = 0;
static cpu_set_t s_native_mask[256];
static int s_n_ordered = 0;
static int s_ordered[256];
static int s_custom_pinned = 0;
static int s_bound_team_nt = 0;

__attribute__((constructor))
static void
ngspice_save_init_cpuset(void)
{
    CPU_ZERO(&s_orig_cpuset);
    if (sched_getaffinity(0, sizeof(cpu_set_t), &s_orig_cpuset) == 0)
        s_orig_saved = 1;
}

static void
ngspice_restore_native_affinity(int max_threads)
{
    if (!s_custom_pinned || omp_in_parallel())
        return;
    int nt = s_n_native;
    if (max_threads > nt)
        nt = (max_threads <= 256) ? max_threads : 256;
    if (nt > 1) {
        #pragma omp parallel num_threads(nt)
        {
            int tid = omp_get_thread_num();
            if (tid < s_n_native)
                (void)sched_setaffinity(0, sizeof(cpu_set_t), &s_native_mask[tid]);
            else if (s_orig_saved)
                (void)sched_setaffinity(0, sizeof(cpu_set_t), &s_orig_cpuset);
        }
    } else if (s_n_native > 0) {
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &s_native_mask[0]);
    } else if (s_orig_saved) {
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &s_orig_cpuset);
    }
    s_custom_pinned = 0;
    s_bound_team_nt = 0;
}

static void
ngspice_discover_ccds_once(int max_threads)
{
    if (max_threads <= 1 || s_disc_max_t == max_threads || omp_in_parallel())
        return;
    if (!s_orig_saved) {
        CPU_ZERO(&s_orig_cpuset);
        (void)sched_getaffinity(0, sizeof(cpu_set_t), &s_orig_cpuset);
        s_orig_saved = 1;
    }
    if (s_custom_pinned) {
        /* Restore full process cpuset on tid 0 before spawning a resized discovery team */
        if (s_orig_saved)
            (void)sched_setaffinity(0, sizeof(cpu_set_t), &s_orig_cpuset);
        s_custom_pinned = 0;
        s_bound_team_nt = 0;
    }
    s_disc_max_t = max_threads;
    s_n_ordered = 0;
    s_n_native = 0;
    if (getenv("NGSPICE_NO_CCD_REBIND") != NULL || opt_linux_affinity_disabled())
        return;

    enum { MAX_CPUS = 512 };
    int nt = (max_threads <= 256) ? max_threads : 256;

    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        CPU_ZERO(&s_native_mask[tid]);
        (void)sched_getaffinity(0, sizeof(cpu_set_t), &s_native_mask[tid]);
    }
    s_n_native = nt;

    cpu_set_t umask;
    CPU_ZERO(&umask);
    for (int t = 0; t < nt; t++)
        CPU_OR(&umask, &umask, &s_native_mask[t]);

    int avail[MAX_CPUS];
    int c_numa[MAX_CPUS];
    int c_l3[MAX_CPUS];
    int n_avail = 0;
    int lim = (CPU_SETSIZE < MAX_CPUS) ? CPU_SETSIZE : MAX_CPUS;
    for (int c = 0; c < lim; c++) {
        if (!CPU_ISSET(c, &umask))
            continue;
        int nd = 0;
        char path[128];
        for (int k = 0; k < 8; k++) {
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/node%d", c, k);
            if (access(path, F_OK) == 0) {
                nd = k;
                break;
            }
        }
        int l3 = c;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", c);
        FILE *fp = fopen(path, "r");
        if (fp) {
            char buf[64];
            if (fgets(buf, sizeof(buf), fp))
                l3 = atoi(buf);
            fclose(fp);
        }
        avail[n_avail] = c;
        c_numa[n_avail] = nd;
        c_l3[n_avail] = l3;
        n_avail++;
    }

    if (n_avail < nt)
        return;

    int ccd_numa[MAX_CPUS], ccd_l3[MAX_CPUS], ccd_cnt[MAX_CPUS];
    int n_ccds = 0;
    for (int i = 0; i < n_avail; i++) {
        int found = -1;
        for (int g = 0; g < n_ccds; g++) {
            if (ccd_numa[g] == c_numa[i] && ccd_l3[g] == c_l3[i]) {
                found = g;
                break;
            }
        }
        if (found >= 0) {
            ccd_cnt[found]++;
        } else {
            ccd_numa[n_ccds] = c_numa[i];
            ccd_l3[n_ccds] = c_l3[i];
            ccd_cnt[n_ccds] = 1;
            n_ccds++;
        }
    }

    int numa_full[8] = {0}, numa_tot[8] = {0};
    for (int g = 0; g < n_ccds; g++) {
        int nd = (ccd_numa[g] >= 0 && ccd_numa[g] < 8) ? ccd_numa[g] : 0;
        if (ccd_cnt[g] >= 8)
            numa_full[nd]++;
        numa_tot[nd] += ccd_cnt[g];
    }

    int ccd_ord[MAX_CPUS];
    for (int g = 0; g < n_ccds; g++)
        ccd_ord[g] = g;
    for (int a = 0; a < n_ccds; a++) {
        for (int b = a + 1; b < n_ccds; b++) {
            int ga = ccd_ord[a], gb = ccd_ord[b];
            int na = (ccd_numa[ga] >= 0 && ccd_numa[ga] < 8) ? ccd_numa[ga] : 0;
            int nb = (ccd_numa[gb] >= 0 && ccd_numa[gb] < 8) ? ccd_numa[gb] : 0;
            int swap = 0;
            if (na != nb) {
                if (numa_full[nb] != numa_full[na])
                    swap = (numa_full[nb] > numa_full[na]);
                else if (numa_tot[nb] != numa_tot[na])
                    swap = (numa_tot[nb] > numa_tot[na]);
                else
                    swap = (nb < na);
            } else if (ccd_cnt[gb] != ccd_cnt[ga]) {
                swap = (ccd_cnt[gb] > ccd_cnt[ga]);
            } else {
                swap = (ccd_l3[gb] < ccd_l3[ga]);
            }
            if (swap) {
                ccd_ord[a] = gb;
                ccd_ord[b] = ga;
            }
        }
    }

    int out = 0;
    for (int a = 0; a < n_ccds && out < nt; a++) {
        int g = ccd_ord[a];
        for (int i = 0; i < n_avail && out < nt; i++) {
            if (c_numa[i] == ccd_numa[g] && c_l3[i] == ccd_l3[g])
                s_ordered[out++] = avail[i];
        }
    }
    s_n_ordered = out;
}

static void
ngspice_ensure_omp_team_bound(int max_threads, int team_nt, int allow_custom_pin)
{
    if (omp_in_parallel())
        return;
    if (!allow_custom_pin || team_nt <= 1) {
        if (s_custom_pinned)
            ngspice_restore_native_affinity(max_threads);
        return;
    }
    ngspice_discover_ccds_once(max_threads);
    if (s_custom_pinned && s_bound_team_nt == team_nt)
        return;
    if (s_n_ordered < team_nt)
        return;
    if (s_custom_pinned)
        ngspice_restore_native_affinity(max_threads);

    /* Materialize pool->last_team of size team_nt FIRST so libgomp finishes its own
     * gomp_init_thread_affinity, then pin threads 0..team_nt-1 onto fullest L3 CCDs.
     * Only enabled when KLU_factor/refactor cannot enter #pragma omp parallel
     * (!CKTkluMODE or Symbolic->n < 2048), guaranteeing pool->last_team never
     * resizes and zero cross-module core collisions with gomp_places_list[].
     */
    #pragma omp parallel num_threads(team_nt)
    {
        int tid = omp_get_thread_num();
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(s_ordered[tid], &one);
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &one);
    }
    s_custom_pinned = 1;
    s_bound_team_nt = team_nt;
}
#endif

void
ngspice_note_circuit_work(const void *ckt, int work, int nz)
{
    if (work < 128 && nz == 0) {
        if (ckt != s_omp_ckt) {
            s_omp_ckt = ckt;
            s_omp_peak_work = work;
            s_omp_peak_nz = 0;
            s_omp_team_nt = 1;
        }
        return;
    }
    int max_t = omp_get_max_threads();
    if (ckt != s_omp_ckt || max_t != s_omp_max_t) {
        s_omp_ckt = ckt;
        s_omp_max_t = max_t;
        s_omp_peak_work = 0;
        s_omp_peak_nz = 0;
        s_omp_team_nt = 1;
    }
    int changed = 0;
    if (work > s_omp_peak_work) {
        s_omp_peak_work = work;
        changed = 1;
    }
    if (nz > s_omp_peak_nz) {
        s_omp_peak_nz = nz;
        changed = 1;
    }
    if (changed) {
        int w = s_omp_peak_work;
        if (max_t <= 1 || w < 128) {
            s_omp_team_nt = 1;
        } else {
            int cap;
            if (w < 1500 || (w < 4000 && (long long)s_omp_peak_nz > 20LL * (long long)w))
                cap = 4;
            else if (w < 32000)
                cap = 8;
            else if (w < 60000)
                cap = 16;
            else if (w < 120000)
                cap = 32;
            else
                cap = max_t;
            s_omp_team_nt = (max_t < cap) ? max_t : cap;
        }
    }
}

int
ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work)
{
    if (local_work < min_par_work)
        return 1;
    int max_t = omp_get_max_threads();
    if (max_t <= 1)
        return 1;
    if (ckt != s_omp_ckt || max_t != s_omp_max_t)
        ngspice_note_circuit_work(ckt, local_work, 0);
    int nt = s_omp_team_nt;
    if (nt <= 1)
        return 1;
#if defined(__linux__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
    int allow_custom_pin = 0;
    const char *proc_bind = getenv("OMP_PROC_BIND");
    int gomp_manages_places = (proc_bind != NULL && *proc_bind != '\0' && strcmp(proc_bind, "false") != 0 && strcmp(proc_bind, "FALSE") != 0);
    if (!gomp_manages_places && ckt != NULL && nt <= 16) {
        const CKTcircuit *c = (const CKTcircuit *)ckt;
        int other_par_possible = (c->CKTmaxEqNum >= 8192);
#ifdef KLU
        if (c->CKTkluMODE && c->CKTmaxEqNum >= 2049)
            other_par_possible = 1;
#endif
        if (!other_par_possible)
            allow_custom_pin = 1;
    }
    ngspice_ensure_omp_team_bound(max_t, nt, allow_custom_pin);
#elif defined(__APPLE__) && NGSPICE_OPT_TOPOLOGY_AFFINITY
    ngspice_apple_ensure_omp_qos(nt);
#endif
    return nt;
}
#endif
