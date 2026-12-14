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
#include <string.h>
#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#include <stdio.h>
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

#if NGSPICE_OPT_APPLE && defined(__aarch64__)
#include <stdint.h>

static double apple_cnt_inv_freq = 0.0;

static inline double
apple_fast_wtime(void)
{
    uint64_t cnt;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(cnt));
    if (__builtin_expect(apple_cnt_inv_freq == 0.0, 0)) {
        uint64_t frq;
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frq));
        apple_cnt_inv_freq = (frq > 0) ? (1.0 / (double)frq) : 1.0e-9;
    }
    return (double)cnt * apple_cnt_inv_freq;
}
#endif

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
#if NGSPICE_OPT_APPLE && defined(__aarch64__)
    return apple_fast_wtime() - timebegin.secs;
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

#ifdef USE_OMP
#include "ngspice/cktdefs.h"

static const void *s_omp_ckt = NULL;
static int s_omp_max_t = 0;
static int s_omp_peak_work = 0;
static int s_omp_peak_nz = 0;
static int s_omp_team_nt = 1;

#if defined(__linux__)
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
    if (getenv("NGSPICE_NO_CCD_REBIND") != NULL)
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
#if defined(__linux__)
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
#endif
    return nt;
}
#endif
