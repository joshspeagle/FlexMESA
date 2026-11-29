/*
 * Linker wrapper for LAPACK DGEEV (#807): records the exact arguments MESA
 * passes to the SDK library and the outputs the library returns. Link with
 * -Wl,--wrap=dgeev_. It changes no MESA source and no arithmetic: the input
 * matrix is copied before the real call (DGEEV overwrites A), and the real
 * routine is called with the caller's own arguments.
 *
 * In MESA 26.4.1 the only DGEEV caller in an RSP case is the linear
 * nonadiabatic analysis (star/private/rsp_lina.f90:935-936):
 *   call DGEEV('n','v',NZN3,LLL,LD_LLL,WRx,WIx,VLx,LD_VL,VRx,LD_VR,
 *              WORKx,4*NZN3,INFO)
 *
 * Output: $DGEEV_TAP_DIR (default "dgeev_tap") / call_NNNN.txt for the first
 * DGEEV_TAP_MAX_CALLS (default 4) calls. Reals are IEEE-754 binary64 bit
 * patterns in hexadecimal; indices are 1-based as in the Fortran.
 *   jobvl/jobvr/n/lda/ldvl/ldvr/lwork   scalar arguments
 *   A i j hex       every nonzero input A(i,j), column-major order
 *   info / work1    INFO and WORK(1) on return
 *   WR k hex, WI k hex   all eigenvalues in LAPACK's order
 *   VRX j hex       XOR of the bit patterns of column j of VR (all columns)
 *   VR i j hex      full columns for the NPAIR complex pairs with the
 *                   smallest WI above 1e-9 (both columns of each pair)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define NPAIR 8

extern void __real_dgeev_(const char *jobvl, const char *jobvr, const int *n,
                          double *a, const int *lda, double *wr, double *wi,
                          double *vl, const int *ldvl, double *vr,
                          const int *ldvr, double *work, const int *lwork,
                          int *info, size_t len_jobvl, size_t len_jobvr);

static uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static int call_count = 0;

void __wrap_dgeev_(const char *jobvl, const char *jobvr, const int *n,
                   double *a, const int *lda, double *wr, double *wi,
                   double *vl, const int *ldvl, double *vr, const int *ldvr,
                   double *work, const int *lwork, int *info,
                   size_t len_jobvl, size_t len_jobvr) {
    const char *dir = getenv("DGEEV_TAP_DIR");
    const char *max_env = getenv("DGEEV_TAP_MAX_CALLS");
    int max_calls = max_env ? atoi(max_env) : 4;
    int nn = *n, ld = *lda;
    int call_no = ++call_count;
    FILE *out = NULL;
    if (call_no <= max_calls) {
        char path[4096];
        if (!dir) dir = "dgeev_tap";
        mkdir(dir, 0755);
        snprintf(path, sizeof path, "%s/call_%04d.txt", dir, call_no);
        out = fopen(path, "w");
    }
    if (out) {
        fprintf(out, "jobvl %c\njobvr %c\nn %d\nlda %d\nldvl %d\nldvr %d\n"
                     "lwork %d\n",
                jobvl[0], jobvr[0], nn, ld, *ldvl, *ldvr, *lwork);
        for (int j = 0; j < nn; j++)
            for (int i = 0; i < nn; i++) {
                double v = a[i + (size_t)j * ld];
                if (bits(v) != 0)
                    fprintf(out, "A %d %d %016llX\n", i + 1, j + 1,
                            (unsigned long long)bits(v));
            }
    }
    __real_dgeev_(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work,
                  lwork, info, len_jobvl, len_jobvr);
    if (!out) return;
    fprintf(out, "info %d\nwork1 %016llX\n", *info,
            (unsigned long long)bits(work[0]));
    for (int k = 0; k < nn; k++)
        fprintf(out, "WR %d %016llX\n", k + 1, (unsigned long long)bits(wr[k]));
    for (int k = 0; k < nn; k++)
        fprintf(out, "WI %d %016llX\n", k + 1, (unsigned long long)bits(wi[k]));
    int want_v = (jobvr[0] == 'V' || jobvr[0] == 'v');
    if (want_v) {
        int ldr = *ldvr;
        for (int j = 0; j < nn; j++) {
            uint64_t x = 0;
            for (int i = 0; i < nn; i++) x ^= bits(vr[i + (size_t)j * ldr]);
            fprintf(out, "VRX %d %016llX\n", j + 1, (unsigned long long)x);
        }
        /* Choose the NPAIR pairs with the smallest WI > 1e-9 (first column of
         * each pair has WI > 0, its conjugate partner follows). */
        int chosen[NPAIR];
        int nchosen = 0;
        for (int p = 0; p < NPAIR; p++) {
            int best = -1;
            for (int j = 0; j + 1 < nn; j++) {
                if (!(wi[j] > 1e-9)) continue;
                int used = 0;
                for (int q = 0; q < nchosen; q++) used |= (chosen[q] == j);
                if (used) continue;
                if (best < 0 || wi[j] < wi[best]) best = j;
            }
            if (best < 0) break;
            chosen[nchosen++] = best;
        }
        for (int q = 0; q < nchosen; q++)
            for (int c = chosen[q]; c <= chosen[q] + 1; c++)
                for (int i = 0; i < nn; i++)
                    fprintf(out, "VR %d %d %016llX\n", i + 1, c + 1,
                            (unsigned long long)bits(vr[i + (size_t)c * ldr]));
    }
    fclose(out);
}
