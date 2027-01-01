/* One step of the flux form of Dyne's built-in solvers (heat, wave, vibration) for one part of a grid: the definition is
 * in crates/dyne-split/src/builtin_run.rs. Compiled by NVIDIA's compiler for a GPU, and by a C compiler for the tests.
 * The text that compiles it puts `#define REAL double` or `float` before it.
 *
 * A unit has `faces` faces, two per axis, the lower one first. For face f of unit v:
 *   nb[f * n + v]  the place of the neighbour in u, NO_FACE, or FIXED: a neighbour that always has the value 0
 *   k[f * n + v]   the face's coefficient
 * u has the part's n units, then the values received from other parts.
 *
 * The operations and their order are those of the solver on the CPU, if the compiler joins no multiplication with an
 * addition (--fmad=false, -ffp-contract=off).
 *
 * Written by an AI assistant (Claude Code), 2027-01-01. */
#define NO_FACE (-1)
#define FIXED (-2)

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define EACH static __device__ __forceinline__
#else
#define EACH static inline
#endif

/* leapfrog: wave and vibration, whose new value needs the one before; first: their first step, from rest. */
EACH void flux_unit(int v, int n, int faces, int leapfrog, int first, const int *nb, const REAL *k, const REAL *u, const REAL *before, REAL *out)
{
    const REAL here = u[v];
    REAL acc = (REAL)0;
    for (int f = 0; f < faces; f++) {
        const int at = nb[f * n + v];
        REAL gained = (REAL)0;
        if (at != NO_FACE) {
            const REAL there = at == FIXED ? (REAL)0 : u[at];
            const REAL kf = leapfrog && first ? (REAL)0.5 * k[f * n + v] : k[f * n + v];
            /* the flux goes from the upper side to the lower one: seen from above it is taken away */
            gained = f % 2 == 0 ? -(kf * (here - there)) : kf * (there - here);
        }
        acc = f == 0 ? gained : acc + gained;
    }
    out[v] = leapfrog && !first ? ((REAL)2 * here - before[v]) + acc : here + acc;
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
extern "C" __global__ void flux_step(int n, int faces, int leapfrog, int first, const int *nb, const REAL *k, const REAL *u, const REAL *before, REAL *out)
{
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) flux_unit(v, n, faces, leapfrog, first, nb, k, u, before, out);
}
#else
void flux_step(int n, int faces, int leapfrog, int first, const int *nb, const REAL *k, const REAL *u, const REAL *before, REAL *out)
{
    for (int v = 0; v < n; v++) flux_unit(v, n, faces, leapfrog, first, nb, k, u, before, out);
}
#endif
