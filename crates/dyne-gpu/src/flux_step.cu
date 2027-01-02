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

/* What a unit with the value `here` gains through a face: the flux goes from the upper side to the lower one, and seen from
 * above it is taken away. */
EACH REAL gain(int lower, REAL k, REAL here, REAL there)
{
    return lower ? -(k * (here - there)) : k * (there - here);
}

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
            gained = gain(f % 2 == 0, kf, here, there);
        }
        acc = f == 0 ? gained : acc + gained;
    }
    out[v] = leapfrog && !first ? ((REAL)2 * here - before[v]) + acc : here + acc;
}

/* The same step for a slab of a grid: `count` layers of `d0 * d1` points each, without tables. The grid has `axes` axes and is
 * cut along the last one, on which it has `layers` layers; the slab's first one is number `first`, counted on below 0 and
 * beyond the end in a periodic grid. `whole`: the slab is the grid, and a periodic one goes on at its other end.
 * edge: 0 no face, 1 a neighbour that always has the value 0, 2 periodic. solid: one byte per point, or not read if
 * has_solid is 0. A neighbour beyond the loaded layers is missing: the outermost layer is then wrong, after the next step
 * the one beside it too; the caller loads as many layers around the slab as it computes steps.
 * leapfrog: 0 heat, 1 wave and vibration, 2 their first step (k is half the coefficient then). */
EACH void grid_unit(int v, int axes, int d0, int d1, int layers, int first, int count, int whole, int edge, int leapfrog, int has_solid, REAL k, const unsigned char *solid, const REAL *u, const REAL *before, REAL *out)
{
    const int layer = d0 * d1;
    const int l = v / layer, p = v % layer;
    const REAL here = u[v];
    REAL acc = (REAL)0;
    if (has_solid && solid[v]) {
        out[v] = (REAL)0;
        return;
    }
    for (int a = 0; a < axes; a++) {
        const int cut = a == axes - 1;
        const int n = cut ? layers : a == 0 ? d0 : d1;
        const int stride = cut ? layer : a == 0 ? 1 : d0;
        /* the place along the axis: in the grid, and along the cut in the slab too */
        int c = cut ? (first + l) % layers : a == 0 ? p % d0 : p / d0;
        if (c < 0) c += layers;
        for (int up = 0; up < 2; up++) {
            const int beyond = up ? c + 1 == n : c == 0;
            int at = v + (up ? stride : -stride);
            REAL gained = (REAL)0;
            int there = !beyond;
            if (beyond && edge == 2 && n > 1) {
                there = 1;
                if (!cut || whole) at = up ? v - (n - 1) * stride : v + (n - 1) * stride;
            }
            if (cut && !whole && there && (up ? l + 1 == count : l == 0)) there = -1; /* not loaded */
            if (there == 1 && has_solid && solid[at]) there = 0;
            if (there == 1) gained = gain(!up, k, here, u[at]);
            else if (there == 0 && edge == 1) gained = gain(!up, k, here, (REAL)0);
            acc = a == 0 && !up ? gained : acc + gained;
        }
    }
    out[v] = leapfrog == 1 ? ((REAL)2 * here - before[v]) + acc : here + acc;
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
extern "C" __global__ void flux_step(int n, int faces, int leapfrog, int first, const int *nb, const REAL *k, const REAL *u, const REAL *before, REAL *out)
{
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) flux_unit(v, n, faces, leapfrog, first, nb, k, u, before, out);
}

extern "C" __global__ void grid_step(int n, int axes, int d0, int d1, int layers, int first, int count, int whole, int edge, int leapfrog, int has_solid, REAL k, const unsigned char *solid, const REAL *u, const REAL *before, REAL *out)
{
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) grid_unit(v, axes, d0, d1, layers, first, count, whole, edge, leapfrog, has_solid, k, solid, u, before, out);
}
#else
void flux_step(int n, int faces, int leapfrog, int first, const int *nb, const REAL *k, const REAL *u, const REAL *before, REAL *out)
{
    for (int v = 0; v < n; v++) flux_unit(v, n, faces, leapfrog, first, nb, k, u, before, out);
}

void grid_step(int n, int axes, int d0, int d1, int layers, int first, int count, int whole, int edge, int leapfrog, int has_solid, REAL k, const unsigned char *solid, const REAL *u, const REAL *before, REAL *out)
{
    for (int v = 0; v < n; v++) grid_unit(v, axes, d0, d1, layers, first, count, whole, edge, leapfrog, has_solid, k, solid, u, before, out);
}
#endif
