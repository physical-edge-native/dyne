/* Parts of the PPS recorder that do not depend on ESP-IDF (issue #291). See pps_core.h. */
#include "pps_core.h"

#include <stdio.h>

int64_t pps_unwrap(int64_t last, uint32_t cap)
{
    int32_t d = (int32_t)(cap - (uint32_t)last);
    return last + d;
}

int64_t pps_offset(int64_t a, int64_t b, int64_t c)
{
    int64_t s = a + c;
    int64_t mid = s >= 0 ? s / 2 : -((-s + 1) / 2);
    return b - mid;
}

int64_t pps_ticks_to_ns(int64_t ticks, uint32_t res_hz)
{
    int64_t neg = ticks < 0;
    uint64_t t = (uint64_t)(neg ? -ticks : ticks);
    uint64_t ns = (t / res_hz) * 1000000000ULL + (t % res_hz) * 1000000000ULL / res_hz;
    return neg ? -(int64_t)ns : (int64_t)ns;
}

int pps_format_edge(char *buf, size_t size, int input, int level, int64_t t_ns)
{
    int n = snprintf(buf, size, "E,%d,%d,%lld\n", input, level ? 1 : 0, (long long)t_ns);
    return (n < 0 || (size_t)n >= size) ? -1 : n;
}
