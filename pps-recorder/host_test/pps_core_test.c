/* Host test of the PPS recorder's core (issue #291). Prints PASS on the last line when every check holds. */
#include <stdio.h>
#include <string.h>

#include "pps_core.h"

static int fails;
#define CHECK(cond)                                              \
    do {                                                         \
        if (!(cond)) {                                           \
            printf("FAIL line %d: %s\n", __LINE__, #cond);       \
            fails++;                                             \
        }                                                        \
    } while (0)

int main(void)
{
    /* Unwrap: a timer at 80 MHz read once a second for 10 minutes (wraps every 53.7 s). */
    int64_t last = 0, truth = 0;
    for (int s = 0; s < 600; s++) {
        truth += 80000000;
        last = pps_unwrap(last, (uint32_t)truth);
        CHECK(last == truth);
    }
    /* Out of order by a little, across a wrap: an edge 1 ms before the last value read. */
    int64_t base = ((int64_t)1 << 32) + 50; /* just after a wrap */
    CHECK(pps_unwrap(base, (uint32_t)(base - 80000)) == base - 80000);
    CHECK(pps_unwrap(base, (uint32_t)(base + 26 * 80000000LL)) == base + 26 * 80000000LL);
    CHECK(pps_unwrap(base, (uint32_t)(base - 26 * 80000000LL)) == base - 26 * 80000000LL);

    /* Offset: second timer started 12345 ticks after the first; catches 7 and 9 ticks apart. */
    int64_t a = 1000000, b = 1000000 + 7 - 12345, c = 1000000 + 7 + 9;
    CHECK(pps_offset(a, b, c) == -12345 - 1); /* (a + c) / 2 = a + 8, so b - mid = 7 - 8 - 12345 */
    CHECK(pps_offset(10, 5, 10) == -5);
    CHECK(pps_offset(-3, 0, -4) == 4); /* (-7) / 2 rounded down = -4 */

    /* Ticks to ns at 80 MHz: 12.5 ns per tick. */
    CHECK(pps_ticks_to_ns(80000000, 80000000) == 1000000000);
    CHECK(pps_ticks_to_ns(3, 80000000) == 37); /* 37.5 rounded down */
    CHECK(pps_ticks_to_ns(-80, 80000000) == -1000);
    CHECK(pps_ticks_to_ns(600LL * 3600 * 80000000, 80000000) == 600LL * 3600 * 1000000000);

    /* Line format. */
    char buf[48];
    CHECK(pps_format_edge(buf, sizeof buf, 4, 1, 123456789012LL) == (int)strlen("E,4,1,123456789012\n"));
    CHECK(strcmp(buf, "E,4,1,123456789012\n") == 0);
    CHECK(pps_format_edge(buf, 8, 4, 1, 123456789012LL) == -1);

    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
