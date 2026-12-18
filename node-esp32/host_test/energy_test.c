/* Host test of the energy measurement's sending schedule (issue #310). Prints PASS on the last line. */
#include <stdio.h>

#include "dyne_energy_core.h"

static int fails;
#define CHECK(c)                                                  \
    do {                                                          \
        if (!(c)) {                                               \
            printf("FAIL line %d: %s\n", __LINE__, #c);           \
            fails++;                                              \
        }                                                         \
    } while (0)

int main(void)
{
    CHECK(dyne_energy_due(0, 200) == 0);
    CHECK(dyne_energy_due(4999, 200) == 0);
    CHECK(dyne_energy_due(5000, 200) == 1);
    CHECK(dyne_energy_due(1000000, 200) == 200);
    CHECK(dyne_energy_due(60LL * 1000000, 200) == 12000);
    CHECK(dyne_energy_due(60LL * 1000000, 50) == 3000);
    CHECK(dyne_energy_due(3600LL * 1000000, 1000) == 3600000);
    CHECK(dyne_energy_due(-5, 200) == 0);
    CHECK(dyne_energy_due(1000000, 0) == 0);
    /* the same bytes per second at two message sizes, as the design record asks */
    CHECK(dyne_energy_due(60LL * 1000000, 200) * 256 == dyne_energy_due(60LL * 1000000, 50) * 1024);
    CHECK(dyne_energy_check(256, 200, 60) == NULL);
    CHECK(dyne_energy_check(1024, 50, 60) == NULL);
    CHECK(dyne_energy_check(0, 200, 60) != NULL);
    CHECK(dyne_energy_check(1401, 200, 60) != NULL);
    CHECK(dyne_energy_check(256, 1001, 60) != NULL);
    CHECK(dyne_energy_check(256, 200, 0) != NULL);
    /* issue #466: the radio-off state and the marker pin */
    CHECK(dyne_energy_check_radio(60, -1) == NULL);
    CHECK(dyne_energy_check_radio(3600, 26) == NULL);
    CHECK(dyne_energy_check_radio(0, -1) != NULL);
    CHECK(dyne_energy_check_radio(3601, -1) != NULL);
    CHECK(dyne_energy_check_radio(60, 34) != NULL); /* input-only pin */
    CHECK(dyne_energy_check_radio(60, -2) != NULL);
    CHECK(dyne_energy_check_mark(-1) == NULL);
    CHECK(dyne_energy_check_mark(2) == NULL);
    CHECK(dyne_energy_check_mark(39) != NULL);
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
