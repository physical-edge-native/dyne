/* Schedule of the energy measurement's sending state (issue #310). See dyne_energy_core.h. */
#include "dyne_energy_core.h"

#include <stddef.h>

int64_t dyne_energy_due(int64_t elapsed_us, int32_t rate_per_s)
{
    if (elapsed_us <= 0 || rate_per_s <= 0) return 0;
    /* elapsed_us * rate fits in int64 for any elapsed time below about 290 years at 1000/s */
    return elapsed_us * (int64_t)rate_per_s / 1000000;
}

const char *dyne_energy_check(int32_t bytes, int32_t rate_per_s, int32_t seconds)
{
    if (bytes < 1 || bytes > 1400) return "bytes must be 1..1400";
    if (rate_per_s < 1 || rate_per_s > 1000) return "rate must be 1..1000 per second";
    if (seconds < 1 || seconds > 3600) return "seconds must be 1..3600";
    return NULL;
}

const char *dyne_energy_check_mark(int32_t mark_gpio)
{
    if (mark_gpio == -1) return NULL;
    if (mark_gpio < 0 || mark_gpio > 33) return "mark_gpio must be -1 or an output pin 0..33";
    return NULL;
}

const char *dyne_energy_check_radio(int32_t off_s, int32_t mark_gpio)
{
    if (off_s < 1 || off_s > 3600) return "off_s must be 1..3600";
    return dyne_energy_check_mark(mark_gpio);
}
