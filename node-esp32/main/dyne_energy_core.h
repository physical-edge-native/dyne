/* Schedule of the energy measurement's sending state (issue #310): pure arithmetic, tested on the host. */
#pragma once
#include <stdint.h>

/* Messages due after elapsed_us at rate_per_s, so that sending "until sent == due" keeps the average rate exact
 * without drift. Never negative; 0 for a non-positive rate or elapsed time. */
int64_t dyne_energy_due(int64_t elapsed_us, int32_t rate_per_s);

/* Checks a request; returns NULL if it is valid, otherwise a short reason. Limits: 1..1400 bytes (one UDP datagram
 * without fragmentation), 1..1000 messages per second (the 1 ms tick), 1..3600 seconds. */
const char *dyne_energy_check(int32_t bytes, int32_t rate_per_s, int32_t seconds);

/* Checks an energy_radio request (issue #466); NULL if valid. Limits: 1..3600 seconds off; marker pin -1 (none) or
 * 0..33 (the ESP32's pins 34..39 are inputs only). */
const char *dyne_energy_check_radio(int32_t off_s, int32_t mark_gpio);

/* Checks a marker pin alone: -1 (none) or an output-capable pin of the ESP32 (0..33). NULL if valid. */
const char *dyne_energy_check_mark(int32_t mark_gpio);
