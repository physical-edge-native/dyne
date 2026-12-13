/* Parts of the PPS recorder that do not depend on ESP-IDF (issue #291), so they can be tested on the host. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* Extend a 32-bit capture value to 64 bits, given the last extended value of the same timer.
 * Correct while the two are less than 2^31 ticks apart (26.8 s at 80 MHz), in either direction:
 * edges of different inputs can arrive slightly out of order. */
int64_t pps_unwrap(int64_t last, uint32_t cap);

/* Offset of a second timer against the first, from three software catches made back to back:
 * a (first timer), b (second timer), c (first timer). The second timer's value b was taken between a and c,
 * so the first timer read (a + c) / 2 at that moment. Returns b - (a + c) / 2, rounded down. */
int64_t pps_offset(int64_t a, int64_t b, int64_t c);

/* Ticks of a timer running at res_hz, converted to nanoseconds without overflow for any non-negative ticks
 * below 2^63 / 1e9 * res_hz. */
int64_t pps_ticks_to_ns(int64_t ticks, uint32_t res_hz);

/* One edge as a text line: "E,<input>,<level>,<t_ns>\n". Returns the length, or -1 if buf is too small. */
int pps_format_edge(char *buf, size_t size, int input, int level, int64_t t_ns);
