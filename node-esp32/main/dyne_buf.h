/*
 * Text and checksums in pieces, without a buffer that can overrun (2027-01-01, GitHub issue #594).
 * snprintf returns the length the whole text would have had. Adding that to an offset without a check points past the
 * end of the buffer as soon as a text is cut, and "size - offset" then is a huge number: the next call writes there.
 * No ESP-IDF in here; node-esp32/host_test/buf_test.c checks it on a PC.
 * Written with an AI assistant (Claude Code).
 */
#pragma once
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Appends to the text of length `at` in `buf` of `cap` bytes (cap > 0). What does not fit is cut. Returns the new length,
 * at most cap - 1: it can always be given to the next call, and the text always ends with 0. */
__attribute__((format(printf, 4, 5), unused))
static size_t dyne_buf_add(char *buf, size_t cap, size_t at, const char *fmt, ...)
{
    if (at >= cap) at = cap - 1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + at, cap - at, fmt, ap);
    va_end(ap);
    if (n < 0) {
        buf[at] = 0;
        return at;
    }
    return (size_t)n < cap - at ? at + (size_t)n : cap - 1;
}

/* CRC-32 (as dyne_crc32) of bytes that come in pieces: start with crc = 0, give each result to the next call */
__attribute__((unused))
static uint32_t dyne_crc32_add(uint32_t crc, const uint8_t *d, size_t len)
{
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) {
            uint32_t m = -(c & 1u);
            c = (c >> 1) ^ (0xEDB88320u & m);
        }
    }
    return ~c;
}
