/*
 * Malformed-input checks for the firmware's C decoder of wire format v2 and its envelope
 * (main/dyne_wire2.c), on the PC (issue #230, step 2). The Rust decoders have the same checks
 * in crates/dyne-wire/tests/malformed_input.rs.
 *
 * Received datagrams come from the network, so for any input the decoder must return a code,
 * and when it accepts a message, the payload length it accepted must be exactly what the
 * message's counts declare. Inputs: hand-written limits of the count fields, every truncation
 * of valid messages, and fixed-seed random and mutated datagrams (same inputs on every OS).
 *
 * Build and run from the repository root (scripts/ci-check.sh does this):
 *   cc -std=c11 -Wall -Wextra -O2 -Inode-esp32/main node-esp32/host_test/wire2_malformed_test.c \
 *      node-esp32/main/dyne_wire2.c -o wire2_malformed_test && ./wire2_malformed_test
 * The last line is PASS.
 *
 * Written by an AI assistant (Claude Code).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "dyne_wire2.h"

static int failures;

static void check(int ok, const char *what, unsigned long long a, unsigned long long b)
{
    if (!ok) {
        if (failures < 10) printf("FAIL: %s (%llu, %llu)\n", what, a, b);
        failures++;
    }
}

static void put32(uint8_t *b, uint32_t v)
{
    for (int i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8 * i));
}

static uint32_t get32(const uint8_t *b)
{
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

/* xorshift64*, fixed seed */
static uint64_t rng_state = 0x5EED0230C0DEull;
static uint64_t rnd(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1Dull;
}

/* If dyne_v2_peek accepts raw[0..len), the payload must match its declared counts exactly. */
static void peek_and_verify(const uint8_t *raw, size_t len)
{
    uint8_t kind; uint32_t src; uint64_t step;
    if (dyne_v2_peek(raw, len, &kind, &src, &step) != 0) return;
    size_t rest = len - DYNE_V2_HDR_LEN;
    const uint8_t *p = raw + DYNE_V2_HDR_LEN;
    switch (kind) {
    case DYNE_V2_KIND_IFACE_SCALAR: check(rest == 16, "scalar length", rest, 16); break;
    case DYNE_V2_KIND_POSITION:     check(rest == 40, "position length", rest, 40); break;
    case DYNE_V2_KIND_HEARSAY:      check(rest == 32, "hearsay length", rest, 32); break;
    case DYNE_V2_KIND_IFACE_BAND: {
        /* count * per_point fits in 64 bits; compare without multiplying by 8 */
        uint64_t n = (uint64_t)get32(p) * get32(p + 4);
        check(rest >= 8 && (rest - 8) % 8 == 0 && n == (rest - 8) / 8, "band counts match length", n, rest);
        break;
    }
    case DYNE_V2_KIND_RANGE_FRAME: {
        uint64_t n = get32(p);
        check(rest >= 8 && (rest - 8) % 16 == 0 && n == (rest - 8) / 16, "range counts match length", n, rest);
        break;
    }
    case DYNE_V2_KIND_RAYS: {
        uint64_t n = get32(p);
        check(rest >= 8 && (rest - 8) % 40 == 0 && n == (rest - 8) / 40, "ray counts match length", n, rest);
        break;
    }
    default: check(0, "accepted an unknown kind", kind, 0);
    }
}

/* A message of `kind` with a payload area of `plen` bytes whose first 8 bytes are a, b. */
static size_t raw_message(uint8_t *m, uint8_t kind, uint32_t a, uint32_t b, size_t plen)
{
    memset(m, 0, DYNE_V2_HDR_LEN + 8 + plen);
    m[0] = DYNE_V2_VERSION;
    m[1] = kind;
    m[2] = 255;
    put32(m + 4, 5);
    put32(m + DYNE_V2_HDR_LEN, a);
    put32(m + DYNE_V2_HDR_LEN + 4, b);
    return DYNE_V2_HDR_LEN + plen;
}

int main(void)
{
    static uint8_t m[4096];
    static uint8_t d[DYNE_ENV_MAX_DATAGRAM + 64];
    const uint32_t big[] = {0xFFFFFFFFu, 0x80000000u, 0x40000000u, 0x20000000u, 1u << 16,
                            0x04000001u, 0, 1, 2};
    const size_t nbig = sizeof big / sizeof big[0];

    /* 1. Count fields at their limits, for each variable kind and a few payload lengths. */
    const uint8_t vkinds[] = {DYNE_V2_KIND_IFACE_BAND, DYNE_V2_KIND_RANGE_FRAME, DYNE_V2_KIND_RAYS};
    for (size_t k = 0; k < 3; k++)
        for (size_t i = 0; i < nbig; i++)
            for (size_t j = 0; j < nbig; j++)
                for (size_t pl = 8; pl <= 88; pl += 8)
                    peek_and_verify(m, raw_message(m, vkinds[k], big[i], big[j], pl));

    /* 2. A valid band message (count 3, per_point 2) and every truncation of it. */
    size_t good = raw_message(m, DYNE_V2_KIND_IFACE_BAND, 3, 2, 8 + 8 * 6);
    uint8_t kind; uint32_t src; uint64_t step;
    check(dyne_v2_peek(m, good, &kind, &src, &step) == 0, "valid band accepted", good, 0);
    for (size_t cut = 0; cut < good; cut++)
        check(dyne_v2_peek(m, cut, &kind, &src, &step) != 0, "truncation rejected", cut, good);

    /* 3. Random and mutated messages, also framed as a delivery unit and as an envelope. */
    for (int it = 0; it < 20000; it++) {
        size_t len;
        if (rnd() % 2) {
            len = raw_message(m, (uint8_t)(rnd() % 7), 3, 2, 8 + 8 * 6);
            for (int f = 0; f < 1 + (int)(rnd() % 4); f++) m[rnd() % len] = (uint8_t)rnd();
        } else {
            len = (size_t)(rnd() % 200);
            for (size_t i = 0; i < len; i++) m[i] = (uint8_t)rnd();
            if (len > 1) { m[0] = DYNE_V2_VERSION; m[1] = (uint8_t)(rnd() % 7); }
        }
        peek_and_verify(m, len);

        /* delivery unit: [u32 len][message], length prefix sometimes wrong */
        size_t ulen = 4 + len;
        if (ulen <= DYNE_ENV_MAX_PAYLOAD) {
            static uint8_t u[DYNE_ENV_MAX_PAYLOAD];
            put32(u, rnd() % 4 ? (uint32_t)len : (uint32_t)rnd());
            memcpy(u + 4, m, len);
            (void)dyne_env_check_unit(u, ulen, 5, 0);

            /* envelope around it; then corrupt and decode */
            dyne_env_hdr_t h = {3, 7, 5, 0};
            int dl = dyne_env_encode(d, sizeof d, &h, u, ulen);
            size_t dlen = dl > 0 ? (size_t)dl : (size_t)(rnd() % sizeof d);
            if (dl <= 0) for (size_t i = 0; i < dlen; i++) d[i] = (uint8_t)rnd();
            if (rnd() % 2) d[rnd() % (dlen ? dlen : 1)] = (uint8_t)rnd();
            if (rnd() % 4 == 0 && dlen >= 24) put32(d + 20, (uint32_t)rnd());
            dyne_env_hdr_t out;
            const uint8_t *pp; size_t pl;
            if (dyne_env_decode(d, dlen, &out, &pp, &pl) == 0) {
                check(pp == d + DYNE_ENV_HDR_LEN && pl + DYNE_ENV_HDR_LEN + DYNE_ENV_CRC_LEN == dlen,
                      "envelope payload inside datagram", pl, dlen);
                check(get32(d + 20) == pl, "envelope length field", get32(d + 20), pl);
            }
        }
    }

    printf("%d failure(s)\n", failures);
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
