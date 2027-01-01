/* The newest input values of a small model's places (dyne_input_core.c, issue #608).
 * Written by an AI assistant (Claude Code), 2027-01-01. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../main/dyne_input_core.h"
#include "../main/dyne_wire2.h"

static int fails;
#define CHECK(c) do { if (!(c)) { printf("line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static void put32(uint8_t *b, uint32_t v) { for (int i = 0; i < 4; i++) b[i] = (uint8_t)(v >> (8 * i)); }

int main(void)
{
    double v[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, a[4] = { 10, 11, 12, 13 }, b[2] = { 20, NAN };
    int64_t t[4];
    dyne_input_t s;
    dyne_input_init(&s, v, t, 4, 2);
    dyne_input_age_t g = dyne_input_age(&s, 5000000);
    CHECK(g.from_file == 4 && g.newest_ms == -1 && g.oldest_ms == -1);

    CHECK(dyne_input_store(&s, 1, 2, 2, a, 1000000, 1000000) == DYNE_INPUT_OK);
    CHECK(v[1] == 2 && v[2] == 10 && v[5] == 13 && v[6] == 7);
    g = dyne_input_age(&s, 1250000);
    CHECK(g.from_file == 2 && g.newest_ms == 250 && g.oldest_ms == 250);
    /* newer for place 1, older than what place 2 has: only place 1 changes */
    t[2] = 3000000;
    double c[4] = { 30, 31, 32, 33 };
    CHECK(dyne_input_store(&s, 1, 2, 2, c, 2000000, 3000000) == DYNE_INPUT_OK && v[2] == 30 && v[4] == 12);
    CHECK(dyne_input_store(&s, 2, 1, 2, c, 2000000, 3000000) == DYNE_INPUT_OLD && v[4] == 12);
    /* a time after now counts as now, so it cannot keep later values out */
    CHECK(dyne_input_store(&s, 0, 1, 2, c, 9000000, 4000000) == DYNE_INPUT_OK && t[0] == 4000000);
    g = dyne_input_age(&s, 4000000);
    CHECK(g.from_file == 1 && g.newest_ms == 0 && g.oldest_ms == 2000);

    /* refused, and nothing changes */
    double before[8];
    memcpy(before, v, sizeof(v));
    CHECK(dyne_input_store(&s, 0, 1, 2, b, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(dyne_input_store(&s, 0, 2, 1, c, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(dyne_input_store(&s, 3, 2, 2, c, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(dyne_input_store(&s, 4, 1, 2, c, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(dyne_input_store(&s, 0xFFFFFFFFu, 2, 2, c, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(dyne_input_store(&s, 0, 0, 2, c, 5000000, 5000000) == DYNE_INPUT_REFUSED);
    CHECK(memcmp(before, v, sizeof(v)) == 0);

    /* the message of another device: places 1 and 2 with two values each */
    uint8_t m[4 + 24 + 8 + 32] = { 0 };
    put32(m, sizeof(m) - 4);
    m[4] = DYNE_V2_VERSION;
    m[5] = DYNE_V2_KIND_IFACE_BAND;
    put32(m + 8, 1);
    put32(m + 20, 77);
    put32(m + 28, 2);
    put32(m + 32, 2);
    memcpy(m + 36, a, 32);
    uint32_t first, places, per;
    int64_t at;
    const uint8_t *vals;
    CHECK(dyne_input_message(m, sizeof(m), &first, &places, &per, &at, &vals));
    CHECK(first == 1 && places == 2 && per == 2 && at == 77 && vals == m + 36);
    for (size_t n = 0; n < sizeof(m); n++) CHECK(!dyne_input_message(m, n, &first, &places, &per, &at, &vals));
    m[5] = DYNE_V2_KIND_RAYS;
    CHECK(!dyne_input_message(m, sizeof(m), &first, &places, &per, &at, &vals));

    char js[400];
    double in[2] = { 1.0, -0.0 }, out[1] = { 0.5 };
    CHECK(dyne_input_record(js, sizeof(js), 7, 2, &g, in, 2, out, 1) == (int)strlen(js));
    CHECK(!strcmp(js, "{\"use\":7,\"part\":2,\"from_file\":1,\"age_ms\":[0,2000],\"bits\":32,\"in\":\"3f80000080000000\",\"out\":\"3f000000\"}"));
    out[0] = 0.1; /* not a number of f32 */
    CHECK(dyne_input_record(js, sizeof(js), 7, 2, &g, in, 2, out, 1) == (int)strlen(js));
    CHECK(strstr(js, "\"bits\":64,\"in\":\"3ff00000000000008000000000000000\",\"out\":\"3fb999999999999a\"}"));
    CHECK(dyne_input_record(js, 100, 7, 2, &g, in, 2, out, 1) == -1);
    dyne_input_age_t big = { UINT32_MAX, INT32_MAX, INT32_MAX };
    CHECK(dyne_input_record(js, dyne_input_record_cap(0, 0), UINT64_MAX, UINT32_MAX, &big, in, 0, out, 0) < (int)dyne_input_record_cap(0, 0));
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
