/* The reader of a part's configuration in a solver's file (dyne_part_core.c, issue #573), on the PC.
 * cc -std=c11 -Wall -Wextra -Inode-esp32/main node-esp32/host_test/part_test.c node-esp32/main/dyne_part_core.c
 * Written by an AI assistant (Claude Code), 2027-01-01. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dyne_part_core.h"

static int fails;
#define CHECK(x) do { if (!(x)) { printf("line %d: %s\n", __LINE__, #x); fails++; } } while (0)

static const char TEXT[] = "{\"version\":1,\"part\":2,\"units\":[[0,3],[8,9]],\"links\":[[0,1],[5,7]],"
                           "\"cfg\":[[199,0],[28,5],[1999,1073741824],[101,9007199254740992]]}";

/* A copy of exactly the given length, so that a read beyond it is found by a memory checker */
static int read_copy(const char *s, size_t n, dyne_part_t *p)
{
    uint8_t *b = malloc(n ? n : 1);
    memcpy(b, s, n);
    int r = dyne_part_read(b, (uint32_t)n, p);
    free(b);
    return r;
}
static int bad(const char *s) { dyne_part_t p; return read_copy(s, strlen(s), &p) != 0; }

/* An empty module, a custom section "abc", the part's section, and `tail` bytes of another custom section */
static uint32_t file(uint8_t *out, int with_part, int tail)
{
    static const uint8_t head[] = { 0, 'a', 's', 'm', 1, 0, 0, 0, 0, 4, 3, 'a', 'b', 'c' };
    uint32_t n = sizeof(head), body = 1 + 15 + sizeof(TEXT) - 1;
    memcpy(out, head, n);
    if (with_part) {
        out[n++] = 0;
        out[n++] = (uint8_t)(body & 0x7F) | 0x80; /* two bytes of length: the body is above 127 bytes */
        out[n++] = (uint8_t)(body >> 7);
        out[n++] = 15;
        memcpy(out + n, DYNE_PART_SECTION, 15);
        memcpy(out + n + 15, TEXT, sizeof(TEXT) - 1);
        n += 15 + sizeof(TEXT) - 1;
    }
    if (tail) { memcpy(out + n, "\0\2\1x", 4); n += 4; }
    return n;
}

int main(void)
{
    dyne_part_t p;
    const uint8_t *t = (const uint8_t *)TEXT;
    CHECK(dyne_part_read(t, sizeof(TEXT) - 1, &p) == 0);
    CHECK(p.part == 2 && p.n_units == 6 && p.n_links == 2 && p.n_cfg == 4 && p.substeps == 5);
    CHECK(p.links[1].id == 5 && p.links[1].part == 7);
    const uint8_t *at = p.cfg;
    uint32_t k = 0;
    double v = 0, sum = 0;
    int n = 0;
    for (; dyne_part_next(&p, &at, &k, &v); n++) sum += v;
    CHECK(n == 4 && k == 101 && v == 9007199254740992.0 && sum == 9007199254740992.0 + 1073741829.0);
    CHECK(!dyne_part_next(&p, &at, &k, &v));

    /* every shorter text is refused, and so is anything after the end */
    for (size_t i = 0; i < sizeof(TEXT) - 1; i++) CHECK(read_copy(TEXT, i, &p) != 0);
    CHECK(read_copy(TEXT, sizeof(TEXT), &p) != 0);
    /* any changed byte is read without leaving the text (refused, or another number) */
    for (size_t i = 0; i < sizeof(TEXT) - 1; i++)
        for (int c = 0; c < 256; c += 5) {
            char s[sizeof(TEXT)];
            memcpy(s, TEXT, sizeof(TEXT));
            if ((char)c == TEXT[i]) continue;
            s[i] = (char)c;
            if (read_copy(s, sizeof(TEXT) - 1, &p) == 0) CHECK(c >= '0' && c <= '9');
        }
    CHECK(!bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[],\"cfg\":[]}"));
    CHECK(bad("{\"version\":2,\"part\":0,\"units\":[[0,0]],\"links\":[],\"cfg\":[]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[],\"links\":[],\"cfg\":[]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[3,2]],\"links\":[],\"cfg\":[]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,2],[2,4]],\"links\":[],\"cfg\":[]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[[0,0]],\"cfg\":[]}"));        /* itself */
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[[0,1],[0,2]],\"cfg\":[]}"));  /* one link twice */
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9],[9,10]],\"cfg\":[]}"));
    CHECK(!bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,8],[8,9]],\"cfg\":[]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[],\"cfg\":[[28,0]]}"));       /* no call per step */
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[],\"cfg\":[[1,9007199254740993]]}"));
    CHECK(bad("{\"version\":1,\"part\":0,\"units\":[[0,0]],\"links\":[],\"cfg\":[[4294967296,1]]}"));

    uint8_t f[512];
    const uint8_t *text;
    uint32_t text_len, solver, len = file(f, 1, 0);
    CHECK(dyne_part_find(f, len, &text, &text_len, &solver) == 0 && solver == 14);
    CHECK(text_len == sizeof(TEXT) - 1 && memcmp(text, TEXT, text_len) == 0);
    for (uint32_t i = 0; i < len; i++) { /* a file that ends early has no part, or is damaged */
        uint8_t *b = malloc(i ? i : 1);
        memcpy(b, f, i);
        CHECK(dyne_part_find(b, i, &text, &text_len, &solver) == (i == 8 || i == 14 ? -1 : -2));
        free(b);
    }
    CHECK(dyne_part_find(f, file(f, 0, 1), &text, &text_len, &solver) == -1);
    CHECK(dyne_part_find(f, file(f, 1, 1), &text, &text_len, &solver) == -2); /* not the last section */
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
