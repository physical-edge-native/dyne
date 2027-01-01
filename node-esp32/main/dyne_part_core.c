/* The part of a split plan in a solver's file. See dyne_part_core.h. Without ESP-IDF; tested on the PC by
 * host_test/part_test.c and by host_run. Written by an AI assistant (Claude Code), 2027-01-01. */
#include "dyne_part_core.h"

#include <string.h>

typedef struct { const uint8_t *p, *end; } cur_t;

static bool leb(cur_t *c, uint32_t *out)
{
    uint32_t n = 0;
    for (int shift = 0; shift < 35; shift += 7) {
        if (c->p >= c->end) return false;
        uint8_t b = *c->p++;
        if (shift == 28 && (b & 0x70)) return false; /* beyond 32 bits */
        n |= (uint32_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) { *out = n; return true; }
    }
    return false;
}

int dyne_part_find(const uint8_t *file, uint32_t len, const uint8_t **text, uint32_t *text_len, uint32_t *solver_len)
{
    static const uint8_t magic[8] = { 0, 'a', 's', 'm', 1, 0, 0, 0 };
    const uint32_t name_len = sizeof(DYNE_PART_SECTION) - 1;
    if (len < 8 || memcmp(file, magic, 8) != 0) return -2;
    cur_t c = { file + 8, file + len };
    while (c.p < c.end) {
        const uint8_t *start = c.p;
        uint8_t id = *c.p++;
        uint32_t size;
        if (!leb(&c, &size) || size > (uint32_t)(c.end - c.p)) return -2;
        cur_t s = { c.p, c.p + size };
        c.p += size;
        if (id != 0) continue;
        uint32_t n;
        if (!leb(&s, &n) || n > (uint32_t)(s.end - s.p)) return -2;
        if (n != name_len || memcmp(s.p, DYNE_PART_SECTION, n) != 0) continue;
        if (c.p != c.end) return -2; /* the solver before it must be a whole module */
        *text = s.p + n;
        *text_len = (uint32_t)(s.end - s.p) - n;
        *solver_len = (uint32_t)(start - file);
        return 0;
    }
    return -1;
}

static bool lit(cur_t *c, const char *s)
{
    size_t n = strlen(s);
    if ((size_t)(c->end - c->p) < n || memcmp(c->p, s, n) != 0) return false;
    c->p += n;
    return true;
}

/* A whole number up to 2^53, which an f64 holds exactly */
static bool num(cur_t *c, uint64_t *out)
{
    const uint8_t *p = c->p;
    uint64_t n = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        n = n * 10 + (uint64_t)(*c->p++ - '0');
        if (n > (UINT64_C(1) << 53)) return false;
    }
    *out = n;
    return c->p != p;
}

static bool num32(cur_t *c, uint32_t *out)
{
    uint64_t n;
    if (!num(c, &n) || n > UINT32_MAX) return false;
    *out = (uint32_t)n;
    return true;
}

static bool pair(cur_t *c, uint32_t *a, uint64_t *b)
{
    return lit(c, "[") && num32(c, a) && lit(c, ",") && num(c, b) && lit(c, "]");
}

/* After the opening bracket of a list of pairs: 1 = a pair, 0 = the end of the list, -1 = neither */
static int item(cur_t *c, bool first, uint32_t *a, uint64_t *b)
{
    if (lit(c, "]")) return 0;
    if (!first && !lit(c, ",")) return -1;
    return pair(c, a, b) ? 1 : -1;
}

int dyne_part_read(const uint8_t *text, uint32_t len, dyne_part_t *out)
{
    cur_t c = { text, text + len };
    uint32_t a;
    uint64_t b;
    int r;
    memset(out, 0, sizeof(*out));
    out->substeps = 1;
    if (!lit(&c, "{\"version\":1,\"part\":") || !num32(&c, &out->part) || !lit(&c, ",\"units\":[")) return -1;
    uint64_t next = 0, units = 0;
    for (bool first = true; (r = item(&c, first, &a, &b)) == 1; first = false) {
        if (a < next || b < a) return -1;
        units += b - a + 1;
        next = b + 1;
        if (units > UINT32_MAX) return -1;
    }
    if (r != 0 || units == 0 || !lit(&c, ",\"links\":[")) return -1;
    out->n_units = (uint32_t)units;
    for (bool first = true; (r = item(&c, first, &a, &b)) == 1; first = false) {
        if (out->n_links == DYNE_PART_MAX_LINKS || b > UINT32_MAX || b == out->part) return -1;
        for (int i = 0; i < out->n_links; i++)
            if (out->links[i].id == a || out->links[i].part == b) return -1;
        out->links[out->n_links].id = a;
        out->links[out->n_links].part = (uint32_t)b;
        out->n_links++;
    }
    if (r != 0 || !lit(&c, ",\"cfg\":[")) return -1;
    out->cfg = c.p;
    for (bool first = true; (r = item(&c, first, &a, &b)) == 1; first = false) {
        if (a == DYNE_PART_CFG_SUBSTEPS) {
            if (b == 0 || b > 65535) return -1;
            out->substeps = (uint32_t)b;
        }
        out->n_cfg++;
    }
    out->cfg_end = c.p; /* behind the closing bracket */
    return r == 0 && lit(&c, "}") && c.p == c.end ? 0 : -1;
}

bool dyne_part_next(const dyne_part_t *p, const uint8_t **at, uint32_t *key, double *value)
{
    cur_t c = { *at, p->cfg_end };
    uint64_t v;
    if (item(&c, *at == p->cfg, key, &v) != 1) return false;
    *value = (double)v;
    *at = c.p;
    return true;
}
