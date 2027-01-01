/* See dyne_input_core.h. Written by an AI assistant (Claude Code), 2027-01-01. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dyne_input_core.h"
#include "dyne_wire2.h"

void dyne_input_init(dyne_input_t *s, double *v, int64_t *t_us, uint32_t places, uint32_t per_place)
{
    s->places = places;
    s->per_place = per_place;
    s->v = v;
    s->t_us = t_us;
    for (uint32_t i = 0; i < places; i++) t_us[i] = DYNE_INPUT_NEVER;
}

int dyne_input_store(dyne_input_t *s, uint32_t first, uint32_t places, uint32_t per_place, const double *v,
                     int64_t t_us, int64_t now_us)
{
    if (places == 0 || per_place != s->per_place || first >= s->places || places > s->places - first)
        return DYNE_INPUT_REFUSED;
    for (size_t k = 0; k < (size_t)places * per_place; k++)
        if (!isfinite(v[k])) return DYNE_INPUT_REFUSED;
    if (t_us > now_us) t_us = now_us;
    int rc = DYNE_INPUT_OLD;
    for (uint32_t i = 0; i < places; i++) {
        if (t_us < s->t_us[first + i]) continue;
        memcpy(s->v + (size_t)(first + i) * per_place, v + (size_t)i * per_place, per_place * sizeof(double));
        s->t_us[first + i] = t_us;
        rc = DYNE_INPUT_OK;
    }
    return rc;
}

static int32_t ms(int64_t us)
{
    us /= 1000;
    return us < 0 ? 0 : us > INT32_MAX ? INT32_MAX : (int32_t)us;
}

dyne_input_age_t dyne_input_age(const dyne_input_t *s, int64_t now_us)
{
    dyne_input_age_t a = { 0, -1, -1 };
    for (uint32_t i = 0; i < s->places; i++) {
        if (s->t_us[i] == DYNE_INPUT_NEVER) { a.from_file++; continue; }
        int32_t age = ms(now_us - s->t_us[i]);
        if (a.newest_ms < 0 || age < a.newest_ms) a.newest_ms = age;
        if (age > a.oldest_ms) a.oldest_ms = age;
    }
    return a;
}

static uint32_t get32(const uint8_t *b)
{
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

bool dyne_input_message(const uint8_t *unit, size_t len, uint32_t *first, uint32_t *places, uint32_t *per_place,
                        int64_t *t_us, const uint8_t **values)
{
    if (len < 4 + DYNE_V2_HDR_LEN + 8 || get32(unit) != len - 4) return false; /* one message, not several */
    uint8_t kind;
    uint64_t step;
    if (dyne_v2_peek(unit + 4, len - 4, &kind, first, &step) != 0 || kind != DYNE_V2_KIND_IFACE_BAND) return false;
    uint64_t t = (uint64_t)get32(unit + 4 + 16) | ((uint64_t)get32(unit + 4 + 20) << 32);
    if (t > INT64_MAX) return false;
    *t_us = (int64_t)t;
    *places = get32(unit + 4 + DYNE_V2_HDR_LEN);
    *per_place = get32(unit + 4 + DYNE_V2_HDR_LEN + 4);
    *values = unit + 4 + DYNE_V2_HDR_LEN + 8;
    return true;
}

static bool single(const double *v, uint32_t n)
{
    for (uint32_t k = 0; k < n; k++) {
        float f = (float)v[k];
        double back = f;
        if (memcmp(&back, &v[k], sizeof(back)) != 0) return false;
    }
    return true;
}

static char *hex(char *p, const double *v, uint32_t n, bool f32)
{
    static const char DIGITS[] = "0123456789abcdef";
    for (uint32_t k = 0; k < n; k++) {
        uint64_t b = 0;
        if (f32) {
            float f = (float)v[k];
            uint32_t w;
            memcpy(&w, &f, 4);
            b = w;
        } else {
            memcpy(&b, &v[k], 8);
        }
        for (int s = f32 ? 28 : 60; s >= 0; s -= 4) *p++ = DIGITS[(b >> s) & 15];
    }
    return p;
}

size_t dyne_input_record_cap(uint32_t n_in, uint32_t n_out)
{
    return 160 + 16 * ((size_t)n_in + n_out);
}

int dyne_input_record(char *out, size_t cap, uint64_t use, uint32_t part, const dyne_input_age_t *age, const double *in,
                      uint32_t n_in, const double *result, uint32_t n_out)
{
    if (cap < dyne_input_record_cap(n_in, n_out)) return -1;
    bool f32 = single(in, n_in) && single(result, n_out);
    char *p = out + snprintf(out, cap, "{\"use\":%llu,\"part\":%u,\"from_file\":%u,\"age_ms\":[%d,%d],\"bits\":%d,\"in\":\"",
                             (unsigned long long)use, (unsigned)part, (unsigned)age->from_file, (int)age->newest_ms,
                             (int)age->oldest_ms, f32 ? 32 : 64);
    p = hex(p, in, n_in, f32);
    p += sprintf(p, "\",\"out\":\"");
    p = hex(p, result, n_out, f32);
    memcpy(p, "\"}", 3);
    return (int)(p + 2 - out);
}
