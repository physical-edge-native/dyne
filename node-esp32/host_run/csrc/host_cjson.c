/* A small JSON reader with cJSON's interface (stubs/cJSON.h), for the PC. Messages the tests and tools write; no \u
 * escapes. Written by an AI assistant (Claude Code), 2027-01-01. */
#include "cJSON.h"

#include <ctype.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

enum { T_NULL, T_FALSE, T_TRUE, T_NUMBER, T_STRING, T_ARRAY, T_OBJECT };
typedef struct { const char *p, *end; int depth; } in_t;

static void blanks(in_t *s) { while (s->p < s->end && isspace((unsigned char)*s->p)) s->p++; }
static bool ch(in_t *s, char c) { blanks(s); if (s->p < s->end && *s->p == c) { s->p++; return true; } return false; }

static char *text(in_t *s)
{
    if (!ch(s, '"')) return NULL;
    char *out = malloc((size_t)(s->end - s->p) + 1);
    size_t n = 0;
    while (s->p < s->end && *s->p != '"') {
        char c = *s->p++;
        if (c == '\\') {
            if (s->p >= s->end || !strchr("\"\\/", *s->p)) break;
            c = *s->p++;
        }
        out[n++] = c;
    }
    out[n] = 0;
    if (s->p >= s->end || *s->p != '"') { free(out); return NULL; }
    s->p++;
    return out;
}

static cJSON *value(in_t *s);

static bool members(in_t *s, cJSON *of, char close, bool named)
{
    cJSON **at = &of->child;
    if (ch(s, close)) return true;
    do {
        char *name = NULL;
        if (named && (!(name = text(s)) || !ch(s, ':'))) { free(name); return false; }
        cJSON *v = value(s);
        if (!v) { free(name); return false; }
        v->string = name;
        *at = v;
        at = &v->next;
    } while (ch(s, ','));
    return ch(s, close);
}

static cJSON *value(in_t *s)
{
    blanks(s);
    if (s->p >= s->end || s->depth > 16) return NULL;
    cJSON *v = calloc(1, sizeof(*v));
    bool ok = false;
    size_t left = (size_t)(s->end - s->p);
    s->depth++;
    if (*s->p == '{') { s->p++; v->type = T_OBJECT; ok = members(s, v, '}', true); }
    else if (*s->p == '[') { s->p++; v->type = T_ARRAY; ok = members(s, v, ']', false); }
    else if (*s->p == '"') { v->type = T_STRING; ok = (v->valuestring = text(s)) != NULL; }
    else if (left >= 4 && !memcmp(s->p, "true", 4)) { v->type = T_TRUE; s->p += 4; ok = true; }
    else if (left >= 5 && !memcmp(s->p, "false", 5)) { v->type = T_FALSE; s->p += 5; ok = true; }
    else if (left >= 4 && !memcmp(s->p, "null", 4)) { v->type = T_NULL; s->p += 4; ok = true; }
    else {
        char b[64];
        size_t n = 0;
        while (n < 63 && n < left && strchr("+-.0123456789eE", s->p[n])) { b[n] = s->p[n]; n++; }
        b[n] = 0;
        char *end;
        v->type = T_NUMBER;
        v->valuedouble = strtod(b, &end);
        v->valueint = v->valuedouble >= INT_MAX ? INT_MAX : v->valuedouble <= (double)INT_MIN ? INT_MIN : (int)v->valuedouble;
        ok = n > 0 && end == b + n;
        s->p += n;
    }
    s->depth--;
    if (ok) return v;
    cJSON_Delete(v);
    return NULL;
}

cJSON *cJSON_ParseWithLength(const char *t, size_t len) { in_t s = { t, t + len, 0 }; return value(&s); }

void cJSON_Delete(cJSON *v)
{
    while (v) {
        cJSON *next = v->next;
        cJSON_Delete(v->child);
        free(v->valuestring);
        free(v->string);
        free(v);
        v = next;
    }
}

cJSON *cJSON_GetObjectItem(const cJSON *o, const char *key)
{
    for (cJSON *c = o ? o->child : NULL; c; c = c->next) if (c->string && !strcmp(c->string, key)) return c;
    return NULL;
}
int cJSON_GetArraySize(const cJSON *a) { int n = 0; for (cJSON *c = a ? a->child : NULL; c; c = c->next) n++; return n; }
cJSON *cJSON_GetArrayItem(const cJSON *a, int i) { cJSON *c = a ? a->child : NULL; while (c && i-- > 0) c = c->next; return c; }
int cJSON_IsNumber(const cJSON *v) { return v && v->type == T_NUMBER; }
int cJSON_IsString(const cJSON *v) { return v && v->type == T_STRING; }
int cJSON_IsArray(const cJSON *v) { return v && v->type == T_ARRAY; }
int cJSON_IsTrue(const cJSON *v) { return v && v->type == T_TRUE; }
int cJSON_IsFalse(const cJSON *v) { return v && v->type == T_FALSE; }
int cJSON_IsBool(const cJSON *v) { return cJSON_IsTrue(v) || cJSON_IsFalse(v); }
int cJSON_IsNull(const cJSON *v) { return v && v->type == T_NULL; }
int cJSON_IsObject(const cJSON *v) { return v && v->type == T_OBJECT; }
