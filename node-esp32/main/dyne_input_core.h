/*
 * The newest input values of a small model's places, and how old they are (issue #608), without ESP-IDF.
 *
 * A sensor task or a message puts values for some places at any time; the run loop takes all of them at the start of a
 * use of the model. A value is what the board derived from its sensor, never a reading itself. The caller locks.
 * Written by an AI assistant (Claude Code), 2027-01-01.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DYNE_INPUT_OK       0
#define DYNE_INPUT_OLD      1    /* nothing newer than what is there, for any of the places */
#define DYNE_INPUT_REFUSED (-1)  /* other places or another number of values than the model has, or not a number */

#define DYNE_INPUT_NEVER INT64_MIN

typedef struct {
    uint32_t places, per_place;  /* values: places x per_place, place by place */
    double *v;
    int64_t *t_us;               /* per place: when its values were sampled; DYNE_INPUT_NEVER = still the file's */
} dyne_input_t;

typedef struct {
    uint32_t from_file;          /* places without a value since the start: those of the part's file */
    int32_t newest_ms, oldest_ms; /* ages over the other places; -1 if there are none */
} dyne_input_age_t;

/* v holds places x per_place values (the file's), t_us one time per place; both stay the caller's */
void dyne_input_init(dyne_input_t *s, double *v, int64_t *t_us, uint32_t places, uint32_t per_place);

/* `per_place` values for each of the places first .. first + places - 1, sampled at t_us (a time after now counts as
 * now). A place keeps what it has if that is newer. All or nothing is refused */
int dyne_input_store(dyne_input_t *s, uint32_t first, uint32_t places, uint32_t per_place, const double *v,
                     int64_t t_us, int64_t now_us);

/* The ages at now_us */
dyne_input_age_t dyne_input_age(const dyne_input_t *s, int64_t now_us);

/* The datagram of another device, already decoded (dyne_env_decode): one IFACE_BAND message whose src is the first place,
 * count the places and per_point the values per place. Gives these, the time of sampling on the common clock (0 = not
 * known) and where the values lie (f64, little endian, not aligned). false = another message */
bool dyne_input_message(const uint8_t *unit, size_t len, uint32_t *first, uint32_t *places, uint32_t *per_place,
                        int64_t *t_us, const uint8_t **values);

/* {"use":U,"part":P,"from_file":n,"age_ms":[newest,oldest],"bits":32|64,"in":"...","out":"..."}: the numbers' bits in
 * hexadecimal, 8 digits each where every number is one of f32, otherwise 16. Returns the length, or -1 if cap is too
 * small (dyne_input_record_cap is enough) */
int dyne_input_record(char *out, size_t cap, uint64_t use, uint32_t part, const dyne_input_age_t *age, const double *in,
                      uint32_t n_in, const double *result, uint32_t n_out);
size_t dyne_input_record_cap(uint32_t n_in, uint32_t n_out);
