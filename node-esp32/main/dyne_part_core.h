/*
 * The part of a split plan in a solver's file (issue #573), without ESP-IDF.
 *
 * `dyne partition` writes for a part on a microcontroller the solver's WebAssembly file with one more custom section,
 * named "dyne.split.part", at its end (crates/dyne-split/src/part_module.rs). Its content is JSON of one fixed form:
 *
 *   {"version":1,"part":P,"units":[[first,last],...],"links":[[link id,other part],...],"cfg":[[key,value],...]}
 *
 * with whole numbers only, no spaces, and the members in this order. Anything else is refused. The pairs of "cfg" are
 * the calls of dyne_cfg, in order; link number f of the list is on face f. The text is read where it lies (flash or
 * RAM): nothing is copied and nothing is allocated, because there is a pair per initial value.
 *
 * Written by an AI assistant (Claude Code), 2027-01-01.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define DYNE_PART_SECTION   "dyne.split.part"
/* the most a solver may state with dyne_max_links (issue #594); how many the loaded one takes is checked beside this */
#define DYNE_PART_MAX_LINKS 9
/* crates/dyne-wire/src/abi.rs, split::CFG_SUBSTEPS: calls of dyne_step per step of the problem */
#define DYNE_PART_CFG_SUBSTEPS 28u
/* split::CFG_CLEAR: empty the solver's lists, so that a second run can give them again */
#define DYNE_PART_CFG_CLEAR 199u

typedef struct {
    uint32_t part;                                                    /* this part's number in the plan */
    uint32_t n_units;                                                 /* how many units it computes */
    int n_links;
    struct { uint32_t id, part; } links[DYNE_PART_MAX_LINKS];         /* link f is on face f */
    uint32_t n_cfg;                                                   /* number of pairs */
    uint32_t substeps;                                                /* calls of dyne_step per step (1 if not given) */
    const uint8_t *cfg, *cfg_end;                                     /* the pairs, for dyne_part_next */
} dyne_part_t;

/* Finds the section in a WebAssembly file. 0 = found: *text, *text_len its content, *solver_len the length of the
 * solver before it (a whole module by itself). -1 = there is none. -2 = not a WebAssembly file, or a damaged one, or
 * the section is not the last one */
int dyne_part_find(const uint8_t *file, uint32_t len, const uint8_t **text, uint32_t *text_len, uint32_t *solver_len);

/* Reads and checks the whole section. 0 = good; otherwise -1 and nothing of *out may be used */
int dyne_part_read(const uint8_t *text, uint32_t len, dyne_part_t *out);

/* The pair at *at, which then moves on; false after the last one. Start with p->cfg. Only after dyne_part_read */
bool dyne_part_next(const dyne_part_t *p, const uint8_t **at, uint32_t *key, double *value);
