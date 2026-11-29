/*
 * A device leaving and rejoining a 2D run: the per-face schedule of a device and the rules for the PC's
 * announcements (no ESP-IDF dependency; checked on a PC by host_test/member_test.c). 2026-11-29, GitHub issue #143.
 * Written with an AI assistant (Claude Code).
 *
 * Design record: docs/design/2026-11-28-leave-and-rejoin.md (continue mode). The PC decides that a device is gone
 * (from its missing heartbeat) and announces {"leave":{"node":i}} to its neighbours; when the device comes back the
 * PC announces {"join":{"node":i,"step":J}}. The rules below are the same as dyne-sim2d's on_announce and on_return
 * (crates/dyne-sim2d/src/main.rs, issue #142):
 *
 * - leave: a neighbour closes the face from the first step for which it does not have the departed device's values.
 *     waiting at step s, without that face's values of s  -> closed from s; it stops waiting for the face now, and
 *                                                            its own values of s were already sent on it
 *     waiting at step s, with that face's values of s     -> closed from s + 1
 *     computing step s                                    -> closed from s + 1
 * - join: the face is open again from step J (sending and receiving). A join announced before the neighbour has
 *   closed the face is kept and ends the closure when the leave comes.
 * - a closed face is set to zero gradient in the solver (dyne_set_face), without re-initialising.
 * - the join step is the neighbours' latest step plus a margin (dyne_member_join_step).
 *
 * One closure per face at a time: a later leave on the same face replaces an earlier closure that has ended.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define DYNE_MEMBER_NEVER UINT64_MAX

/* The schedule of one face (W, E, S or N) that has a neighbour */
typedef struct {
    uint64_t closed_from;  /* first step without the neighbour's values (DYNE_MEMBER_NEVER = not closed) */
    uint64_t closed_to;    /* first step with them again (DYNE_MEMBER_NEVER = not known yet) */
    bool sent_at_from;     /* closed while waiting at closed_from: this device's values of that step were sent */
    uint64_t pending_join; /* join step announced before the face was closed (DYNE_MEMBER_NEVER = none) */
} dyne_member_face_t;

/* What the device is doing when an announcement arrives */
typedef enum {
    DYNE_MEMBER_WAITING = 0,   /* collecting the neighbours' values of step cur_step */
    DYNE_MEMBER_COMPUTING = 1, /* computing step cur_step (all values present) */
} dyne_member_phase_t;

void dyne_member_face_init(dyne_member_face_t *f);

/* Whether the device uses the values received on this face at this step */
bool dyne_member_open(const dyne_member_face_t *f, uint64_t step);

/* Whether the device sends its values on this face at this step */
bool dyne_member_open_send(const dyne_member_face_t *f, uint64_t step);

/* The PC announced that the neighbour on this face is gone. got_face: whether the values of cur_step from that face
 * are already in (only meaningful when waiting). Returns the first closed step; *stop_waiting is set when the device
 * must stop waiting for this face at cur_step (and may then be able to compute). */
uint64_t dyne_member_leave(dyne_member_face_t *f, dyne_member_phase_t phase, uint64_t cur_step, bool got_face,
                           bool *stop_waiting);

/* The PC announced that the neighbour on this face joins again at step join_step */
void dyne_member_join(dyne_member_face_t *f, uint64_t join_step);

/* The join step the PC announces: the largest of the neighbours' latest reported steps, plus margin */
uint64_t dyne_member_join_step(const uint64_t *neighbour_steps, int n, uint64_t margin);
