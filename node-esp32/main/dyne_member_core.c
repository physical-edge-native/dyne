/*
 * A device leaving and rejoining a 2D run: per-face schedule and announcement rules (2026-11-29, issue #143).
 * Description in dyne_member_core.h.
 */
#include "dyne_member_core.h"

void dyne_member_face_init(dyne_member_face_t *f)
{
    f->closed_from = DYNE_MEMBER_NEVER;
    f->closed_to = DYNE_MEMBER_NEVER;
    f->sent_at_from = false;
    f->pending_join = DYNE_MEMBER_NEVER;
}

bool dyne_member_open(const dyne_member_face_t *f, uint64_t step)
{
    return !(f->closed_from != DYNE_MEMBER_NEVER && step >= f->closed_from && step < f->closed_to);
}

bool dyne_member_open_send(const dyne_member_face_t *f, uint64_t step)
{
    if (f->sent_at_from && step == f->closed_from) return true;
    return dyne_member_open(f, step);
}

uint64_t dyne_member_leave(dyne_member_face_t *f, dyne_member_phase_t phase, uint64_t cur_step, bool got_face,
                           bool *stop_waiting)
{
    bool now = phase == DYNE_MEMBER_WAITING && !got_face;
    uint64_t from = now ? cur_step : cur_step + 1;
    f->closed_from = from;
    f->closed_to = f->pending_join;
    f->sent_at_from = now;
    f->pending_join = DYNE_MEMBER_NEVER;
    if (stop_waiting) *stop_waiting = now;
    return from;
}

void dyne_member_join(dyne_member_face_t *f, uint64_t join_step)
{
    if (f->closed_from != DYNE_MEMBER_NEVER && f->closed_to == DYNE_MEMBER_NEVER) {
        f->closed_to = join_step; /* the open closure ends at the join step */
    } else {
        f->pending_join = join_step; /* not closed yet: the coming leave ends here */
    }
}

uint64_t dyne_member_join_step(const uint64_t *neighbour_steps, int n, uint64_t margin)
{
    uint64_t latest = 0;
    for (int i = 0; i < n; i++) {
        if (neighbour_steps[i] > latest) latest = neighbour_steps[i];
    }
    return latest + margin;
}
