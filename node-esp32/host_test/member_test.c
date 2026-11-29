/*
 * Checks main/dyne_member_core.c on a PC (2026-11-29, GitHub issue #143): the per-face schedule of a device that
 * loses a neighbour and gets it back, and the rules for the PC's leave and join announcements. The rules are the
 * same as dyne-sim2d's (issue #142); case [6] reproduces the schedule that scripts/ci-check.sh pins for the
 * simulator run `detect_2x2_loss` ("0/1:100-110 3/2:100-110").
 * Written with an AI assistant (Claude Code).
 *
 * Build and run (repository root):
 *   cc -std=c11 -Wall -Wextra -O2 -Inode-esp32/main node-esp32/host_test/member_test.c \
 *      node-esp32/main/dyne_member_core.c -o /tmp/member_test && /tmp/member_test   -> last line "PASS"
 * In CI, step [6] of scripts/ci-check.sh builds and runs it.
 */
#include <stdio.h>
#include "dyne_member_core.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("  NG: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_open_by_default(void)
{
    printf("[1] a new face is open\n");
    dyne_member_face_t f;
    dyne_member_face_init(&f);
    CHECK(dyne_member_open(&f, 0) && dyne_member_open(&f, 1000), "open");
    CHECK(dyne_member_open_send(&f, 0) && dyne_member_open_send(&f, 1000), "open for sending");
}

static void test_leave_rules(void)
{
    printf("[2] leave: the first step without the neighbour's values\n");
    dyne_member_face_t f;
    bool stop = false;

    dyne_member_face_init(&f);
    uint64_t from = dyne_member_leave(&f, DYNE_MEMBER_WAITING, 100, false, &stop);
    CHECK(from == 100 && stop, "waiting at 100 without its values: closed from 100, stop waiting (got %llu)",
          (unsigned long long)from);
    CHECK(dyne_member_open(&f, 99) && !dyne_member_open(&f, 100) && !dyne_member_open(&f, 5000), "receive: open at 99 only");
    CHECK(dyne_member_open_send(&f, 100) && !dyne_member_open_send(&f, 101), "send: own values of 100 were already sent");

    dyne_member_face_init(&f);
    from = dyne_member_leave(&f, DYNE_MEMBER_WAITING, 100, true, &stop);
    CHECK(from == 101 && !stop, "waiting at 100 with its values: closed from 101");
    CHECK(dyne_member_open(&f, 100) && !dyne_member_open(&f, 101), "receive: open at 100, closed at 101");
    CHECK(dyne_member_open_send(&f, 100) && !dyne_member_open_send(&f, 101), "send: open at 100, closed at 101");

    dyne_member_face_init(&f);
    from = dyne_member_leave(&f, DYNE_MEMBER_COMPUTING, 100, true, &stop);
    CHECK(from == 101 && !stop, "computing 100: closed from 101");
}

static void test_join(void)
{
    printf("[3] join after the leave: open again from the join step\n");
    dyne_member_face_t f;
    bool stop;
    dyne_member_face_init(&f);
    dyne_member_leave(&f, DYNE_MEMBER_WAITING, 100, false, &stop);
    dyne_member_join(&f, 110);
    CHECK(!dyne_member_open(&f, 109) && dyne_member_open(&f, 110) && dyne_member_open(&f, 111), "receive: closed 100..109");
    CHECK(!dyne_member_open_send(&f, 109) && dyne_member_open_send(&f, 110), "send: open again at 110");

    printf("[4] join announced before the leave (the device came back first)\n");
    dyne_member_face_init(&f);
    dyne_member_join(&f, 130);
    CHECK(dyne_member_open(&f, 125), "nothing closed yet");
    uint64_t from = dyne_member_leave(&f, DYNE_MEMBER_WAITING, 120, false, &stop);
    CHECK(from == 120 && !dyne_member_open(&f, 120) && !dyne_member_open(&f, 129) && dyne_member_open(&f, 130),
          "closed 120..129, the earlier join ends the closure");

    printf("[5] a second leave after the face reopened\n");
    dyne_member_leave(&f, DYNE_MEMBER_COMPUTING, 200, true, &stop);
    CHECK(dyne_member_open(&f, 150) && dyne_member_open(&f, 200) && !dyne_member_open(&f, 201), "new closure from 201");
}

static void test_simulator_case(void)
{
    printf("[6] the simulator's pinned case detect_2x2_loss: \"0/1:100-110 3/2:100-110\"\n");
    /* device 1 fails before step 100; its neighbours 0 and 3 wait at 100 without its values when the PC announces
     * the leave; it comes back and the PC announces the join at the neighbours' latest step (100) + 10 */
    dyne_member_face_t dev0_e, dev3_s;
    bool s0, s3;
    dyne_member_face_init(&dev0_e);
    dyne_member_face_init(&dev3_s);
    uint64_t f0 = dyne_member_leave(&dev0_e, DYNE_MEMBER_WAITING, 100, false, &s0);
    uint64_t f3 = dyne_member_leave(&dev3_s, DYNE_MEMBER_WAITING, 100, false, &s3);
    uint64_t latest[2] = {100, 100};
    uint64_t j = dyne_member_join_step(latest, 2, 10);
    dyne_member_join(&dev0_e, j);
    dyne_member_join(&dev3_s, j);
    CHECK(f0 == 100 && f3 == 100 && j == 110, "from %llu %llu, join %llu", (unsigned long long)f0, (unsigned long long)f3,
          (unsigned long long)j);
    CHECK(dev0_e.closed_from == 100 && dev0_e.closed_to == 110 && dev3_s.closed_from == 100 && dev3_s.closed_to == 110,
          "schedule 0/1:100-110 3/2:100-110");
}

static void test_join_step(void)
{
    printf("[7] join step = the neighbours' latest step + margin\n");
    uint64_t st[3] = {118, 120, 119};
    CHECK(dyne_member_join_step(st, 3, 10) == 130, "max 120 + 10");
    CHECK(dyne_member_join_step(st, 0, 10) == 10, "no neighbours: margin");
}

int main(void)
{
    test_open_by_default();
    test_leave_rules();
    test_join();
    test_simulator_case();
    test_join_step();
    printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
