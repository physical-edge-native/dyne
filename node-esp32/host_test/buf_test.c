/*
 * Checks main/dyne_buf.h on a PC (2027-01-01, GitHub issue #594), with the sizes of the places in the firmware that use it.
 * scripts/ci-check.sh (step [6]) builds it with the address sanitizer where the compiler has one, so that one byte written
 * past a buffer stops the test. Written with an AI assistant (Claude Code).
 *
 * Build and run (repository root):
 *   cc -std=c11 -Wall -Wextra -g -fsanitize=address,undefined -Inode-esp32/main node-esp32/host_test/buf_test.c \
 *      -o /tmp/buf_test && /tmp/buf_test   -> last line "PASS"
 */
#include <stdlib.h>
#include <string.h>
#include "dyne_buf.h"
#include "dyne_part_core.h"

static int fails;
#define CHECK(c) do { if (!(c)) { fails++; printf("  NG: line %d: %s\n", __LINE__, #c); } } while (0)

int main(void)
{
    /* every size and every offset, the buffer on the heap: what fits is kept, the length is that of the text */
    for (size_t cap = 1; cap < 40; cap++) {
        char *b = malloc(cap);
        size_t at = 0;
        for (int i = 0; i < 9; i++) {
            at = dyne_buf_add(b, cap, at, "%s%u", i ? "," : "", 1234567u);
            CHECK(at < cap && strlen(b) == at);
            CHECK(!strncmp(b, "1234567,1234567,1234567,1234567,1234567", at));
        }
        at = dyne_buf_add(b, cap, cap + 5, "x"); /* an offset past the end is not used */
        CHECK(at == cap - 1);
        free(b);
    }

    /* the neighbours a board waits for (node_v2.c publish_stall): as many as a part can have, with the longest numbers */
    char miss[11 * DYNE_PART_MAX_LINKS + 3];
    size_t n = dyne_buf_add(miss, sizeof(miss), 0, "[");
    for (int i = 0; i < DYNE_PART_MAX_LINKS; i++) n = dyne_buf_add(miss, sizeof(miss), n, "%s%u", i ? "," : "", UINT32_MAX);
    n = dyne_buf_add(miss, sizeof(miss), n, "]");
    CHECK(n == strlen(miss) && n == 11 * DYNE_PART_MAX_LINKS + 1 && miss[n - 1] == ']');

    /* the range sensor's status (dyne_range.c publish_state): a position from the settings can have 300 digits */
    char json[640];
    n = dyne_buf_add(json, sizeof(json), 0, "{\"x\":%.4f,\"y\":%.4f,\"yaw_deg\":%.4f,", 1e300, -1e300, 1e300);
    CHECK(n == sizeof(json) - 1);
    n = dyne_buf_add(json, sizeof(json), n, "\"pan\":{\"en\":%s}}", "true");
    CHECK(n == sizeof(json) - 1 && strlen(json) == n);

    /* the checksum in pieces is that of the whole, and the known one */
    const uint8_t *s = (const uint8_t *)"123456789";
    CHECK(dyne_crc32_add(0, s, 9) == 0xCBF43926u);
    for (size_t k = 0; k <= 9; k++) CHECK(dyne_crc32_add(dyne_crc32_add(0, s, k), s + k, 9 - k) == 0xCBF43926u);

    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
