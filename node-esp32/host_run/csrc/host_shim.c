/* What node_v2.c expects from ESP-IDF and from the rest of the firmware, on a PC: no sensors, no synchronised clock,
 * and messages go to the standard output. Written by an AI assistant (Claude Code), 2027-01-01. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dyne_input.h"
#include "dyne_node.h"
#include "dyne_part_core.h"
#include "dyne_sense.h"
#include "dyne_timesync.h"
#include "dyne_wire2.h"
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "node_v2.h"

dyne_cfg_t g_cfg;
volatile bool g_start_req, g_stop_req, g_report_req, g_busy;

static int s_port, s_id;
static uint32_t s_rand = 1;

int host_udp_port(void) { return s_port; }
int dyne_node_id(void) { return s_id; }

int64_t esp_timer_get_time(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}
void vTaskDelay(TickType_t ms) { usleep((useconds_t)ms * 1000); }
void portENTER_CRITICAL(portMUX_TYPE *m) { (void)m; }
void portEXIT_CRITICAL(portMUX_TYPE *m) { (void)m; }
/* the same sequence in every run, another one on every board (only mode.test_drop uses it) */
uint32_t esp_random(void) { s_rand ^= s_rand << 13; s_rand ^= s_rand >> 17; s_rand ^= s_rand << 5; return s_rand; }
void *heap_caps_malloc(size_t n, uint32_t caps) { (void)caps; return malloc(n); }

uint32_t dyne_crc32(const uint8_t *d, size_t len) { return dyne_env_crc32(d, len); }

void dyne_mqtt_pub(const char *sub, const char *json, int qos, bool retain, bool enqueue)
{
    (void)qos; (void)retain; (void)enqueue;
    printf("%s %s\n", sub, json);
    fflush(stdout);
}
void dyne_mqtt_pub_status(dyne_state_t st, const char *extra)
{
    static const char *name[] = { "online", "configured", "running", "done", "error" };
    printf("status {\"state\":\"%s\"%s%s}\n", name[st], extra ? "," : "", extra ? extra : "");
    fflush(stdout);
}
int dyne_mqtt_pub_bin(const char *sub, const void *d, int len, int qos, int max)
{
    (void)qos; (void)max;
    printf("%s %.*s\n", sub, len, (const char *)d);
    fflush(stdout);
    return 0;
}

/* the PC's clock stands for the synchronised one, but only for a message that says steps by the clock: the other runs see a board
 * without a synchronised time */
static bool s_synced;
int64_t dyne_time_now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return s_synced ? (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000 : 0;
}
int64_t dyne_time_at_local(int64_t t) { (void)t; return 0; }
bool dyne_time_synced(void) { return s_synced; }
bool dyne_range_take(dyne_range_frame_t *o, uint32_t *l, uint32_t *s) { (void)o; (void)l; (void)s; return false; }
int dyne_range_sensors(uint32_t *id, double *x, double *y, double *yaw, int max) { (void)id; (void)x; (void)y; (void)yaw; (void)max; return 0; }
int dyne_range_actor_zone_row(void) { return -1; }
int dyne_range_publish_fed(const dyne_range_frame_t *f, uint64_t s, int m) { (void)f; (void)s; (void)m; return -1; }
int dyne_imu_take(dyne_imu_sample_t *o, int max, uint64_t *rd, uint64_t *lost) { (void)o; (void)max; (void)rd; *lost = 0; return 0; }
int64_t dyne_imu_newest_t(void) { return 0; }

/* One board: the solver is bound already, `part` is its file's section (or NULL). `runs` runs of the same message */
int host_board(const uint8_t *part, uint32_t part_len, const char *message, int port, int runs)
{
    s_port = port;
    if (!dyne_v2_bind((wasm_module_inst_t)1, (wasm_exec_env_t)1)) return 2;
    dyne_v2_set_part(part, part_len);
    cJSON *m = cJSON_ParseWithLength(message, strlen(message));
    const cJSON *i = cJSON_GetObjectItem(cJSON_GetObjectItem(m, "node"), "idx");
    s_id = i ? i->valueint : 0;
    s_synced = cJSON_GetObjectItem(m, "clock") != NULL;
    cJSON_Delete(m);
    s_rand = 2463534242u + 7919u * (uint32_t)s_id;
    dyne_v2_on_cfg(message, (int)strlen(message));
    if (!g_cfg.valid) return 3;
    uint32_t ip;
    uint16_t at;
    for (uint32_t p = 0; dyne_input_board(p, &ip, &at); p++) {
        const uint8_t *b = (const uint8_t *)&ip;
        printf("board of part %u: %d.%d.%d.%d:%u\n", (unsigned)p, b[0], b[1], b[2], b[3], at);
    }
    fflush(stdout);
    while (runs-- > 0) dyne_v2_run_bsp();
    return 0;
}
