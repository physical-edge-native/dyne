/* What node_v2.c expects from ESP-IDF and from the rest of the firmware, on a PC: no synchronised clock, and messages go to the
 * standard output. An application (issue #697) runs as a thread, and the distance sensor's frames come from a file. Written by an AI assistant (Claude Code), 2027-01-01. */
#include <pthread.h>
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
#ifdef DYNE_APP
#include "dyne_app.h"
#endif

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
/* one lock for all: on a board a critical section keeps every other task out */
static pthread_mutex_t s_critical = PTHREAD_MUTEX_INITIALIZER;
void portENTER_CRITICAL(portMUX_TYPE *m) { (void)m; pthread_mutex_lock(&s_critical); }
void portEXIT_CRITICAL(portMUX_TYPE *m) { (void)m; pthread_mutex_unlock(&s_critical); }

typedef struct { void (*code)(void *); void *arg; } task_t;
static void *task_main(void *p)
{
    task_t t = *(task_t *)p;
    free(p);
    t.code(t.arg);
    return NULL;
}
BaseType_t xTaskCreate(void (*code)(void *), const char *name, uint32_t stack, void *arg, unsigned priority, TaskHandle_t *handle)
{
    (void)name; (void)stack; (void)priority; (void)handle;
    pthread_t thread;
    task_t *t = malloc(sizeof(*t));
    if (!t) return pdFALSE;
    *t = (task_t){ code, arg };
    if (pthread_create(&thread, NULL, task_main, t) != 0) { free(t); return pdFALSE; }
    pthread_detach(thread);
    return pdPASS;
}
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

/* The sensor's frames from the file DYNE_HOST_FRAMES, at the times it says and again from its start after its end. A line is as
 * vl53-eval writes it: F,t_ms,idx,nz,temp_c, then nz distances (mm), nz states, and what else comes, which is not read */
static struct { int64_t t_ms; int16_t d[DYNE_RANGE_MAX_ZONES]; uint8_t st[DYNE_RANGE_MAX_ZONES]; int nz; } *s_frames;
static int s_n_frames;
static int64_t s_frames_t0;

static void load_frames(void)
{
    const char *path = getenv("DYNE_HOST_FRAMES");
    FILE *f = path ? fopen(path, "r") : NULL;
    if (path && !f) { fprintf(stderr, "DYNE_HOST_FRAMES: no such file\n"); exit(1); }
    static char line[16384];
    while (f && fgets(line, sizeof(line), f)) {
        long long t;
        int idx, nz, at = 0;
        if (sscanf(line, "F,%lld,%d,%d,%*[^,],%n", &t, &idx, &nz, &at) != 3 || at == 0 || nz < 1 || nz > DYNE_RANGE_MAX_ZONES) continue;
        s_frames = realloc(s_frames, (size_t)(s_n_frames + 1) * sizeof(*s_frames));
        if (!s_frames) exit(1);
        char *p = line + at;
        int k = 0;
        for (; k < 2 * nz; k++) {
            char *end;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            if (k < nz) s_frames[s_n_frames].d[k] = (int16_t)v;
            else s_frames[s_n_frames].st[k - nz] = (uint8_t)v;
            p = end + (*end == ',');
        }
        if (k < 2 * nz) continue; /* a line that was cut off */
        s_frames[s_n_frames].t_ms = t;
        s_frames[s_n_frames++].nz = nz;
    }
    if (f) fclose(f);
    s_frames_t0 = esp_timer_get_time();
}

bool dyne_range_take(dyne_range_frame_t *o, uint32_t *last, uint32_t *skipped)
{
    *skipped = 0;
    if (s_n_frames == 0) return false;
    int64_t first = s_frames[0].t_ms;
    /* (the last frame lasts as long as the one before it) */
    int64_t span = s_n_frames > 1 ? 2 * s_frames[s_n_frames - 1].t_ms - s_frames[s_n_frames - 2].t_ms - first : 66;
    int64_t ms = (esp_timer_get_time() - s_frames_t0) / 1000;
    int k = 0;
    while (k + 1 < s_n_frames && s_frames[k + 1].t_ms - first <= ms % span) k++;
    uint32_t seq = (uint32_t)(ms / span * s_n_frames) + (uint32_t)k + 1;
    if (seq <= *last) return false;
    if (*last > 0) *skipped = seq - *last - 1;
    *last = seq;
    memset(o, 0, sizeof(*o));
    o->seq = seq;
    o->pos = -1;
    o->t_local_us = s_frames_t0 + (ms / span * span + s_frames[k].t_ms - first) * 1000;
    o->count = (uint32_t)s_frames[k].nz;
    o->cols = s_frames[k].nz == 64 ? 8 : 4;
    memcpy(o->d_mm, s_frames[k].d, sizeof(o->d_mm));
    memcpy(o->st, s_frames[k].st, sizeof(o->st));
    return true;
}
bool dyne_range_on_ctl(const char *cmd, const cJSON *root) { (void)root; return strcmp(cmd, "range") == 0; }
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
#ifdef DYNE_APP
    load_frames();
    dyne_app_start();
    const char *ctl = getenv("DYNE_HOST_CTL"); /* a command for the application */
    cJSON *c = ctl ? cJSON_ParseWithLength(ctl, strlen(ctl)) : NULL;
    const cJSON *cmd = cJSON_GetObjectItem(c, "cmd");
    if (ctl && !(cJSON_IsString(cmd) && dyne_app_on_ctl(cmd->valuestring, c))) printf("the application did not take its command\n");
    cJSON_Delete(c);
#else
    (void)load_frames;
#endif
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
