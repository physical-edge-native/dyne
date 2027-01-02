/*
 * An example of an application's own task beside the run (issue #697, main/dyne_app.h). It is also what dyne's tests build.
 *
 * For every new frame of the distance sensor it gives the model one number per input value: the mean distance of the zones
 * that were measured, in metres, plus the place's number, times "gain". It tells the other boards the frame's number on a
 * port of its own, and reports once a second what came: {"frames":F,"skipped":S,"given":G,"heard":H,"gain":g}.
 * The command {"cmd":"example","gain":0.5} on dyne/ctl/<id> changes the gain.
 *
 * Not a useful application: it shows the calls. Written by an AI assistant (Claude Code), 2027-01-02.
 */
#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"

#include "dyne_app.h"
#include "dyne_input.h"
#include "dyne_node.h"
#include "dyne_sense.h"

#define MY_PORT_OFFSET 2 /* the board's port is for the run, the one after it for the model's input */
#define VALUES_MAX 256

static const char *TAG = "example";
static volatile float s_gain = 1.0f; /* written by the MQTT task, read by ours */
static double s_values[VALUES_MAX];

static int open_port(uint16_t port)
{
    int s = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    struct sockaddr_in me;
    memset(&me, 0, sizeof(me));
    me.sin_family = AF_INET;
    me.sin_port = htons(port);
    me.sin_addr.s_addr = htonl(INADDR_ANY);
    if (s >= 0 && bind(s, (struct sockaddr *)&me, sizeof(me)) != 0) {
        close(s);
        s = -1;
    }
    return s;
}

/* the frame's number to every other board of the run */
static void tell_others(int sock, uint32_t seq)
{
    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_family = AF_INET;
    uint32_t ip;
    uint16_t port;
    for (uint32_t part = 0; dyne_input_board(part, &ip, &port); part++) {
        if (part == (uint32_t)g_cfg.idx) continue;
        to.sin_addr.s_addr = ip;
        to.sin_port = htons((uint16_t)(port + MY_PORT_OFFSET));
        (void)sendto(sock, &seq, sizeof(seq), 0, (struct sockaddr *)&to, sizeof(to));
    }
}

static void give(const dyne_range_frame_t *f, uint32_t *given)
{
    uint32_t places, per_place;
    if (!dyne_input_wanted(&places, &per_place) || places * per_place > VALUES_MAX) return;
    double sum = 0.0;
    int n = 0;
    for (uint32_t i = 0; i < f->count; i++)
        if (f->st[i] == 5 || f->st[i] == 9) { /* the sensor calls these measured */
            sum += f->d_mm[i];
            n++;
        }
    if (n == 0) return;
    for (uint32_t k = 0; k < places * per_place; k++) s_values[k] = (double)s_gain * (sum / n / 1000.0 + k / per_place);
    if (dyne_input_put(0, places, per_place, s_values, f->t_local_us) == 0) (*given)++;
}

static void example_task(void *arg)
{
    (void)arg;
    int sock = open_port((uint16_t)(CONFIG_DYNE_UDP_PORT + MY_PORT_OFFSET));
    if (sock < 0) ESP_LOGE(TAG, "the port is in use");
    static dyne_range_frame_t frame;
    uint32_t seen = 0, frames = 0, skipped = 0, given = 0, heard = 0;
    int64_t report = esp_timer_get_time();
    for (;;) {
        uint32_t left_out = 0, other;
        if (dyne_range_take(&frame, &seen, &left_out)) {
            frames++;
            skipped += left_out;
            give(&frame, &given);
            if (sock >= 0) tell_others(sock, frame.seq);
        }
        while (sock >= 0 && recvfrom(sock, &other, sizeof(other), MSG_DONTWAIT, NULL, NULL) == (int)sizeof(other)) heard++;
        int64_t now = esp_timer_get_time();
        if (now - report >= 1000000) {
            report = now;
            char sub[32], js[128];
            snprintf(sub, sizeof(sub), "node/%d/example", dyne_node_id());
            int len = snprintf(js, sizeof(js), "{\"frames\":%u,\"skipped\":%u,\"given\":%u,\"heard\":%u,\"gain\":%.3f}", (unsigned)frames,
                               (unsigned)skipped, (unsigned)given, (unsigned)heard, (double)s_gain);
            dyne_mqtt_pub_bin(sub, js, len, 0, 4096);
        }
        vTaskDelay(pdMS_TO_TICKS(5));
    }
}

void dyne_app_start(void)
{
    if (xTaskCreate(example_task, "example", 4096, NULL, 3, NULL) != pdPASS) ESP_LOGE(TAG, "no memory for the task");
}

bool dyne_app_on_ctl(const char *cmd, const cJSON *root)
{
    if (strcmp(cmd, "example") != 0) return false;
    const cJSON *gain = cJSON_GetObjectItem(root, "gain");
    if (cJSON_IsNumber(gain)) s_gain = (float)gain->valuedouble;
    return true;
}
