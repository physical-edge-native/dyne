/*
 * Sending state for the energy measurement (issue #310; design record docs/design/2026-12-11-esp32-energy-multimeter.md,
 * hardware run issue #247).
 *
 * A multimeter only reads averages, so the board holds one steady state at a time. This module holds "sending":
 * UDP datagrams of a fixed size at a fixed rate for a fixed time, on the schedule of esp_timer (dyne_energy_core.c),
 * so the average rate is exact. It reports once, at the end, so that the report adds no radio traffic during the
 * state. The idle and computing states need no module: idle is the device connected and doing nothing, computing is
 * a single-device run with no neighbours and no step pacing (step_period_ms = 0).
 *
 * ctl commands:
 *   {"cmd":"energy_send", "bytes":256, "rate":200, "seconds":60, "dst":"192.168.1.10", "port":9999}
 *   {"cmd":"energy_stop"}
 * Report (dyne/node/<id>/energy, and the serial log):
 *   {"bytes":256,"rate":200,"seconds":60,"sent":12000,"err":0,"elapsed_ms":60000,"stopped":false}
 * Written by an AI assistant (Claude Code).
 */
#include <stdio.h>
#include <string.h>

#include "cJSON.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"

#include "dyne_energy.h"
#include "dyne_energy_core.h"
#include "dyne_node.h"

static const char *TAG = "energy";

typedef struct {
    int32_t bytes, rate, seconds, port;
    char dst[40];
} energy_req_t;

static volatile bool s_running;
static volatile bool s_stop;
static energy_req_t s_req;

static void energy_task(void *arg)
{
    (void)arg;
    energy_req_t r = s_req;
    int64_t sent = 0, err = 0;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    struct sockaddr_in to = {0};
    to.sin_family = AF_INET;
    to.sin_port = htons((uint16_t)r.port);
    to.sin_addr.s_addr = inet_addr(r.dst);
    static uint8_t payload[1400];
    for (int i = 0; i < r.bytes; i++) payload[i] = (uint8_t)(i * 31 + 7); /* fixed content, not compressible to 0 */
    int64_t t0 = esp_timer_get_time();
    int64_t end = t0 + (int64_t)r.seconds * 1000000;
    if (sock < 0) {
        err = 1;
        end = t0;
    }
    ESP_LOGI(TAG, "send start: %d bytes at %d/s for %d s to %s:%d", (int)r.bytes, (int)r.rate, (int)r.seconds, r.dst,
             (int)r.port);
    while (!s_stop) {
        int64_t now = esp_timer_get_time();
        if (now >= end) break;
        int64_t due = dyne_energy_due(now - t0, r.rate);
        while (sent < due) {
            if (sendto(sock, payload, (size_t)r.bytes, 0, (struct sockaddr *)&to, sizeof to) < 0) err++;
            sent++;
        }
        vTaskDelay(1); /* 1 ms tick (CONFIG_FREERTOS_HZ=1000) */
    }
    int64_t elapsed_ms = (esp_timer_get_time() - t0) / 1000;
    if (sock >= 0) close(sock);
    char json[200];
    snprintf(json, sizeof json,
             "{\"bytes\":%d,\"rate\":%d,\"seconds\":%d,\"sent\":%lld,\"err\":%lld,\"elapsed_ms\":%lld,\"stopped\":%s}",
             (int)r.bytes, (int)r.rate, (int)r.seconds, (long long)sent, (long long)err, (long long)elapsed_ms,
             s_stop ? "true" : "false");
    ESP_LOGI(TAG, "send done: %s", json);
    char sub[32];
    snprintf(sub, sizeof sub, "node/%d/energy", dyne_node_id());
    dyne_mqtt_pub(sub, json, 1, false, false);
    s_running = false;
    vTaskDelete(NULL);
}

static int32_t get_int(const cJSON *root, const char *key, int32_t def)
{
    const cJSON *v = cJSON_GetObjectItem(root, key);
    return cJSON_IsNumber(v) ? (int32_t)v->valuedouble : def;
}

bool dyne_energy_on_ctl(const char *cmd, const cJSON *root)
{
    if (strcmp(cmd, "energy_stop") == 0) {
        s_stop = true;
        return true;
    }
    if (strcmp(cmd, "energy_send") != 0) return false;
    char sub[32];
    snprintf(sub, sizeof sub, "node/%d/energy", dyne_node_id());
    if (s_running) {
        dyne_mqtt_pub(sub, "{\"ok\":false,\"err\":\"already sending\"}", 1, false, false);
        return true;
    }
    energy_req_t r = {0};
    r.bytes = get_int(root, "bytes", 256);
    r.rate = get_int(root, "rate", 200);
    r.seconds = get_int(root, "seconds", 60);
    r.port = get_int(root, "port", 9999);
    const cJSON *d = cJSON_GetObjectItem(root, "dst");
    const char *bad = dyne_energy_check(r.bytes, r.rate, r.seconds);
    if (!bad && !(cJSON_IsString(d) && strlen(d->valuestring) < sizeof r.dst && inet_addr(d->valuestring) != IPADDR_NONE)) {
        bad = "dst must be an IPv4 address";
    }
    if (!bad && (r.port < 1 || r.port > 65535)) bad = "port must be 1..65535";
    if (bad) {
        char json[96];
        snprintf(json, sizeof json, "{\"ok\":false,\"err\":\"%s\"}", bad);
        dyne_mqtt_pub(sub, json, 1, false, false);
        return true;
    }
    strcpy(r.dst, d->valuestring);
    s_req = r;
    s_stop = false;
    s_running = true;
    if (xTaskCreate(energy_task, "dyne_energy", 4096, NULL, 5, NULL) != pdPASS) {
        s_running = false;
        dyne_mqtt_pub(sub, "{\"ok\":false,\"err\":\"no memory for the task\"}", 1, false, false);
    }
    return true;
}
