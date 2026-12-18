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
 * Computing with the radio off (issue #466, state S3 of the design record) is that run with Wi-Fi stopped for a
 * fixed time: once Wi-Fi is off the board cannot be told anything, so one command switches it off and on again.
 *
 * ctl commands:
 *   {"cmd":"energy_send", "bytes":256, "rate":200, "seconds":60, "dst":"192.168.1.10", "port":9999, "mark_gpio":-1}
 *   {"cmd":"energy_stop"}
 *   {"cmd":"energy_radio", "off_s":120, "mark_gpio":-1}
 * Reports (dyne/node/<id>/energy, and the serial log):
 *   {"bytes":256,"rate":200,"seconds":60,"sent":12000,"err":0,"elapsed_ms":60000,"stopped":false}
 *   {"radio":"going_off","off_s":120}                         (before Wi-Fi stops)
 *   {"radio":"back","off_s":120,"off_ms":120003,"reconnect_ms":2140,"running":true,"step_off":512,"step_on":9731}
 *     step_off / step_on: the step a running v2 run was computing when Wi-Fi stopped and when it started again
 *     (both -1 without a run), so the steps per second with the radio off are (step_on - step_off) / off_ms
 * mark_gpio: a pin held high while the state lasts (default CONFIG_DYNE_ENERGY_MARK_GPIO, -1 = none).
 * Written by an AI assistant (Claude Code).
 */
#include <stdio.h>
#include <string.h>

#include "cJSON.h"
#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"

#include "dyne_energy.h"
#include "dyne_energy_core.h"
#include "dyne_node.h"
#include "node_v2.h"

static const char *TAG = "energy";

typedef struct {
    int32_t bytes, rate, seconds, port, mark;
    char dst[40];
} energy_req_t;

static volatile bool s_running;
static volatile bool s_stop;
static energy_req_t s_req;
static volatile bool s_radio_off; /* issue #466 */
static volatile bool s_radio_busy;
static int32_t s_radio_off_s, s_radio_mark;

bool dyne_energy_radio_off(void) { return s_radio_off; }

/* The marker pin (issue #466): high while a state lasts; -1 = none */
static void mark(int32_t pin, int level)
{
    if (pin < 0) return;
    if (level) {
        gpio_reset_pin((gpio_num_t)pin);
        gpio_set_direction((gpio_num_t)pin, GPIO_MODE_OUTPUT);
    }
    gpio_set_level((gpio_num_t)pin, level);
}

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
    mark(r.mark, 1);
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
    mark(r.mark, 0);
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

/* Radio off for off_s seconds, then on again (issue #466). The report waits for the broker, at most 60 s. */
static void radio_task(void *arg)
{
    (void)arg;
    int32_t off_s = s_radio_off_s, pin = s_radio_mark;
    char sub[32], json[220];
    snprintf(sub, sizeof sub, "node/%d/energy", dyne_node_id());
    snprintf(json, sizeof json, "{\"radio\":\"going_off\",\"off_s\":%d}", (int)off_s);
    dyne_mqtt_pub(sub, json, 1, false, false);
    vTaskDelay(pdMS_TO_TICKS(500)); /* let the acknowledgement leave before the radio stops */
    uint64_t st0 = 0, st1 = 0;
    bool run0 = dyne_v2_running(&st0);
    ESP_LOGI(TAG, "radio off for %d s", (int)off_s);
    s_radio_off = true;
    mark(pin, 1);
    int64_t t0 = esp_timer_get_time();
    esp_err_t e_stop = esp_wifi_stop();
    vTaskDelay(pdMS_TO_TICKS((uint32_t)off_s * 1000));
    bool run1 = dyne_v2_running(&st1);
    s_radio_off = false;
    esp_err_t e_start = esp_wifi_start(); /* WIFI_EVENT_STA_START connects again (main.c) */
    int64_t t1 = esp_timer_get_time();
    mark(pin, 0);
    esp_wifi_set_ps(WIFI_PS_NONE); /* as in main.c: power saving off, as during a run */
    while (!dyne_mqtt_connected() && esp_timer_get_time() - t1 < 60LL * 1000000) vTaskDelay(pdMS_TO_TICKS(100));
    int64_t t2 = esp_timer_get_time();
    snprintf(json, sizeof json,
             "{\"radio\":\"back\",\"off_s\":%d,\"off_ms\":%lld,\"reconnect_ms\":%lld,\"running\":%s,\"step_off\":%lld,"
             "\"step_on\":%lld,\"err_stop\":%d,\"err_start\":%d}",
             (int)off_s, (long long)((t1 - t0) / 1000), (long long)((t2 - t1) / 1000), (run0 && run1) ? "true" : "false",
             run0 ? (long long)st0 : -1LL, run1 ? (long long)st1 : -1LL, (int)e_stop, (int)e_start);
    ESP_LOGI(TAG, "radio back: %s", json);
    dyne_mqtt_pub(sub, json, 1, false, false);
    s_radio_busy = false;
    vTaskDelete(NULL);
}

bool dyne_energy_on_ctl(const char *cmd, const cJSON *root)
{
    if (strcmp(cmd, "energy_stop") == 0) {
        s_stop = true;
        return true;
    }
    char sub[32];
    snprintf(sub, sizeof sub, "node/%d/energy", dyne_node_id());
    if (strcmp(cmd, "energy_radio") == 0) {
        int32_t off_s = get_int(root, "off_s", 60), pin = get_int(root, "mark_gpio", CONFIG_DYNE_ENERGY_MARK_GPIO);
        const char *bad = s_radio_busy ? "radio state already running" : (s_running ? "energy_send is running"
                                                                                       : dyne_energy_check_radio(off_s, pin));
        if (bad) {
            char json[96];
            snprintf(json, sizeof json, "{\"ok\":false,\"err\":\"%s\"}", bad);
            dyne_mqtt_pub(sub, json, 1, false, false);
            return true;
        }
        s_radio_off_s = off_s;
        s_radio_mark = pin;
        s_radio_busy = true;
        if (xTaskCreate(radio_task, "dyne_radio", 4096, NULL, 5, NULL) != pdPASS) {
            s_radio_busy = false;
            dyne_mqtt_pub(sub, "{\"ok\":false,\"err\":\"no memory for the task\"}", 1, false, false);
        }
        return true;
    }
    if (strcmp(cmd, "energy_send") != 0) return false;
    if (s_running || s_radio_busy) {
        dyne_mqtt_pub(sub, s_running ? "{\"ok\":false,\"err\":\"already sending\"}" : "{\"ok\":false,\"err\":\"radio state running\"}",
                      1, false, false);
        return true;
    }
    energy_req_t r = {0};
    r.bytes = get_int(root, "bytes", 256);
    r.rate = get_int(root, "rate", 200);
    r.seconds = get_int(root, "seconds", 60);
    r.port = get_int(root, "port", 9999);
    r.mark = get_int(root, "mark_gpio", CONFIG_DYNE_ENERGY_MARK_GPIO);
    const cJSON *d = cJSON_GetObjectItem(root, "dst");
    const char *bad = dyne_energy_check(r.bytes, r.rate, r.seconds);
    if (!bad && !(cJSON_IsString(d) && strlen(d->valuestring) < sizeof r.dst && inet_addr(d->valuestring) != IPADDR_NONE)) {
        bad = "dst must be an IPv4 address";
    }
    if (!bad && (r.port < 1 || r.port > 65535)) bad = "port must be 1..65535";
    if (!bad) bad = dyne_energy_check_mark(r.mark);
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
