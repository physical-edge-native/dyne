/* PPS recorder (issue #291): a spare ESP32 timestamps the PPS edges of up to 6 devices in hardware.
 *
 * Each device under test toggles a pin at every whole synced second (node-esp32 PPS test mode, dyne_timesync.c).
 * Wire each device's PPS pin to one input below and connect the grounds. The recorder latches every edge with
 * MCPWM capture on the 80 MHz APB clock (12.5 ns) and prints one line per edge over USB:
 *     E,<input>,<level>,<t_ns>
 * t_ns is the recorder's own time; only differences between inputs matter (scripts/pps_analyze.py).
 * Inputs 0-2 use MCPWM group 0 and inputs 3-5 group 1. The two groups have separate capture timers, so every
 * 10 s the recorder catches both in software back to back and prints the offset (#CAL line); group 1's edges
 * are moved onto group 0's timebase. Wi-Fi stays off.
 */
#include <inttypes.h>
#include <stdio.h>

#include "driver/gpio.h"
#include "esp_attr.h"
#include "driver/mcpwm_cap.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "pps_core.h"

#define N_IN 6
/* Input pins on an ESP32-DevKitC-VE: plain GPIOs, no strapping or flash pins. */
static const int IN_GPIO[N_IN] = {4, 16, 17, 18, 19, 21};
#define CAL_PERIOD_US 10000000LL
/* Calibrate this long after an edge, when PPS inputs are quiet (edges cluster around whole seconds). */
#define CAL_DELAY_MS 300

typedef struct {
    uint8_t input;
    uint8_t level;
    uint8_t soft; /* 1: software catch for calibration, not an edge */
    uint32_t cap;
} cap_event_t;

static QueueHandle_t s_q;
static mcpwm_cap_timer_handle_t s_timer[2];
static mcpwm_cap_channel_handle_t s_chan[N_IN];
static volatile uint8_t s_soft_pending[N_IN];
static uint32_t s_res_hz;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t s_dropped;

static bool IRAM_ATTR on_cap(mcpwm_cap_channel_handle_t chan, const mcpwm_capture_event_data_t *ed, void *user)
{
    int input = (int)(intptr_t)user;
    cap_event_t ev = {.input = (uint8_t)input, .level = ed->cap_edge == MCPWM_CAP_EDGE_POS, .cap = ed->cap_value};
    if (s_soft_pending[input]) {
        s_soft_pending[input] = 0;
        ev.soft = 1;
    }
    BaseType_t woken = pdFALSE;
    if (xQueueSendFromISR(s_q, &ev, &woken) != pdTRUE) s_dropped++;
    return woken == pdTRUE;
}

/* Catch group 0 (input 0), group 1 (input 3), group 0 again (input 1, its own capture register) back to back. */
static void calibrate_trigger(void)
{
    portENTER_CRITICAL(&s_mux);
    s_soft_pending[0] = s_soft_pending[3] = s_soft_pending[1] = 1;
    mcpwm_capture_channel_trigger_soft_catch(s_chan[0]);
    mcpwm_capture_channel_trigger_soft_catch(s_chan[3]);
    mcpwm_capture_channel_trigger_soft_catch(s_chan[1]);
    portEXIT_CRITICAL(&s_mux);
}

static void setup(void)
{
    s_q = xQueueCreate(128, sizeof(cap_event_t));
    for (int g = 0; g < 2; g++) {
        mcpwm_capture_timer_config_t tc = {.clk_src = MCPWM_CAPTURE_CLK_SRC_DEFAULT, .group_id = g};
        ESP_ERROR_CHECK(mcpwm_new_capture_timer(&tc, &s_timer[g]));
    }
    ESP_ERROR_CHECK(mcpwm_capture_timer_get_resolution(s_timer[0], &s_res_hz));
    for (int i = 0; i < N_IN; i++) {
        mcpwm_capture_channel_config_t cc = {
            .gpio_num = IN_GPIO[i],
            .prescale = 1,
            .flags.pos_edge = true,
            .flags.neg_edge = true,
        };
        ESP_ERROR_CHECK(mcpwm_new_capture_channel(s_timer[i / 3], &cc, &s_chan[i]));
        gpio_pulldown_en(IN_GPIO[i]); /* an unconnected input stays low instead of floating */
        mcpwm_capture_event_callbacks_t cbs = {.on_cap = on_cap};
        ESP_ERROR_CHECK(mcpwm_capture_channel_register_event_callbacks(s_chan[i], &cbs, (void *)(intptr_t)i));
        ESP_ERROR_CHECK(mcpwm_capture_channel_enable(s_chan[i]));
    }
    for (int g = 0; g < 2; g++) {
        ESP_ERROR_CHECK(mcpwm_capture_timer_enable(s_timer[g]));
        ESP_ERROR_CHECK(mcpwm_capture_timer_start(s_timer[g]));
    }
}

static void print_header(void)
{
    printf("#PPSREC,1,res_hz=%" PRIu32 ",gpio=%d:%d:%d:%d:%d:%d\n", s_res_hz, IN_GPIO[0], IN_GPIO[1], IN_GPIO[2],
           IN_GPIO[3], IN_GPIO[4], IN_GPIO[5]);
}

void app_main(void)
{
    setup();
    print_header();
    int64_t last[2] = {0, 0}; /* last 64-bit value of each group's timer */
    int64_t off1 = 0;         /* group 1 minus group 0, in ticks */
    int have_off = 0;
    int64_t cal_a = 0, cal_b = 0, cal_c = 0;
    int cal_got = 0;
    int64_t next_cal_us = 0, last_edge_us = -CAL_DELAY_MS * 1000LL;
    uint32_t n_edges = 0, n_lines = 0;
    char line[48];

    for (;;) {
        cap_event_t ev;
        if (xQueueReceive(s_q, &ev, pdMS_TO_TICKS(50)) == pdTRUE) {
            int g = ev.input / 3;
            int64_t v = pps_unwrap(last[g], ev.cap);
            last[g] = v;
            if (ev.soft) {
                if (ev.input == 0) cal_a = v, cal_got |= 1;
                else if (ev.input == 3) cal_b = v, cal_got |= 2;
                else if (ev.input == 1) cal_c = v, cal_got |= 4;
                if (cal_got == 7) {
                    off1 = pps_offset(cal_a, cal_b, cal_c);
                    have_off = 1;
                    cal_got = 0;
                    printf("#CAL,off_ticks=%" PRId64 ",catch_ticks=%" PRId64 ",edges=%" PRIu32 ",dropped=%" PRIu32 "\n",
                           off1, cal_c - cal_a, n_edges, s_dropped);
                }
            } else {
                last_edge_us = esp_timer_get_time();
                if (have_off) { /* the group offset is known from the first calibration on */
                    int64_t t = g == 0 ? v : v - off1;
                    if (pps_format_edge(line, sizeof line, ev.input, ev.level, pps_ticks_to_ns(t, s_res_hz)) > 0) {
                        fputs(line, stdout);
                    }
                    n_edges++;
                    if (++n_lines >= 600) { /* repeat the header for a log started late */
                        print_header();
                        n_lines = 0;
                    }
                }
            }
        }
        /* Calibrate when due and the inputs have been quiet for a while (PPS edges cluster around whole seconds),
         * so that a real edge does not land on a channel during its software catch. Also keeps both timers'
         * 64-bit values fresh (pps_unwrap needs a reading at least every 26 s). */
        int64_t now = esp_timer_get_time();
        if (now >= next_cal_us && now - last_edge_us >= CAL_DELAY_MS * 1000LL) {
            cal_got = 0;
            calibrate_trigger();
            next_cal_us = now + CAL_PERIOD_US;
        }
    }
}
