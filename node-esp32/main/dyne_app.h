/*
 * A place for an application's own task beside the run (issue #697). Firmware only: neither the messages between the boards
 * nor the solver's interface (crates/dyne-wire) know of it.
 *
 * Built with DYNE_APP_DIR (build.ps1 -App <folder>), the firmware takes in every C file of those folders and calls the two
 * functions below, which one of the files provides. Without the option nothing of this is compiled. An example is in
 * node-esp32/app_example.
 *
 * What an application may use, from a task of its own:
 *   dyne_range_take        the newest frame of the distance sensor; every reader has its own last_seq (dyne_sense.h). A frame
 *                          has the rows that the sensor's settings name: give dyne_range_on_ctl "range" with "row":-1 for all
 *   dyne_imu_take          the samples of the inertial sensor (dyne_sense.h)
 *   dyne_time_now_us       the boards' common time, 0 while it is not known (dyne_timesync.h)
 *   dyne_input_wanted, dyne_input_put, dyne_input_board
 *                          the model's input, and where the other boards are (dyne_input.h)
 *   dyne_mqtt_pub_bin      a report below dyne/; it gives up instead of waiting when too much is waiting (dyne_node.h)
 *   dyne_node_id           this board's number
 * Messages of its own between boards need UDP ports of their own: the board's port and the one after it are the firmware's.
 * Keep its tasks at a priority below 5 and its stack in its own task; nothing here may wait inside a call from the firmware.
 *
 * Written by an AI assistant (Claude Code), 2027-01-02.
 */
#pragma once

#include <stdbool.h>

#include "cJSON.h"

/* Called once, when the network, MQTT and the sensors' tasks have been started (they may not be ready yet). Start a task here
 * and return */
void dyne_app_start(void);

/* A command on dyne/ctl/<id> that the firmware does not know, for the application's settings. Called from the MQTT task: take
 * what is needed and return. true = it was for the application */
bool dyne_app_on_ctl(const char *cmd, const cJSON *root);
