/* Energy measurement: the sending state (issue #310) and the radio-off state (issue #466), in dyne_energy.c. */
#pragma once
#include <stdbool.h>

#include "cJSON.h"

/* Handles energy_send / energy_stop; returns true if the command was one of them. */
bool dyne_energy_on_ctl(const char *cmd, const cJSON *root);

/* Whether energy_radio has the radio off (issue #466): the Wi-Fi event handler then does not reconnect. */
bool dyne_energy_radio_off(void);
