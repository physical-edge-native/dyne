/* Energy measurement: the sending state (dyne_energy.c, issue #310). */
#pragma once
#include <stdbool.h>

#include "cJSON.h"

/* Handles energy_send / energy_stop; returns true if the command was one of them. */
bool dyne_energy_on_ctl(const char *cmd, const cJSON *root);
