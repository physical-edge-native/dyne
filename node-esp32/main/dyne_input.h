/*
 * For the code on a board that derives a small model's input from a sensor (issue #608).
 *
 * In a run with live input ("input":{"live":true}, node_v2.c) the model takes at every use the newest values given here.
 * Give what the model was trained on, derived on this board; readings of the sensor itself do not belong here. May be
 * called from any task, not from an interrupt. Written by an AI assistant (Claude Code), 2027-01-01.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* `per_place` values for each of the places first .. first + places - 1 of this board's part (its units in increasing
 * order, from 0), sampled at the local time t_us (esp_timer_get_time). 0 = taken, 1 = the run has newer ones, -1 = no run
 * with live input now, or the numbers do not fit the model */
int dyne_input_put(uint32_t first, uint32_t places, uint32_t per_place, const double *values, int64_t t_us);

/* The places of this board's part and the input values of each while a run with live input is going; false otherwise */
bool dyne_input_wanted(uint32_t *places, uint32_t *per_place);

/* Where the board of any part of this run listens for the exchange: the IPv4 address as in struct in_addr (network byte
 * order) and the port as a number. The port after it takes input (dyne_input_put of that board); leave both to the
 * firmware and use others for messages of your own. Call it while dyne_input_wanted says true. false = no such part, or
 * the start message did not say */
bool dyne_input_board(uint32_t part, uint32_t *ip, uint16_t *port);
