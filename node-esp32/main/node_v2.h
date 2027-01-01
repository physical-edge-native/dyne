/*
 * 場のアクター (メールボックス方式) をワイヤ形式v2で同期させる経路 (2026-11-08)。
 * 実装と設定注入の形は node_v2.c の冒頭。
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "wasm_export.h"
#include "cJSON.h"

/* 積み込んだ wasm がメールボックス方式の差込口一式を持てば本経路を有効にして true */
bool dyne_v2_bind(wasm_module_inst_t inst, wasm_exec_env_t env);
/* 本経路が有効か (false なら既存の1次元の経路) */
bool dyne_v2_active(void);
/* 2027-01-01 (issue #573): the content of the section "dyne.split.part" of the loaded file (dyne_part_find), which must
 * stay where it is; NULL if the file has none */
void dyne_v2_set_part(const uint8_t *text, uint32_t len);
/* 本経路の設定注入 (dyne/cfg/<id>) */
void dyne_v2_on_cfg(const char *payload, int len);
/* 本経路の BSP 実行 (start 受信時) */
void dyne_v2_run_bsp(void);
/* 2026-11-29 (issue #143): ctl commands "leave" / "join" for a device leaving and rejoining a run (format at the top
 * of node_v2.c). Returns true if the command was one of them */
bool dyne_v2_on_ctl(const char *cmd, const cJSON *root);
/* issue #466: whether a run is in its step loop, and the step it is computing (for the energy measurement's reports) */
bool dyne_v2_running(uint64_t *step);
