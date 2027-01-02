/*
 * 場のアクター (メールボックス方式) をワイヤ形式v2で同期させる経路 (2026-11-08)
 *
 * 選択: 積み込んだ wasm が送信/受信メールボックスの差込口 (dyne_outbox_read /
 * dyne_inbox_write ほか、crates/heat2d-actor・sdf2d-grid-actor と同じ一式) を持つとき、
 * wasm_up() がこの経路を有効にする。持たない wasm (現行の heat1d_actor_small) では
 * 本ファイルの関数は呼ばれず、既存の1次元の経路 (40バイトの実機形式) は無変化。
 *
 * データ面: 1データグラム = 外箱 (dyne_wire2.h。通番+CRC32) に包んだ
 * 「1つの界面・1つのステップぶんの枠つき v2 メッセージ列」。ファームは中身を
 * 変換しない (送信メールボックスから出たバイト列を界面ごとに分けて包むだけ、
 * 受信側は外箱を外して受信メールボックスへそのまま渡す)。
 * 同期の組み立ては既存の run_bsp と同じ: 送信控え (直近2ステップ)・先着分の取り置き・
 * 過去分を受けたら控えを再送で応答・返事待ちの上限で再送 (バックオフつき)・終了時ドレイン。
 * シミュレータ (crates/dyne-sim2d) の配送規則とも同じ。
 * 2026-11-15 (GitHub issue #29): 同じステップの重複にも控えを再送で応える (界面ごとに再送の最小間隔以上あけて)。
 * 2×2 以上の分割では隣どうしが輪になり、損失が重なると全員が隣の1つを待ったまま止まりうるため (dyne-sim2d の issue #26 と
 * 同じ修正)。受信の扱いの判定は dyne_sync_core.c (PC で検査できる)、規則の正本は docs/2026-11-15-sim2d-loss-jitter.md の
 * 「同期の受信の規則」。あわせて、1つのステップの待ちが mode.stall_ms (既定 10 秒、0 = しない) を超えたら、
 * 待っているステップ・足りない界面・計数を status に出す (再起動はしない。docs/2026-11-13-firmware-nodes.md §14)。
 * 実機の確認のため、mode.test_drop (0〜1 未満、既定 0) で待ちの間に受けたデータグラムをその割合でわざと捨てられる
 * (dyne-sim2d の --loss に当たる試験用の設定。0 なら何もしない)。
 * 2026-11-26 (GitHub issue #167): mode.perf_cap (記録の件数の上限、既定 0 = 記録しない) を与えると、送った・受けた境目の
 * メッセージとステップの時刻を実行中はメモリ (PSRAM があればそこ) に貯め、実行の後、done の status の前に
 * dyne/node/<idx>/perf へ mode.perf_batch 件 (既定 20) ずつ、mode.perf_pace_ms (既定 1000) おきに QoS 1 で出す。
 * 形式は docs/design/2026-11-26-coop-perf-log.md (dyne-sim2d の --perf-log と同じ)。解析は scripts/coop_perf.py --from-mqtt。
 * 測っている最中の通信を記録の送信で乱さないため、実行中は送らない。
 *
 * 設定注入 (dyne/cfg/<id>、本経路の時のみ。暫定の形。docs/2026-11-08-firmware-wire-v2.md):
 *   { "gen":G, "cluster":{"steps":S,"alpha":a,"dt":dt,"step_period_ms":p},
 *     "node":{"idx":i},
 *     "field2d":{"nx":..,"ny":..,"ix0":..,"iy0":..,"h":..,
 *                "faces":[{"face":"w|e|s|n","key":"interface|dirichlet|zero_grad",
 *                          "iface":id,"value":v}, ...],
 *                "cfg":[[key,val], ...]},          ← アクターの dyne_cfg (任意)
 *     "ifaces":[{"id":id,"peer":"ip:port"}, ...],
 *     "mode":{"field_every":k,"rt_every":k},
 *     "feed":{"range":false,"imu":false} }   ← 2026-11-13: センサの値をアクターへ渡すか (任意)
 *   2026-11-13 追加: mode.shape_every (形の区画のメッセージを送る間隔 [ステップ]。形のアクター
 *   (dyne_get_aux を持つ) なら既定 15、それ以外は 0 = 送らない)、field2d.gnx / gny (全体の格子の点の数。任意)
 *   2026-11-13 追加 (IMU の融合。docs/2026-11-13-firmware-nodes.md §13):
 *     "imu":{"t0_us":T, "start_delay_ms":3000, "grid_ms":10000, "time_mode":"stamp|arrival",
 *            "offset_us":0, "offset_per_idx_us":0}
 *   feed.imu のとき: ステップ0を同期した時刻 t0 まで待ってから始め、ステップ s を t0 + s·dt に合わせて進める
 *   (step_period_ms は dt と同じ。省けば dt から決める)。t0 は imu.t0_us → field2d.cfg のキー2 → 自動
 *   (今 + start_delay_ms 以降で最初の grid_ms の倍数) の順で決め、アクターの CFG_T0_US に入れる。
 *   time_mode・offset_us + offset_per_idx_us × node.idx は CFG_TIME_MODE・CFG_TS_OFFSET_US に入れる (わざと同期を崩す)。
 *   融合のアクター (dyne_imu_push を持つ) なら、区間の番号 (dyne_get(0)) が変わるたびに
 *   dyne/node/<id>/imu_fused へ {"step":s,"v":[dyne_get(0..)]} を発行する。
 *   2026-11-15 追加 (実機の入力の再生の記録。GitHub issue #2、docs/2026-11-15-hw-replay.md):
 *     "replay":{"log":true}   ← 任意。既定 false。実行ごとに PC が決める (同じファームで記録する・しないを選べる)
 *   true のとき、actor_setup・range_fed・imu_fed を QoS 1 で発行する (下の「再生の記録」)。
 *   false のときは range_fed も発行しない (2026-11-15 から。以前は feed.range なら常に QoS 0 で発行していた)。
 *
 * 2026-11-13 (docs/2026-11-13-firmware-nodes.md):
 *  - feed.range: 測距 (dyne_range.c) の最新のフレームを、各ステップの送信の後・受信待ちの前に
 *    RANGE_FRAME (src = センサID) として受信メールボックスへ入れる (dyne-sim2d と同じ位置)。
 *    1ステップに渡すのは最新の1枚 (それより前の未渡しのフレームは飛ばして数える)。
 *    渡したフレームは dyne/node/<id>/range_fed に発行する (PC で同じ入力を再生できるように。
 *    2026-11-15 から replay.log のときだけ)。
 *    初期化では、PC の field2d.cfg の後に、形のアクターの CFG_ZONE_ROW (行を取り出して送るなら 0) と
 *    センサの一覧 (CFG_SENSOR_SEL/X/Y/YAW。首振りなら位置ごとに別のID) を注入する。
 *  - feed.imu: IMU (dyne_imu.c) の標本を dyne_step の前に dyne_imu_push で入れる
 *    (crates/imu-fusion-actor の差込口)。アクターが dyne_imu_need_until_us で時刻を示したら、
 *    その時刻までの標本が揃うのを最大 V2_IMU_WAIT_MS 待つ。
 *
 * 分割送信は無し (1436バイトを超える配送単位は送らず誤りで停止する)。実機用の縮小版のアクターは
 * 構造上この上限に収まる (docs/2026-11-13-firmware-nodes.md §G10)。
 *
 * 2026-11-29 (issue #143): a device leaving and rejoining (docs/design/2026-11-28-leave-and-rejoin.md, continue
 * mode). The PC (scripts/rejoin_announcer.py) decides and sends ctl commands on dyne/ctl/<id>:
 *   {"cmd":"leave","iface":j}            the neighbour on interface j is gone: close that face from the first step
 *                                        without its values (dyne_member_core.c; the same rules as dyne-sim2d)
 *   {"cmd":"join","iface":j,"step":J}    it comes back: the face is open again from step J (J must be ahead)
 *   {"cmd":"join","step":J}              this device is the one that comes back: start the configured run at step J
 *                                        as a new device (dyne_set_step after dyne_init2d)
 * A closed face is set to zero gradient with dyne_set_face (no re-initialisation). Status messages carry
 * "left":{"iface","step"}, "joined":{"iface","step"} and "rejoined":{"step"}; a join step already passed is
 * reported as "err":"join_late" and not applied (the PC must announce a new one to every side).
 *
 * 2027-01-01 (issue #573): a part of a split plan. When the solver's file carries the configuration of its part
 * (custom section "dyne.split.part", dyne_part_core.h), the message names only what belongs to the run:
 *   { "gen":G, "cluster":{"steps":S,"step_period_ms":p}, "node":{"idx":P},
 *     "part":{"crc32":C, "peers":[{"part":Q,"peer":"ip:port"}, ...]}, "mode":{...} }
 * P is the part's number in the plan and C the CRC-32 of the section's content: a board that holds another part, or
 * another plan's, refuses. S counts steps of the problem; a solver that sends in several pieces per step is called
 * that many times. The pairs go from the section to dyne_cfg one by one, at the start of every run. A step of such a
 * run that does not return 0 ends it with an error.
 *
 * 2027-01-01 (issue #608): new input at every use of a small model, beside "part":
 *     "input":{"live":true, "period_ms":p, "log":true, "boards":["ip:port", ...]}
 * At the start of every use (S counts uses) the solver gets the newest values that this board's sensor code
 * (dyne_input.h) or another device gave, and for places without any the values of the part's file. Another device sends
 * them to the port after the boards' (V2_INPUT_PORT) in the same envelope: one IFACE_BAND message, src = first place,
 * count = places, per_point = values per place, t_us = time of sampling on the common clock (0 = not known: when it
 * came). A use starts at the earliest p ms after the one before. With "log" every use is published at
 * dyne/node/<idx>/use (dyne_input_record) for `dyne-split-boards --replay`. "boards" (optional) has the address of every
 * part's board in order, for sensor code that sends to boards this one has no link with (dyne_input_board).
 */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_random.h" /* 2026-11-15: mode.test_drop (試験用のわざとの損失) */
#include "lwip/sockets.h"
#include "cJSON.h"

#include "wasm_export.h"
#include "dyne_node.h"
#include "dyne_wire2.h"
#include "node_v2.h"
#include "dyne_timesync.h" /* 2026-11-11: 時刻印 */
#include "dyne_sense.h"    /* 2026-11-13: 測距・IMU の値をアクターへ */
#include "dyne_shape_msg.h" /* 2026-11-13: 形の区画のメッセージ (PC の常駐版へ) */
#include "dyne_sync_core.h" /* 2026-11-15: 同期の受信の判定 (issue #29) */
#include "dyne_perf_core.h" /* 2026-11-26: 協調して動かしたときの記録 (issue #167) */
#include "esp_heap_caps.h"  /* 2026-11-26: 記録の領域を PSRAM に取る */
#include "dyne_member_core.h" /* 2026-11-29: leave and rejoin (issue #143) */
#include "dyne_part_core.h"   /* 2027-01-01: a part of a split plan (issue #573) */
#include "dyne_input.h"       /* 2027-01-01: new input at every use (issue #608) */
#include "dyne_input_core.h"
#include "dyne_buf.h"          /* 2027-01-01: text that stays inside its buffer (issue #594) */

static const char *TAG = "dyne-v2";

#define V2_MAX_IFACES  DYNE_PART_MAX_LINKS /* 2027-01-01 (issue #594): eight neighbours and a global model */
#define V2_DIRECTIONS  4      /* 2次元: 東西南北 (faces 0 to 3; what a solver without dyne_max_links has) */
#define V2_TIMEOUT_US  100000 /* 返事待ちの上限 (1次元の経路と同じ) */
#define V2_RESEND_MIN_US 20000
#define V2_RECV_SLICE_MS 20
#ifndef V2_DRAIN_MS /* (host_run sets a shorter one) */
#define V2_DRAIN_MS    3000
#endif
#ifndef V2_INPUT_PORT /* 2027-01-01 (issue #608): a socket of its own, so that input never delays the exchange */
#define V2_INPUT_PORT  (CONFIG_DYNE_UDP_PORT + 1)
#endif
#define V2_MAX_BOARDS 64
#define V2_USE_MAX_OUTBOX 32768 /* no record of a use is added to more than this waiting for the broker */
#define V2_STALL_DEFAULT_MS 10000 /* 2026-11-15: 1つのステップの待ちがこれを超えたら status に出す (mode.stall_ms) */

/* 面ID・面の種類・戻り値 (crates/dyne-wire/src/abi.rs の field2d と同じ値) */
#define F2_BC_DIRICHLET 0
#define F2_BC_INTERFACE 1
#define F2_BC_ZERO_GRAD 2
#define F2_INBOX_OK     0
#define F2_STEP_OK      0

/* 形の格子型アクターの dyne_cfg のキー (crates/dyne-wire/src/abi.rs の sdf2d と同じ値) */
#define SDF_CFG_ZONE_ROW   9
#define SDF_CFG_SENSOR_SEL 10
#define SDF_CFG_SENSOR_X   11
#define SDF_CFG_SENSOR_Y   12
#define SDF_CFG_SENSOR_YAW 13
#define V2_IMU_WAIT_MS     300  /* IMU の標本が揃うのを待つ上限 */
#define V2_IMU_BATCH       32
#define SDF_CFG_ORIGIN_X   0
#define SDF_CFG_ORIGIN_Y   1
#define SDF_AUX_D          1
#define SDF_AUX_W          2
#define V2_SHAPE_DEFAULT_EVERY 15     /* 15Hz で約1秒ごと */
/* IMU の融合のアクターの dyne_cfg のキー (crates/dyne-wire/src/abi.rs の imu と同じ値) */
#define IMU_CFG_TIME_MODE    1
#define IMU_CFG_T0_US        2
#define IMU_CFG_TS_OFFSET_US 3
#define IMU_FUSED_MAX        32
#define V2_SHAPE_MAX_OUTBOX    32768  /* MQTT のアウトボックスがこれを超えていたら送らない */

/* ==== 差込口 ==== */
static bool s_active;
static wasm_module_inst_t s_inst;
static wasm_exec_env_t s_env;
static wasm_function_inst_t f_set_face, f_init2d, f_msg_buf, f_msg_cap, f_outbox, f_inbox,
    f_step, f_len, f_get, f_cfg, f_dropped, f_rejected, f_missing;
static wasm_function_inst_t f_imu_push, f_imu_need; /* 2026-11-13: IMU の融合のアクター (任意) */
static wasm_function_inst_t f_get_aux; /* 2026-11-13: 形のアクター (d・w の読み出し。任意) */
static wasm_function_inst_t f_input_len, f_input; /* 2027-01-01: new input at every use (optional, issue #608) */
static int s_faces = V2_DIRECTIONS; /* 2027-01-01 (issue #594): links the loaded solver takes */
static wasm_function_inst_t f_by_clock; /* 2027-01-01 (issue #656): steps by the clock (optional) */
static wasm_function_inst_t f_set_step; /* 2026-11-29: dyne_set_step (a rejoining device; optional, issue #143) */

/* 2027-01-01 (issue #573): the content of the loaded file's section, where it lies (flash or RAM) */
static const uint8_t *s_part_text;
static uint32_t s_part_len, s_part_crc;

void dyne_v2_set_part(const uint8_t *text, uint32_t len)
{
    s_part_text = text;
    s_part_len = text ? len : 0;
    s_part_crc = text ? dyne_env_crc32(text, len) : 0;
}

static bool alloc_cfg(void);
static uint32_t call_u32(wasm_function_inst_t f);

bool dyne_v2_bind(wasm_module_inst_t inst, wasm_exec_env_t env)
{
    s_inst = inst;
    s_env = env;
    f_outbox = wasm_runtime_lookup_function(inst, "dyne_outbox_read");
    f_inbox = wasm_runtime_lookup_function(inst, "dyne_inbox_write");
    if (!f_outbox || !f_inbox) return false; /* メールボックス方式でない → 既存の経路 */
    f_set_face = wasm_runtime_lookup_function(inst, "dyne_set_face");
    f_init2d = wasm_runtime_lookup_function(inst, "dyne_init2d");
    f_msg_buf = wasm_runtime_lookup_function(inst, "dyne_msg_buf");
    f_msg_cap = wasm_runtime_lookup_function(inst, "dyne_msg_cap");
    f_step = wasm_runtime_lookup_function(inst, "dyne_step");
    f_len = wasm_runtime_lookup_function(inst, "dyne_len");
    f_get = wasm_runtime_lookup_function(inst, "dyne_get");
    f_cfg = wasm_runtime_lookup_function(inst, "dyne_cfg");
    f_dropped = wasm_runtime_lookup_function(inst, "dyne_dropped");
    f_rejected = wasm_runtime_lookup_function(inst, "dyne_rejected");
    f_missing = wasm_runtime_lookup_function(inst, "dyne_missing");
    f_imu_push = wasm_runtime_lookup_function(inst, "dyne_imu_push");
    f_imu_need = wasm_runtime_lookup_function(inst, "dyne_imu_need_until_us");
    f_get_aux = wasm_runtime_lookup_function(inst, "dyne_get_aux");
    f_set_step = wasm_runtime_lookup_function(inst, "dyne_set_step");
    f_input_len = wasm_runtime_lookup_function(inst, "dyne_input_len");
    f_input = wasm_runtime_lookup_function(inst, "dyne_input");
    f_by_clock = wasm_runtime_lookup_function(inst, "dyne_by_clock");
    wasm_function_inst_t f_links = wasm_runtime_lookup_function(inst, "dyne_max_links");
    uint32_t links = f_links ? call_u32(f_links) : V2_DIRECTIONS;
    s_faces = links < V2_DIRECTIONS ? V2_DIRECTIONS : links > V2_MAX_IFACES ? V2_MAX_IFACES : (int)links;
    s_active = f_set_face && f_init2d && f_msg_buf && f_msg_cap && f_step && f_len && f_get;
    if (s_active && !alloc_cfg()) { ESP_LOGE(TAG, "v2 cfg alloc"); s_active = false; }
    if (!s_active) ESP_LOGE(TAG, "mailbox exports incomplete");
    else ESP_LOGI(TAG, "mailbox actor detected: wire v2 path");
    return s_active;
}

bool dyne_v2_active(void)
{
    return s_active;
}

static uint32_t call_u32(wasm_function_inst_t f)
{
    wasm_val_t r[1];
    wasm_runtime_call_wasm_a(s_env, f, 1, r, 0, NULL);
    return (uint32_t)r[0].of.i32;
}

static uint64_t call_u64(wasm_function_inst_t f)
{
    if (!f) return 0;
    wasm_val_t r[1];
    wasm_runtime_call_wasm_a(s_env, f, 1, r, 0, NULL);
    return (uint64_t)r[0].of.i64;
}

static double get_k(uint32_t k)
{
    wasm_val_t a[1] = { { .kind = WASM_I32, .of.i32 = (int32_t)k } };
    wasm_val_t r[1];
    wasm_runtime_call_wasm_a(s_env, f_get, 1, r, 1, a);
    return r[0].of.f64;
}

/* ==== 設定 ==== */
/* 本経路の設定。静的領域に置くと既存の1次元の経路の空きメモリを減らすので、
 * 本経路が有効になったとき (dyne_v2_bind) にだけヒープに確保する */
typedef struct {
    uint32_t nx, ny, ix0, iy0;
    double h, alpha, dt;
    uint32_t steps;
    int step_period_ms;
    int face_kind[V2_MAX_IFACES];
    uint64_t face_param[V2_MAX_IFACES];
    int n_cfg;
    int n_ifaces;
    struct { uint32_t id; struct sockaddr_in peer; } ifaces[V2_MAX_IFACES];
    int field_every, rt_every;
    bool feed_range, feed_imu; /* 2026-11-13 */
    int shape_every;          /* 2026-11-13: 形の区画のメッセージの間隔 (0 = 送らない) */
    uint32_t gnx, gny;
    /* 2026-11-13: IMU の融合の実行 */
    bool imu_t0_given;
    int64_t imu_t0;
    int imu_start_delay_ms, imu_grid_ms;
    int imu_time_mode;        /* -1 = 注入しない */
    bool imu_off_given;
    double imu_off_us;
    bool replay_log;          /* 2026-11-15: 再生の記録 (replay.log) */
    int stall_ms;             /* 2026-11-15: 止まっていることの報告の間隔 (mode.stall_ms。0 = しない。issue #29) */
    double test_drop;         /* 2026-11-15: 待ちの間に受けたデータグラムをわざと捨てる割合 (mode.test_drop。試験用。既定 0) */
    int perf_cap;             /* 2026-11-26: 記録の件数の上限 (mode.perf_cap。0 = 記録しない。issue #167) */
    int perf_batch;           /* 2026-11-26: 1つのメッセージに入れる件数 (mode.perf_batch。既定 20) */
    int perf_pace_ms;         /* 2026-11-26: 記録のメッセージの間隔 (mode.perf_pace_ms。既定 1000) */
    bool from_part;           /* 2027-01-01: the configuration is the file's section (issue #573) */
    dyne_part_t part;
    bool live, live_log;      /* 2027-01-01: new input at every use, and its record (issue #608) */
    int live_period_ms;
    int clock_ms, clock_wait_ms; /* 2027-01-01 (issue #656): length of a step by the clock (0 = the synchronous mode) */
    int64_t clock_t0;            /* when step 0 begins, in the synchronised time (us) */
    bool clock_log;
    uint32_t n_boards;
    struct sockaddr_in boards[V2_MAX_BOARDS]; /* by part */
} v2cfg_t;
static v2cfg_t *s_cp;
#define s_c (*s_cp)
/* 2027-01-02 (issue #687): the solver's configuration values, as many as the message has (they were 32 at most). The
 * memory grows and is never given back: the broker repeats a configuration after a reconnection, also during a run */
typedef struct { uint32_t key; double val; } v2_pair_t;
static v2_pair_t *s_pairs;
static int s_pairs_room;

static bool pairs_room(int n)
{
    if (n <= s_pairs_room) return true;
    v2_pair_t *more = realloc(s_pairs, (size_t)n * sizeof(*more));
    if (!more) return false;
    s_pairs = more;
    s_pairs_room = n;
    return true;
}

static bool alloc_cfg(void)
{
    if (!s_cp) s_cp = calloc(1, sizeof(v2cfg_t));
    return s_cp != NULL;
}

static int num_i(const cJSON *o, const char *k, int def)
{
    const cJSON *v = cJSON_GetObjectItem(o, k);
    return cJSON_IsNumber(v) ? v->valueint : def;
}
static double num_d(const cJSON *o, const char *k, double def)
{
    const cJSON *v = cJSON_GetObjectItem(o, k);
    return cJSON_IsNumber(v) ? v->valuedouble : def;
}

static bool parse_peer(const cJSON *v, struct sockaddr_in *p)
{
    char ip[24];
    int port = 0;
    if (!cJSON_IsString(v) || sscanf(v->valuestring, "%23[^:]:%d", ip, &port) != 2) return false;
    memset(p, 0, sizeof(*p));
    p->sin_family = AF_INET;
    p->sin_port = htons(port);
    p->sin_addr.s_addr = inet_addr(ip);
    return true;
}

/* 2027-01-01 (issue #573): the "part" form of the configuration. Fills what "field2d" and "ifaces" would */
static bool parse_part(const cJSON *pt, int idx, char *err, size_t errlen)
{
    dyne_part_t *q = &s_c.part;
    if (!s_part_text) { snprintf(err, errlen, "the solver's file holds no part of a plan"); return false; }
    if (!f_cfg || dyne_part_read(s_part_text, s_part_len, q) != 0) {
        snprintf(err, errlen, "the part in the solver's file cannot be read");
        return false;
    }
    if (idx < 0 || (uint32_t)idx != q->part || num_d(pt, "crc32", -1.0) != (double)s_part_crc) {
        snprintf(err, errlen, "this board holds part %u with crc32 %u", (unsigned)q->part, (unsigned)s_part_crc);
        return false;
    }
    if (s_c.steps == 0 || s_c.steps > UINT32_MAX / q->substeps) { snprintf(err, errlen, "bad steps"); return false; }
    s_c.steps *= q->substeps;
    s_c.nx = s_c.ny = 1;
    s_c.h = s_c.alpha = s_c.dt = 1.0;
    const cJSON *peers = cJSON_GetObjectItem(pt, "peers"), *e;
    if (q->n_links > s_faces) {
        snprintf(err, errlen, "the part has %d links and its solver takes %d", q->n_links, s_faces);
        return false;
    }
    for (int f = 0; f < V2_MAX_IFACES; f++) s_c.face_kind[f] = F2_BC_ZERO_GRAD;
    for (int f = 0; f < q->n_links; f++) {
        int hit = 0;
        cJSON_ArrayForEach(e, peers) {
            if (num_d(e, "part", -1.0) != (double)q->links[f].part) continue;
            if (!parse_peer(cJSON_GetObjectItem(e, "peer"), &s_c.ifaces[f].peer)) { hit = -1; break; }
            hit++;
        }
        if (hit != 1) { snprintf(err, errlen, "no address for part %u", (unsigned)q->links[f].part); return false; }
        s_c.ifaces[f].id = q->links[f].id;
        s_c.face_kind[f] = F2_BC_INTERFACE;
        s_c.face_param[f] = q->links[f].id;
    }
    s_c.n_ifaces = q->n_links;
    s_c.from_part = true;
    return true;
}

static bool parse_cfg_v2(const char *payload, int len, uint32_t *gen, int *idx,
                         char *err, size_t errlen)
{
    cJSON *root = cJSON_ParseWithLength(payload, len);
    if (!root) { snprintf(err, errlen, "json parse"); return false; }
    bool ok = false;
    memset(&s_c, 0, sizeof(s_c));
    do {
        const cJSON *cl = cJSON_GetObjectItem(root, "cluster");
        const cJSON *nd = cJSON_GetObjectItem(root, "node");
        const cJSON *f2 = cJSON_GetObjectItem(root, "field2d");
        const cJSON *ifs = cJSON_GetObjectItem(root, "ifaces");
        const cJSON *mo = cJSON_GetObjectItem(root, "mode");
        const cJSON *pt = cJSON_GetObjectItem(root, "part"); /* 2027-01-01 (issue #573) */
        if (!cl || !nd || !f2 == !pt) { snprintf(err, errlen, "cluster, node and one of field2d and part"); break; }
        *gen = (uint32_t)num_d(root, "gen", 0);
        *idx = num_i(nd, "idx", -1);
        s_c.steps = (uint32_t)num_d(cl, "steps", 0);
        s_c.alpha = num_d(cl, "alpha", 1.0);
        s_c.dt = num_d(cl, "dt", 1e-4);
        s_c.step_period_ms = num_i(cl, "step_period_ms", 0);
        if (pt && !parse_part(pt, *idx, err, errlen)) break;
        if (f2) { /* (the block keeps its indentation: nothing in it changed) */
        s_c.nx = (uint32_t)num_i(f2, "nx", 0);
        s_c.ny = (uint32_t)num_i(f2, "ny", 0);
        s_c.ix0 = (uint32_t)num_i(f2, "ix0", 0);
        s_c.iy0 = (uint32_t)num_i(f2, "iy0", 0);
        s_c.h = num_d(f2, "h", 0.0);
        if (s_c.nx == 0 || s_c.ny == 0 || s_c.steps == 0 || !(s_c.h > 0.0)) {
            snprintf(err, errlen, "bad nx/ny/h/steps"); break;
        }
        for (int f = 0; f < V2_MAX_IFACES; f++) s_c.face_kind[f] = F2_BC_ZERO_GRAD;
        const cJSON *faces = cJSON_GetObjectItem(f2, "faces");
        const cJSON *e;
        bool bad = false;
        cJSON_ArrayForEach(e, faces) {
            const cJSON *fc = cJSON_GetObjectItem(e, "face");
            const cJSON *ky = cJSON_GetObjectItem(e, "key");
            if (!cJSON_IsString(fc) || !cJSON_IsString(ky)) { bad = true; break; }
            const char *fs = fc->valuestring;
            int f = !strcmp(fs, "w") ? 0 : !strcmp(fs, "e") ? 1 : !strcmp(fs, "s") ? 2
                  : !strcmp(fs, "n") ? 3 : -1;
            if (f < 0) { bad = true; break; }
            if (!strcmp(ky->valuestring, "interface")) {
                s_c.face_kind[f] = F2_BC_INTERFACE;
                s_c.face_param[f] = (uint64_t)num_i(e, "iface", -1);
            } else if (!strcmp(ky->valuestring, "dirichlet")) {
                double v = num_d(e, "value", 0.0);
                s_c.face_kind[f] = F2_BC_DIRICHLET;
                memcpy(&s_c.face_param[f], &v, 8); /* f64 のビット列 */
            } else if (!strcmp(ky->valuestring, "zero_grad")) {
                s_c.face_kind[f] = F2_BC_ZERO_GRAD;
            } else { bad = true; break; }
        }
        if (bad) { snprintf(err, errlen, "bad face entry"); break; }
        const cJSON *ac = cJSON_GetObjectItem(f2, "cfg");
        if (!pairs_room(cJSON_GetArraySize(ac))) { snprintf(err, errlen, "no memory for the actor cfg"); break; }
        cJSON_ArrayForEach(e, ac) {
            if (!cJSON_IsArray(e) || cJSON_GetArraySize(e) != 2) {
                bad = true; break;
            }
            s_pairs[s_c.n_cfg].key = (uint32_t)cJSON_GetArrayItem(e, 0)->valuedouble;
            s_pairs[s_c.n_cfg].val = cJSON_GetArrayItem(e, 1)->valuedouble;
            s_c.n_cfg++;
        }
        if (bad || (s_c.n_cfg > 0 && !f_cfg)) { snprintf(err, errlen, "bad actor cfg"); break; }
        cJSON_ArrayForEach(e, ifs) {
            if (s_c.n_ifaces >= V2_MAX_IFACES) { bad = true; break; }
            const cJSON *id = cJSON_GetObjectItem(e, "id");
            const cJSON *pr = cJSON_GetObjectItem(e, "peer");
            if (!cJSON_IsNumber(id) || !parse_peer(pr, &s_c.ifaces[s_c.n_ifaces].peer)) { bad = true; break; }
            s_c.ifaces[s_c.n_ifaces].id = (uint32_t)id->valueint;
            s_c.n_ifaces++;
        }
        if (bad) { snprintf(err, errlen, "bad iface entry"); break; }
        /* 界面の面と結線の対応: 界面の面ごとに同じIDの結線がちょうど1つ */
        int n_if_faces = 0;
        for (int f = 0; f < V2_DIRECTIONS; f++) {
            if (s_c.face_kind[f] != F2_BC_INTERFACE) continue;
            n_if_faces++;
            int hit = 0;
            for (int i = 0; i < s_c.n_ifaces; i++) hit += s_c.ifaces[i].id == (uint32_t)s_c.face_param[f];
            if (hit != 1) bad = true;
        }
        if (bad || n_if_faces != s_c.n_ifaces) { snprintf(err, errlen, "iface/face mismatch"); break; }
        } /* f2 */
        s_c.field_every = mo ? num_i(mo, "field_every", 50) : 50;
        s_c.rt_every = mo ? num_i(mo, "rt_every", 100) : 100;
        s_c.stall_ms = mo ? num_i(mo, "stall_ms", V2_STALL_DEFAULT_MS) : V2_STALL_DEFAULT_MS;
        if (s_c.stall_ms < 0) s_c.stall_ms = 0;
        s_c.test_drop = mo ? num_d(mo, "test_drop", 0.0) : 0.0;
        if (!(s_c.test_drop >= 0.0 && s_c.test_drop < 1.0)) { snprintf(err, errlen, "mode.test_drop: 0 <= p < 1"); break; }
        s_c.perf_cap = mo ? num_i(mo, "perf_cap", 0) : 0;
        s_c.perf_batch = mo ? num_i(mo, "perf_batch", 20) : 20;
        s_c.perf_pace_ms = mo ? num_i(mo, "perf_pace_ms", 1000) : 1000;
        if (s_c.perf_cap < 0 || s_c.perf_batch < 1 || s_c.perf_pace_ms < 0) {
            snprintf(err, errlen, "mode.perf_cap >= 0, perf_batch >= 1, perf_pace_ms >= 0");
            break;
        }
        s_c.shape_every = mo ? num_i(mo, "shape_every", f_get_aux ? V2_SHAPE_DEFAULT_EVERY : 0)
                             : (f_get_aux ? V2_SHAPE_DEFAULT_EVERY : 0);
        if (s_c.shape_every > 0 && !f_get_aux) { snprintf(err, errlen, "shape_every needs dyne_get_aux"); break; }
        s_c.gnx = (uint32_t)num_i(f2, "gnx", 0);
        s_c.gny = (uint32_t)num_i(f2, "gny", 0);
        if (s_c.nx > 65535 || s_c.ny > 65535 || s_c.ix0 > 65535 || s_c.iy0 > 65535 || s_c.gnx > 65535
            || s_c.gny > 65535) { snprintf(err, errlen, "grid too large for shape msg"); break; }
        const cJSON *in = cJSON_GetObjectItem(root, "input"); /* 2027-01-01 (issue #608) */
        if (in) {
            s_c.live = cJSON_IsTrue(cJSON_GetObjectItem(in, "live"));
            s_c.live_log = s_c.live && cJSON_IsTrue(cJSON_GetObjectItem(in, "log"));
            s_c.live_period_ms = num_i(in, "period_ms", 0);
            if (s_c.live_period_ms < 0) { snprintf(err, errlen, "input.period_ms >= 0"); break; }
            const cJSON *bs = cJSON_GetObjectItem(in, "boards"), *b;
            bool good = true;
            cJSON_ArrayForEach(b, bs) {
                good = s_c.n_boards < V2_MAX_BOARDS && parse_peer(b, &s_c.boards[s_c.n_boards]);
                if (!good) break;
                s_c.n_boards++;
            }
            if (!good) { snprintf(err, errlen, "input.boards: up to %d addresses ip:port", V2_MAX_BOARDS); break; }
        }
        if (s_c.live && (!pt || !f_input || !f_input_len)) {
            snprintf(err, errlen, "live input needs a part whose solver takes it");
            break;
        }
        const cJSON *ck = cJSON_GetObjectItem(root, "clock"); /* 2027-01-01 (issue #656) */
        if (ck) {
            s_c.clock_ms = num_i(ck, "period_ms", 0);
            s_c.clock_wait_ms = num_i(ck, "wait_ms", 10);
            s_c.clock_t0 = (int64_t)num_d(ck, "t0_us", 0.0);
            s_c.clock_log = cJSON_IsTrue(cJSON_GetObjectItem(ck, "log"));
            if (s_c.clock_ms < 1 || s_c.clock_wait_ms < 0 || (int64_t)s_c.clock_wait_ms * s_c.part.substeps >= s_c.clock_ms || s_c.clock_t0 <= 0) {
                snprintf(err, errlen, "clock: period_ms > wait_ms * calls >= 0, t0_us > 0");
                break;
            }
            if (!pt || !f_by_clock || !f_set_step) {
                snprintf(err, errlen, "steps by the clock need a part whose solver has them");
                break;
            }
        }
        const cJSON *fd = cJSON_GetObjectItem(root, "feed");
        if (fd) {
            s_c.feed_range = cJSON_IsTrue(cJSON_GetObjectItem(fd, "range"));
            s_c.feed_imu = cJSON_IsTrue(cJSON_GetObjectItem(fd, "imu"));
        }
        if (s_c.feed_range && !f_cfg) { snprintf(err, errlen, "feed.range needs dyne_cfg"); break; }
        if (s_c.feed_imu && !f_imu_push) { snprintf(err, errlen, "feed.imu needs dyne_imu_push"); break; }
        /* 2026-11-15: 再生の記録を実行ごとに切り替える (GitHub issue #2) */
        const cJSON *rp = cJSON_GetObjectItem(root, "replay");
        s_c.replay_log = rp && cJSON_IsTrue(cJSON_GetObjectItem(rp, "log"));
        /* 2026-11-13: IMU の融合の実行 (開始の時刻・実時間に合わせた進み方・わざとずらす設定) */
        s_c.imu_time_mode = -1;
        s_c.imu_start_delay_ms = 3000;
        s_c.imu_grid_ms = 10000;
        if (s_c.feed_imu) {
            int per = (int)lround(s_c.dt * 1000.0);
            if (fabs(s_c.dt * 1000.0 - per) > 1e-6 || per <= 0) { snprintf(err, errlen, "imu run: dt must be whole ms"); break; }
            if (s_c.step_period_ms == 0) s_c.step_period_ms = per;
            else if (s_c.step_period_ms != per) { snprintf(err, errlen, "imu run: step_period_ms must equal dt"); break; }
            for (int j = 0; j < s_c.n_cfg; j++)
                if (s_pairs[j].key == IMU_CFG_T0_US) { s_c.imu_t0 = (int64_t)s_pairs[j].val; s_c.imu_t0_given = true; }
            const cJSON *im = cJSON_GetObjectItem(root, "imu");
            if (im) {
                const cJSON *t = cJSON_GetObjectItem(im, "t0_us");
                if (cJSON_IsNumber(t)) { s_c.imu_t0 = (int64_t)t->valuedouble; s_c.imu_t0_given = true; }
                s_c.imu_start_delay_ms = num_i(im, "start_delay_ms", 3000);
                s_c.imu_grid_ms = num_i(im, "grid_ms", 10000);
                const cJSON *tm = cJSON_GetObjectItem(im, "time_mode");
                if (cJSON_IsString(tm)) {
                    if (!strcmp(tm->valuestring, "stamp")) s_c.imu_time_mode = 0;
                    else if (!strcmp(tm->valuestring, "arrival")) s_c.imu_time_mode = 1;
                    else { snprintf(err, errlen, "imu.time_mode: stamp|arrival"); break; }
                }
                const cJSON *o1 = cJSON_GetObjectItem(im, "offset_us"), *o2 = cJSON_GetObjectItem(im, "offset_per_idx_us");
                if (cJSON_IsNumber(o1) || cJSON_IsNumber(o2)) {
                    s_c.imu_off_given = true;
                    s_c.imu_off_us = (cJSON_IsNumber(o1) ? o1->valuedouble : 0.0)
                                   + (cJSON_IsNumber(o2) ? o2->valuedouble : 0.0) * (double)*idx;
                }
            }
        }
        ok = true;
    } while (0);
    cJSON_Delete(root);
    return ok;
}

void dyne_v2_on_cfg(const char *payload, int len)
{
    char err[96] = "", sub[32], json[160];
    uint32_t gen = 0;
    int idx = -1;
    snprintf(sub, sizeof(sub), "cfg/%d/ack", dyne_node_id());
    if (parse_cfg_v2(payload, len, &gen, &idx, err, sizeof(err))) {
        /* 共通部 (start の受理判定・発行のトピック名) は g_cfg に置く */
        memset(&g_cfg, 0, sizeof(g_cfg));
        g_cfg.valid = true;
        g_cfg.gen = gen;
        g_cfg.idx = idx;
        g_cfg.role = 0;
        g_cfg.steps = s_c.steps;
        snprintf(json, sizeof(json), "{\"ok\":true,\"idx\":%d,\"gen\":%u,\"crc32\":\"0x%08X\",\"wire\":2}",
                 idx, (unsigned)gen, (unsigned)dyne_crc32((const uint8_t *)payload, len));
        dyne_mqtt_pub(sub, json, 1, false, false);
        char st[48];
        snprintf(st, sizeof(st), "\"gen\":%u", (unsigned)gen);
        dyne_mqtt_pub_status(DYNE_ST_CONFIGURED, st);
        ESP_LOGI(TAG, "cfg accepted: idx=%d %ux%u at (%u,%u) ifaces=%d", idx,
                 (unsigned)s_c.nx, (unsigned)s_c.ny, (unsigned)s_c.ix0, (unsigned)s_c.iy0, s_c.n_ifaces);
    } else {
        g_cfg.valid = false;
        snprintf(json, sizeof(json), "{\"ok\":false,\"idx\":%d,\"err\":\"%s\"}", dyne_node_id(), err);
        dyne_mqtt_pub(sub, json, 1, false, false);
        ESP_LOGE(TAG, "cfg rejected: %s", err);
    }
}

/* ==== BSP 協調 (run_bsp と同じ組み立て) ==== */

typedef struct {
    uint32_t id;
    struct sockaddr_in peer;
    struct { uint64_t step; int len; uint32_t ulen; bool valid; uint8_t buf[DYNE_ENV_MAX_DATAGRAM]; } slot[2]; /* ulen: 配送単位の大きさ (外箱を除く。記録用) */
    struct { uint64_t step; size_t len; bool valid; uint8_t buf[DYNE_ENV_MAX_PAYLOAD]; } pend;
    uint8_t unit[DYNE_ENV_MAX_PAYLOAD]; /* 送信する配送単位の組み立て */
    size_t unit_len;
    bool got;
    int64_t last_send;
    dyne_sync_echo_t echo; /* 2026-11-15: 同じステップの重複への応答の記録 (issue #29) */
} v2link_t;
/* 2027-01-01 (issue #640): what a split counts per link of a board (LINK_BYTES, crates/dyne-split/src/board_files.rs) */
_Static_assert(sizeof(v2link_t) <= 5952, "a link takes more memory than dyne partition counts");

static uint64_t st_sent, st_resend, st_replay, st_bad_env, st_rejected, st_missing;
static uint64_t st_echo, st_stall; /* 2026-11-15: 同じステップの重複への応答 (replay にも含む)・止まっていることの報告の数 */
/* 2027-01-01 (issue #656): in the synchronous mode, how many of the neighbours' messages had come 10, 20, 30 and 50 ms after this board
 * began to send its own of the same step; the last place counts all. It says how long a board that steps by the clock should wait */
static const int s_wait_ms[] = { 10, 20, 30, 50 };
static uint32_t st_wait[5];
static uint64_t st_test_drop;      /* 2026-11-15: mode.test_drop でわざと捨てた数 */
/* 2026-11-13: センサの受け渡しの計数 */
static uint64_t st_shape_sent, st_shape_skip; /* 2026-11-13 */
static uint64_t st_fused_sent; /* 2026-11-13 */
static int64_t s_imu_t0_run, s_imu_late_start_ms;
static uint64_t st_rf_fed, st_rf_skip, st_rf_rej, st_imu_pushed, st_imu_late, st_imu_early, st_imu_lost,
    st_imu_wait_to;

/* ---- 2026-11-29 (issue #143): leave and rejoin. The MQTT task queues the PC's commands (dyne_v2_on_ctl); the run
 * loop applies them (member_apply) at safe points: while waiting for a step's values, and after computing a step ---- */
#define V2_ANN_MAX 8
typedef struct {
    bool join;
    uint32_t iface;
    uint64_t step;
} v2ann_t;
static portMUX_TYPE s_ann_mux = portMUX_INITIALIZER_UNLOCKED;
static v2ann_t s_ann[V2_ANN_MAX];
static int s_ann_n;
static volatile bool s_running;                           /* dyne_v2_run_bsp is in its step loop */
static volatile uint64_t s_step_now;                      /* issue #466: the step being computed (energy report) */
static volatile uint64_t s_join_self = DYNE_MEMBER_NEVER; /* this device rejoins at this step */
static dyne_member_face_t s_mem[V2_MAX_IFACES];           /* per link: steps the face is closed */
static bool s_mem_open[V2_MAX_IFACES];                    /* the kind last given to the actor (true = interface) */
static int s_mem_face[V2_MAX_IFACES];                     /* per link: face index (W, E, S, N) */

bool dyne_v2_running(uint64_t *step)
{
    if (step) *step = s_step_now;
    return s_running;
}

bool dyne_v2_on_ctl(const char *cmd, const cJSON *root)
{
    bool join = strcmp(cmd, "join") == 0;
    if (!join && strcmp(cmd, "leave") != 0) return false;
    const cJSON *jf = cJSON_GetObjectItem(root, "iface");
    const cJSON *js = cJSON_GetObjectItem(root, "step");
    if (join && !cJSON_IsNumber(jf)) {
        /* this device rejoins: start the configured run at step J */
        if (!cJSON_IsNumber(js) || js->valuedouble < 1) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"join: step missing\"");
        } else if (s_running) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"join: already running\"");
        } else if (!s_active || !g_cfg.valid) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"join: no configuration\"");
        } else {
            s_join_self = (uint64_t)js->valuedouble;
            g_stop_req = false;
            g_start_req = true;
        }
        return true;
    }
    if (!cJSON_IsNumber(jf) || (join && (!cJSON_IsNumber(js) || js->valuedouble < 1))) {
        dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"leave/join: iface or step missing\"");
        return true;
    }
    if (!s_running) return true; /* not in a run: nothing to close or open */
    bool full = false;
    portENTER_CRITICAL(&s_ann_mux);
    if (s_ann_n < V2_ANN_MAX) {
        s_ann[s_ann_n].join = join;
        s_ann[s_ann_n].iface = (uint32_t)jf->valuedouble;
        s_ann[s_ann_n].step = join ? (uint64_t)js->valuedouble : 0;
        s_ann_n++;
    } else {
        full = true;
    }
    portEXIT_CRITICAL(&s_ann_mux);
    if (full) dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"leave/join: queue full\"");
    return true;
}

static void v2_set_face(int f, int kind, uint64_t param)
{
    wasm_val_t a[3];
    a[0].kind = WASM_I32; a[0].of.i32 = f;
    a[1].kind = WASM_I32; a[1].of.i32 = kind;
    a[2].kind = WASM_I64; a[2].of.i64 = (int64_t)param;
    wasm_runtime_call_wasm_a(s_env, f_set_face, 0, NULL, 3, a);
}

/* Faces at the start of step `step`: closed ones get zero gradient, reopened ones the interface again */
static void member_faces_at(int nl, uint64_t step)
{
    for (int i = 0; i < nl; i++) {
        bool open = dyne_member_open(&s_mem[i], step);
        if (open == s_mem_open[i]) continue;
        int f = s_mem_face[i];
        if (open) v2_set_face(f, F2_BC_INTERFACE, s_c.face_param[f]);
        else v2_set_face(f, F2_BC_ZERO_GRAD, 0);
        s_mem_open[i] = open;
    }
}

/* Applies the queued commands. waiting: collecting the values of `step`; otherwise `step` has just been computed */
static void member_apply(v2link_t *links, int nl, uint64_t step, bool waiting)
{
    v2ann_t a[V2_ANN_MAX];
    int n;
    portENTER_CRITICAL(&s_ann_mux);
    n = s_ann_n;
    memcpy(a, s_ann, sizeof(v2ann_t) * (size_t)n);
    s_ann_n = 0;
    portEXIT_CRITICAL(&s_ann_mux);
    char js[192];
    for (int k = 0; k < n; k++) {
        int i = -1;
        for (int m = 0; m < nl; m++) if (links[m].id == a[k].iface) i = m;
        if (i < 0) {
            snprintf(js, sizeof(js), "\"err\":\"leave/join: no interface %u\"", (unsigned)a[k].iface);
            dyne_mqtt_pub_status(DYNE_ST_RUNNING, js);
            continue;
        }
        if (a[k].join) {
            if (a[k].step <= step) { /* both sides must open at the same step: refuse, the PC announces a new one */
                snprintf(js, sizeof(js), "\"err\":\"join_late\",\"iface\":%u,\"join_step\":%llu,\"step\":%llu",
                         (unsigned)a[k].iface, (unsigned long long)a[k].step, (unsigned long long)step);
                dyne_mqtt_pub_status(DYNE_ST_RUNNING, js);
                continue;
            }
            dyne_member_join(&s_mem[i], a[k].step);
            snprintf(js, sizeof(js), "\"joined\":{\"iface\":%u,\"step\":%llu}", (unsigned)a[k].iface,
                     (unsigned long long)a[k].step);
        } else {
            bool stop = false;
            uint64_t from = dyne_member_leave(&s_mem[i], waiting ? DYNE_MEMBER_WAITING : DYNE_MEMBER_COMPUTING, step,
                                              links[i].got, &stop);
            if (stop) { /* waiting for that face now: close it at once and stop waiting for it */
                v2_set_face(s_mem_face[i], F2_BC_ZERO_GRAD, 0);
                s_mem_open[i] = false;
                links[i].got = true;
            }
            snprintf(js, sizeof(js), "\"left\":{\"iface\":%u,\"step\":%llu}", (unsigned)a[k].iface,
                     (unsigned long long)from);
        }
        dyne_mqtt_pub_status(DYNE_ST_RUNNING, js);
        ESP_LOGW(TAG, "%s", js);
    }
}

static uint32_t crc_update(uint32_t c, const uint8_t *d, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) {
            uint32_t m = -(c & 1u);
            c = (c >> 1) ^ (0xEDB88320u & m);
        }
    }
    return c;
}

/* 状態 (dyne_get の全点、f64 のバイト列) の CRC32 と最小・最大。1次元の経路の
 * 「温度配列バイト列のCRC32」と同じ考え方 (シミュレータの同じ区画と比べる) */
static uint32_t state_crc(double *vmin, double *vmax)
{
    uint32_t n = call_u32(f_len), c = 0xFFFFFFFFu;
    *vmin = INFINITY; *vmax = -INFINITY;
    for (uint32_t k = 0; k < n; k++) {
        double u = get_k(k);
        uint8_t b[8];
        memcpy(b, &u, 8); /* ESP32 系はリトルエンディアン = シミュレータと同じ並び */
        c = crc_update(c, b, 8);
        if (u < *vmin) *vmin = u;
        if (u > *vmax) *vmax = u;
    }
    return ~c;
}

static void publish_summary(uint64_t step)
{
    double lo, hi;
    uint32_t crc = state_crc(&lo, &hi);
    char sub[32], json[200];
    snprintf(sub, sizeof(sub), "node/%d/field2d", g_cfg.idx);
    snprintf(json, sizeof(json),
             "{\"step\":%llu,\"nx\":%u,\"ny\":%u,\"ix0\":%u,\"iy0\":%u,\"crc32\":\"0x%08X\","
             "\"min\":%.17g,\"max\":%.17g}",
             (unsigned long long)step, (unsigned)s_c.nx, (unsigned)s_c.ny, (unsigned)s_c.ix0,
             (unsigned)s_c.iy0, (unsigned)crc, lo, hi);
    dyne_mqtt_pub(sub, json, 0, false, true);
}

static uint8_t *actor_buf(uint32_t app, uint32_t len)
{
    if (!wasm_runtime_validate_app_addr(s_inst, app, len)) return NULL;
    return (uint8_t *)wasm_runtime_addr_app_to_native(s_inst, app);
}

/* 受信した配送単位 (枠つきメッセージ列) を受信メールボックスへ渡す */
static int deliver(uint32_t app, uint32_t cap, const uint8_t *payload, size_t plen)
{
    if (plen + 4 > cap) return -1;
    uint8_t *p = actor_buf(app, (uint32_t)plen + 4);
    if (!p) return -1;
    memcpy(p, payload, plen);
    memset(p + plen, 0, 4); /* 終端印 */
    wasm_val_t a[2], r[1];
    a[0].kind = WASM_I32; a[0].of.i32 = (int32_t)app;
    a[1].kind = WASM_I32; a[1].of.i32 = (int32_t)(plen + 4);
    wasm_runtime_call_wasm_a(s_env, f_inbox, 1, r, 2, a);
    return r[0].of.i32;
}

/* 2026-11-26 (issue #167): 協調して動かしたときの記録 (mode.perf_cap > 0 のときだけ領域を取る) */
static dyne_perf_t s_perf;
static dyne_perf_rec_t *s_perf_mem;

static void send_slot(int sock, v2link_t *l, int si)
{
    sendto(sock, l->slot[si].buf, l->slot[si].len, 0, (struct sockaddr *)&l->peer, sizeof(l->peer));
}

/* 送って記録する。resend: 再送・重複への応答 */
static void send_slot_rec(int sock, v2link_t *l, int si, bool resend)
{
    send_slot(sock, l, si);
    if (s_perf.rec)
        dyne_perf_tx(&s_perf, l->id, (uint32_t)l->slot[si].step, dyne_time_at_local(esp_timer_get_time()),
                     l->slot[si].ulen, resend);
}

static void count_wait(int64_t us)
{
    for (int i = 0; i < 4; i++) st_wait[i] += us <= (int64_t)s_wait_ms[i] * 1000;
    st_wait[4]++;
}

static void perf_begin(void)
{
    if (s_perf_mem) { free(s_perf_mem); s_perf_mem = NULL; }
    dyne_perf_init(&s_perf, NULL, 0);
    if (s_c.perf_cap <= 0) return;
    size_t sz = (size_t)s_c.perf_cap * sizeof(dyne_perf_rec_t);
    s_perf_mem = heap_caps_malloc(sz, MALLOC_CAP_SPIRAM);
    if (!s_perf_mem) s_perf_mem = malloc(sz);
    if (!s_perf_mem) {
        ESP_LOGW(TAG, "perf: no memory for %d records; not recording", s_c.perf_cap);
        return;
    }
    dyne_perf_init(&s_perf, s_perf_mem, (uint32_t)s_c.perf_cap);
}

/* 実行の後: 貯めた記録を dyne/node/<idx>/perf へまとめて出し、領域を返す */
static void perf_publish(uint64_t steps)
{
    if (!s_perf.rec) return;
    enum { PERF_MSG_MAX = 1900 }; /* MQTT の送信の緩衝 (2048) に収める */
    char *buf = malloc(PERF_MSG_MAX);
    char sub[32];
    snprintf(sub, sizeof(sub), "node/%d/perf", g_cfg.idx);
    uint32_t i0 = 0, done = 0;
    while (buf && i0 < s_perf.n) {
        if (dyne_perf_batch(&s_perf, g_cfg.idx, (uint32_t)steps, i0, (uint32_t)s_c.perf_batch, buf, PERF_MSG_MAX, &done) < 0
            || done == 0)
            break;
        dyne_mqtt_pub(sub, buf, 1, false, false);
        i0 += done;
        if (s_c.perf_pace_ms > 0) vTaskDelay(pdMS_TO_TICKS((uint32_t)s_c.perf_pace_ms));
    }
    ESP_LOGI(TAG, "perf: published %u of %u records (%u dropped)", (unsigned)i0, (unsigned)s_perf.n,
             (unsigned)s_perf.dropped);
    free(buf);
    free(s_perf_mem);
    s_perf_mem = NULL;
    dyne_perf_init(&s_perf, NULL, 0);
}

/* 送信メールボックスを取り出し、界面ごとの配送単位にまとめて外箱に包んで送る。
 * 戻り値: NULL = 成功 / 誤りの説明 */
static const char *send_step(int sock, v2link_t *links, int nl, uint32_t app, uint32_t cap,
                             uint64_t step, uint32_t seq)
{
    wasm_val_t a[2], r[1];
    a[0].kind = WASM_I32; a[0].of.i32 = (int32_t)app;
    a[1].kind = WASM_I32; a[1].of.i32 = (int32_t)cap;
    wasm_runtime_call_wasm_a(s_env, f_outbox, 1, r, 2, a);
    uint32_t n = (uint32_t)r[0].of.i32;
    if (n > cap) return "outbox len";
    const uint8_t *ob = actor_buf(app, n ? n : 1);
    if (!ob) return "outbox addr";
    for (int i = 0; i < nl; i++) links[i].unit_len = 0;
    /* 2026-11-11: ヘッダの時刻印の欄 (t_us、オフセット16) が 0 (アクターが付けていない) の
     * メッセージに、送信メールボックスを読み出した時点 = この境界の値ができた時点の
     * 同期した時刻を付ける。未同期なら 0 のまま。受け手のアクターは t_us を計算に使わないので
     * 数値の結果は変わらない */
    int64_t stamp = dyne_time_now_us();
    size_t pos = 0;
    while (pos + 4 <= n) {
        uint32_t mlen = (uint32_t)ob[pos] | ((uint32_t)ob[pos + 1] << 8)
                      | ((uint32_t)ob[pos + 2] << 16) | ((uint32_t)ob[pos + 3] << 24);
        if (mlen == 0) break;
        if (mlen > n - pos - 4) return "outbox frame";
        uint8_t kind; uint32_t src; uint64_t mstep;
        if (dyne_v2_peek(ob + pos + 4, mlen, &kind, &src, &mstep) != 0) return "outbox msg";
        if (!dyne_v2_routed_by_iface(kind) || mstep != step) return "outbox kind/step";
        v2link_t *l = NULL;
        for (int i = 0; i < nl; i++) if (links[i].id == src) l = &links[i];
        if (!l) return "outbox iface";
        if (l->unit_len + 4 + mlen > DYNE_ENV_MAX_PAYLOAD) return "unit oversize";
        memcpy(l->unit + l->unit_len, ob + pos, 4 + mlen);
        if (stamp > 0 && mlen >= DYNE_V2_HDR_LEN) {
            uint8_t *t = l->unit + l->unit_len + 4 + 16;
            bool zero = true;
            for (int k = 0; k < 8; k++) zero &= t[k] == 0;
            if (zero)
                for (int k = 0; k < 8; k++) t[k] = (uint8_t)((uint64_t)stamp >> (8 * k));
        }
        l->unit_len += 4 + mlen;
        pos += 4 + mlen;
    }
    int64_t now = esp_timer_get_time();
    for (int i = 0; i < nl; i++) {
        v2link_t *l = &links[i];
        if (!s_mem_open[i]) { /* 2026-11-29 (issue #143): closed face, nothing to send or wait for */
            l->got = true;
            continue;
        }
        if (l->unit_len == 0) return "no message for iface";
        int si = (int)(step & 1);
        dyne_env_hdr_t h = { .sender = (uint32_t)dyne_node_id(), .seq = seq, .iface = l->id, .step = step };
        int dn = dyne_env_encode(l->slot[si].buf, sizeof(l->slot[si].buf), &h, l->unit, l->unit_len);
        if (dn < 0) return "envelope encode";
        l->slot[si].len = dn;
        l->slot[si].ulen = (uint32_t)l->unit_len;
        l->slot[si].step = step;
        l->slot[si].valid = true;
        l->got = false;
        dyne_sync_echo_reset(&l->echo); /* 2026-11-15: 応答の記録はステップごと (dyne-sim2d の start_step と同じ) */
        send_slot_rec(sock, l, si, false);
        st_sent++;
        l->last_send = now;
    }
    return NULL;
}

static double get_aux_k(uint32_t q, uint32_t k)
{
    wasm_val_t a[2] = { { .kind = WASM_I32, .of.i32 = (int32_t)q }, { .kind = WASM_I32, .of.i32 = (int32_t)k } };
    wasm_val_t r[1];
    wasm_runtime_call_wasm_a(s_env, f_get_aux, 1, r, 2, a);
    return r[0].of.f64;
}

/* 注入された形のアクターの設定から値を探す (無ければ def) */
static double actor_cfg_val(uint32_t key, double def)
{
    double v = def;
    for (int j = 0; j < s_c.n_cfg; j++)
        if (s_pairs[j].key == key) v = s_pairs[j].val; /* 後の注入が勝つ (アクターと同じ) */
    return v;
}

/* 2026-11-13: 形の区画のメッセージ (docs/2026-11-13-pc-pipeline-rl.md §5.2) を dyne/node/<idx>/shape へ */
static void publish_shape(uint64_t step)
{
    uint32_t n = call_u32(f_len);
    if (n != s_c.nx * s_c.ny) { st_shape_skip++; return; }
    size_t len = dyne_shape_msg_len((uint16_t)s_c.nx, (uint16_t)s_c.ny);
    uint8_t *buf = malloc(len); /* 縮小版で最大 52 + 12·1080 = 13KB。送ったらすぐ放す */
    if (!buf) { st_shape_skip++; return; }
    for (uint32_t k = 0; k < n; k++) {
        dyne_shape_put(buf, k, (float)get_k(k));
        dyne_shape_put(buf, n + k, (float)get_aux_k(SDF_AUX_D, k));
        dyne_shape_put(buf, 2 * n + k, (float)get_aux_k(SDF_AUX_W, k));
    }
    int64_t now = dyne_time_now_us();
    dyne_shape_hdr_t h = {
        .node = (uint16_t)g_cfg.idx, .step = (uint32_t)step, .t_us = now > 0 ? (uint64_t)now : 0,
        .ix0 = (uint16_t)s_c.ix0, .iy0 = (uint16_t)s_c.iy0, .nx = (uint16_t)s_c.nx, .ny = (uint16_t)s_c.ny,
        .gnx = (uint16_t)s_c.gnx, .gny = (uint16_t)s_c.gny, .h = (float)s_c.h,
        .x0 = (float)actor_cfg_val(SDF_CFG_ORIGIN_X, 0.0), .y0 = (float)actor_cfg_val(SDF_CFG_ORIGIN_Y, 0.0),
    };
    dyne_shape_finish(buf, &h, dyne_env_crc32);
    char sub[32];
    snprintf(sub, sizeof(sub), "node/%d/shape", g_cfg.idx);
    if (dyne_mqtt_pub_bin(sub, buf, (int)len, 0, V2_SHAPE_MAX_OUTBOX) == 0) st_shape_sent++;
    else st_shape_skip++;
    free(buf);
}

/* 2026-11-13: 融合の出力 (区間の番号 dyne_get(0) が変わったら) を dyne/node/<id>/imu_fused へ。
 * id は生の標本 (dyne/node/<id>/imu、dyne_imu.c) と同じ dyne_node_id() (PC の imu_log.py が両方をノードごとに並べる) */
static void publish_fused(uint64_t step, double *last_epoch)
{
    double e = get_k(0);
    if (e == *last_epoch || e < 0) return;
    *last_epoch = e;
    uint32_t n = call_u32(f_len);
    if (n > IMU_FUSED_MAX) n = IMU_FUSED_MAX;
    double v[IMU_FUSED_MAX];
    for (uint32_t k = 0; k < n; k++) v[k] = get_k(k);
    char js[IMU_FUSED_MAX * 26 + 48], sub[32];
    if (dyne_imu_fused_json(js, sizeof(js), step, v, (int)n) < 0) return;
    snprintf(sub, sizeof(sub), "node/%d/imu_fused", dyne_node_id());
    dyne_mqtt_pub(sub, js, 0, false, true);
    st_fused_sent++;
}

/* 2026-11-15: 再生の記録 (実行の設定の "replay":{"log":true} のときだけ。既定 off。GitHub issue #2、
 * docs/2026-11-15-hw-replay.md)。PC が記録して dyne-sim2d で同じ入力を再生し、ノードの報告した CRC とビット一致を
 * 確かめるため。menuconfig ではなく実行ごとに切り替える (同じファームで記録する・しないを選べる。コードは小さい)。
 *  - dyne/node/<id>/actor_setup: 実行の始めに1回。アクターへの dyne_cfg の全呼び出し (順に [キー, 値])・面・初期化の値
 *    {"idx":i,"id":id,"cfg":[[k,v],...],"faces":[[kind,param],...],"init":{"nx":..,"ny":..,"ix0":..,"iy0":..,
 *     "h":..,"alpha":..,"dt":..},"trunc":false}  (値は %.17g = f64 を正確に戻せる桁。faces は面 W, E, S, N の順)
 *  - dyne/node/<id>/imu_fed: dyne_imu_push に渡した標本 (戻り値によらず全て)。ステップごと (多ければ分ける)
 *    {"step":s,"i0":そのステップの中での最初の標本の番号,"s":[[t_us,ax,ay,az,gx,gy,gz],...]}
 *  - dyne/node/<id>/range_fed: 受信メールボックスへ渡した測距フレーム (dyne_range.c の dyne_range_publish_fed)
 * どれも QoS 1 で送る (MQTT の取りこぼしで偽の FAIL にしないため)。他の発行 (field2d・rt・shape・imu_fused) は QoS 0 のまま。
 * MQTT のアウトボックスが V2_RL_MAX_OUTBOX を超えていたら送らずに数え (done の replay_skip)、PC は記録を
 * 不完全として扱う (scripts/hw_replay.py)。実行は止めない */
#define RL_SETUP_SZ 4096
#define RL_IMU_SZ   1536
#define V2_RL_MAX_OUTBOX 32768
static char *s_rl_setup, *s_rl_imu;
static int s_rl_setup_n, s_rl_ncfg, s_rl_imu_n;
static bool s_rl_trunc;
static uint32_t s_rl_imu_cnt, s_rl_imu_i0;
static uint64_t st_rl_skip; /* 送らなかった再生の記録の数 */

static void rl_pub(const char *kind, const char *json)
{
    char sub[40];
    snprintf(sub, sizeof(sub), "node/%d/%s", dyne_node_id(), kind);
    if (dyne_mqtt_pub_bin(sub, json, (int)strlen(json), 1, V2_RL_MAX_OUTBOX) != 0) st_rl_skip++;
}

static void rl_put(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void rl_put(const char *fmt, ...)
{
    if (!s_rl_setup || s_rl_trunc) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(s_rl_setup + s_rl_setup_n, RL_SETUP_SZ - s_rl_setup_n, fmt, ap);
    va_end(ap);
    if (n < 0 || s_rl_setup_n + n >= RL_SETUP_SZ - 32) s_rl_trunc = true; /* 末尾の閉じ括弧の余地を残す */
    else s_rl_setup_n += n;
}

static void rl_setup_begin(void)
{
    free(s_rl_setup);
    s_rl_setup = NULL;
    st_rl_skip = 0;
    if (!s_c.replay_log) return;
    s_rl_setup = malloc(RL_SETUP_SZ);
    if (!s_rl_setup) { st_rl_skip++; return; }
    s_rl_setup_n = s_rl_ncfg = 0;
    s_rl_trunc = false;
    rl_put("{\"idx\":%d,\"id\":%d,\"cfg\":[", g_cfg.idx, dyne_node_id());
}

static void rl_cfg(uint32_t key, double val)
{
    rl_put("%s[%u,%.17g]", s_rl_ncfg++ ? "," : "", (unsigned)key, val);
}

static void rl_setup_end(bool publish)
{
    if (!s_rl_setup) return;
    if (publish) {
        rl_put("],\"faces\":[");
        for (int f = 0; f < s_faces; f++)
            rl_put("%s[%d,%llu]", f ? "," : "", s_c.face_kind[f], (unsigned long long)s_c.face_param[f]);
        rl_put("],\"init\":{\"nx\":%u,\"ny\":%u,\"ix0\":%u,\"iy0\":%u,\"h\":%.17g,\"alpha\":%.17g,\"dt\":%.17g}",
               (unsigned)s_c.nx, (unsigned)s_c.ny, (unsigned)s_c.ix0, (unsigned)s_c.iy0, s_c.h, s_c.alpha, s_c.dt);
        if (s_rl_trunc) /* 入りきらなかった: 再生に使えないことだけを伝える */
            s_rl_setup_n = snprintf(s_rl_setup, RL_SETUP_SZ, "{\"idx\":%d,\"id\":%d,\"trunc\":true}", g_cfg.idx,
                                    dyne_node_id());
        else
            snprintf(s_rl_setup + s_rl_setup_n, RL_SETUP_SZ - s_rl_setup_n, ",\"trunc\":false}");
        rl_pub("actor_setup", s_rl_setup);
    }
    free(s_rl_setup);
    s_rl_setup = NULL;
}

static void rl_imu_flush(void)
{
    if (!s_rl_imu || s_rl_imu_n == 0) return;
    snprintf(s_rl_imu + s_rl_imu_n, RL_IMU_SZ - s_rl_imu_n, "]}");
    rl_pub("imu_fed", s_rl_imu);
    s_rl_imu_n = 0;
    s_rl_imu_i0 = s_rl_imu_cnt;
}

static void rl_imu_add(uint64_t step, const dyne_imu_sample_t *s)
{
    if (!s_rl_imu) return;
    if (s_rl_imu_n == 0)
        s_rl_imu_n = snprintf(s_rl_imu, RL_IMU_SZ, "{\"step\":%llu,\"i0\":%u,\"s\":[", (unsigned long long)step,
                              (unsigned)s_rl_imu_i0);
    else
        s_rl_imu[s_rl_imu_n++] = ',';
    s_rl_imu_n += snprintf(s_rl_imu + s_rl_imu_n, RL_IMU_SZ - s_rl_imu_n,
                           "[%lld,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g]", (long long)s->t_sync_us, s->a[0], s->a[1],
                           s->a[2], s->g[0], s->g[1], s->g[2]);
    s_rl_imu_cnt++;
    if (s_rl_imu_n > RL_IMU_SZ - 200) rl_imu_flush(); /* 1標本は最大約 180 文字 */
}

static void cfg_call(uint32_t key, double val)
{
    wasm_val_t a[2];
    a[0].kind = WASM_I32; a[0].of.i32 = (int32_t)key;
    a[1].kind = WASM_F64; a[1].of.f64 = val;
    wasm_runtime_call_wasm_a(s_env, f_cfg, 0, NULL, 2, a);
    rl_cfg(key, val);
}

/* 2026-11-13: 測距の最新のフレームを RANGE_FRAME として受信メールボックスへ */
static void feed_range(uint32_t app, uint32_t cap, uint64_t step, uint32_t *last_seq)
{
    dyne_range_frame_t f;
    uint32_t skipped = 0;
    if (!dyne_range_take(&f, last_seq, &skipped)) return;
    st_rf_skip += skipped;
    uint8_t buf[4 + 24 + 8 + DYNE_RANGE_ZONE_LEN * DYNE_RANGE_MAX_ZONES];
    uint64_t t_us = f.t_sync_us > 0 ? (uint64_t)f.t_sync_us : 0;
    int n = dyne_range_frame_build(buf, sizeof(buf), f.sensor_id, step, t_us, f.d_mm, f.st, f.count, f.cols);
    if (n < 0) { st_rf_rej++; return; }
    if (deliver(app, cap, buf, (size_t)n) != F2_INBOX_OK) st_rf_rej++;
    else st_rf_fed++;
    /* 2026-11-15: 再生の記録 (replay.log のときだけ。QoS 1) */
    if (s_c.replay_log && dyne_range_publish_fed(&f, step, V2_RL_MAX_OUTBOX) != 0) st_rl_skip++;
}

/* 2026-11-13: IMU の標本を dyne_imu_push で入れる (アクターが示した時刻までは待つ) */
static void feed_imu(uint64_t *rd, uint64_t step)
{
    if (f_imu_need) {
        wasm_val_t r[1];
        wasm_runtime_call_wasm_a(s_env, f_imu_need, 1, r, 0, NULL);
        int64_t need = r[0].of.i64;
        if (need > 0) {
            int64_t until = esp_timer_get_time() + (int64_t)V2_IMU_WAIT_MS * 1000;
            while (dyne_imu_newest_t() < need) {
                if (esp_timer_get_time() > until) { st_imu_wait_to++; break; }
                vTaskDelay(pdMS_TO_TICKS(5) > 0 ? pdMS_TO_TICKS(5) : 1);
            }
        }
    }
    dyne_imu_sample_t s[V2_IMU_BATCH]; /* 約1.8KB。BSP は 32KB のスタックの node_task で動く */
    for (;;) {
        uint64_t lost = 0;
        int n = dyne_imu_take(s, V2_IMU_BATCH, rd, &lost);
        st_imu_lost += lost;
        for (int i = 0; i < n; i++) {
            wasm_val_t a[7], r[1];
            a[0].kind = WASM_I64; a[0].of.i64 = s[i].t_sync_us;
            for (int k = 0; k < 3; k++) {
                a[1 + k].kind = WASM_F64; a[1 + k].of.f64 = s[i].a[k];
                a[4 + k].kind = WASM_F64; a[4 + k].of.f64 = s[i].g[k];
            }
            wasm_runtime_call_wasm_a(s_env, f_imu_push, 1, r, 7, a);
            rl_imu_add(step, &s[i]); /* 2026-11-15: 再生の記録 (replay.log のときだけ領域がある) */
            int rc = r[0].of.i32;
            if (rc == 0) st_imu_pushed++;
            else if (rc == 1) st_imu_late++;
            else if (rc == 2) st_imu_early++;
        }
        if (n < V2_IMU_BATCH) break;
    }
    rl_imu_flush(); /* そのステップの分を送る (次のステップの番号と混ぜない) */
    s_rl_imu_cnt = s_rl_imu_i0 = 0;
}

/* 2026-11-15 (issue #29): 1つのステップの待ちが mode.stall_ms を超えた: 待っているステップ・足りない界面・計数を
 * status (state は running のまま) に出す。実行は止めない (止めるのは PC の stop か、ユーザーの判断) */
static void publish_stall(uint64_t step, const v2link_t *links, int nl, int64_t waited_us)
{
    char miss[11 * V2_MAX_IFACES + 3], st[400]; /* a number has up to 10 digits and a comma */
    size_t mn = dyne_buf_add(miss, sizeof(miss), 0, "[");
    for (int i = 0, c = 0; i < nl; i++)
        if (!links[i].got) mn = dyne_buf_add(miss, sizeof(miss), mn, "%s%u", c++ ? "," : "", (unsigned)links[i].id);
    dyne_buf_add(miss, sizeof(miss), mn, "]");
    snprintf(st, sizeof(st),
             "\"stall\":true,\"step\":%llu,\"wait_ms\":%lld,\"missing\":%s,\"sent\":%llu,\"resend\":%llu,"
             "\"replay\":%llu,\"echo\":%llu,\"bad_env\":%llu",
             (unsigned long long)step, (long long)(waited_us / 1000), miss, (unsigned long long)st_sent,
             (unsigned long long)st_resend, (unsigned long long)st_replay, (unsigned long long)st_echo,
             (unsigned long long)st_bad_env);
    dyne_mqtt_pub_status(DYNE_ST_RUNNING, st);
    ESP_LOGW(TAG, "stall: step %llu waited %lld ms, missing ifaces %s", (unsigned long long)step,
             (long long)(waited_us / 1000), miss);
    st_stall++;
}

static char s_step_err[64]; /* 2027-01-01 (issue #573) */

/* ---- 2027-01-01 (issue #608): new input at every use of a small model. The sensor code and the datagrams fill s_in
 * (under the lock); the run loop takes all of it at the start of a use ---- */
static portMUX_TYPE s_in_mux = portMUX_INITIALIZER_UNLOCKED;
static dyne_input_t s_in;
static bool s_in_on;
static struct {
    double *store, *now;       /* the store's values, and those of the use that runs */
    int64_t *t_us;
    uint32_t n;
    int sock;
    dyne_input_age_t age;
    int32_t worst_ms;          /* the oldest value any use took */
    uint64_t msgs, refused, log_skip;
} s_live = { .sock = -1 };

int dyne_input_put(uint32_t first, uint32_t places, uint32_t per_place, const double *values, int64_t t_us)
{
    int rc = DYNE_INPUT_REFUSED;
    int64_t now = esp_timer_get_time();
    portENTER_CRITICAL(&s_in_mux);
    if (s_in_on) rc = dyne_input_store(&s_in, first, places, per_place, values, t_us, now);
    portEXIT_CRITICAL(&s_in_mux);
    return rc;
}

bool dyne_input_wanted(uint32_t *places, uint32_t *per_place)
{
    portENTER_CRITICAL(&s_in_mux);
    bool on = s_in_on;
    if (on) { *places = s_in.places; *per_place = s_in.per_place; }
    portEXIT_CRITICAL(&s_in_mux);
    return on;
}

bool dyne_input_board(uint32_t part, uint32_t *ip, uint16_t *port)
{
    if (!s_cp || part >= s_c.n_boards) return false;
    *ip = s_c.boards[part].sin_addr.s_addr;
    *port = ntohs(s_c.boards[part].sin_port);
    return true;
}

static void live_end(void)
{
    portENTER_CRITICAL(&s_in_mux);
    s_in_on = false;
    portEXIT_CRITICAL(&s_in_mux);
    if (s_live.sock >= 0) close(s_live.sock);
    free(s_live.store);
    free(s_live.now);
    free(s_live.t_us);
    memset(&s_live, 0, sizeof(s_live));
    s_live.sock = -1;
}

/* After dyne_init2d, when dyne_get gives the input of the part's file. NULL = ready; live_end either way */
static const char *live_begin(void)
{
    memset(&s_live, 0, sizeof(s_live));
    s_live.sock = -1;
    uint32_t n = call_u32(f_input_len), places = s_c.part.n_units;
    /* (by the clock dyne_get is no input, and a place has 0 until its first value) */
    if (n == 0 || n % places != 0 || (n != call_u32(f_len) && s_c.clock_ms == 0)) return "the model takes no new input";
    s_live.n = n;
    s_live.store = malloc(n * sizeof(double));
    s_live.now = malloc(n * sizeof(double));
    s_live.t_us = malloc(places * sizeof(int64_t));
    if (!s_live.store || !s_live.now || !s_live.t_us) return "no memory for the input";
    for (uint32_t k = 0; k < n; k++) s_live.store[k] = s_c.clock_ms > 0 ? 0.0 : get_k(k);
    struct sockaddr_in me = { 0 };
    me.sin_family = AF_INET;
    me.sin_addr.s_addr = htonl(INADDR_ANY);
    me.sin_port = htons(V2_INPUT_PORT);
    s_live.sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (s_live.sock < 0 || bind(s_live.sock, (struct sockaddr *)&me, sizeof(me)) != 0) return "the input's port is in use";
    portENTER_CRITICAL(&s_in_mux);
    dyne_input_init(&s_in, s_live.store, s_live.t_us, places, n / places);
    s_in_on = true;
    portEXIT_CRITICAL(&s_in_mux);
    return NULL;
}

/* Takes every datagram that has come, without waiting. Called often: lwIP keeps only a few */
static void live_receive(uint8_t *rb)
{
    for (;;) {
        int rn = recvfrom(s_live.sock, rb, DYNE_ENV_MAX_DATAGRAM + 1, MSG_DONTWAIT, NULL, NULL);
        if (rn <= 0) return;
        dyne_env_hdr_t h;
        const uint8_t *pl, *at;
        size_t pn;
        uint32_t first, places, per;
        int64_t t;
        double v[DYNE_ENV_MAX_PAYLOAD / 8];
        if (dyne_env_decode(rb, (size_t)rn, &h, &pl, &pn) != 0
            || !dyne_input_message(pl, pn, &first, &places, &per, &t, &at)) { s_live.refused++; continue; }
        memcpy(v, at, (size_t)places * per * 8);
        int64_t now = esp_timer_get_time(), common = dyne_time_at_local(now);
        if (dyne_input_put(first, places, per, v, t > 0 && common > 0 ? now - (common - t) : now) < 0) s_live.refused++;
        else s_live.msgs++;
    }
}

/* The input of the use that starts now. NULL = given */
static const char *live_use(uint8_t *rb)
{
    live_receive(rb);
    portENTER_CRITICAL(&s_in_mux);
    memcpy(s_live.now, s_live.store, s_live.n * sizeof(double));
    s_live.age = dyne_input_age(&s_in, esp_timer_get_time());
    portEXIT_CRITICAL(&s_in_mux);
    if (s_live.age.oldest_ms > s_live.worst_ms) s_live.worst_ms = s_live.age.oldest_ms;
    for (uint32_t k = 0; k < s_live.n; k++) {
        wasm_val_t a[2], r[1];
        a[0].kind = WASM_I32; a[0].of.i32 = (int32_t)k;
        a[1].kind = WASM_F64; a[1].of.f64 = s_live.now[k];
        if (!wasm_runtime_call_wasm_a(s_env, f_input, 1, r, 2, a) || r[0].of.i32 != 0) return "the solver refused its input";
    }
    return NULL;
}

/* After the last call of a use: its record */
static void live_record(uint64_t use)
{
    uint32_t n = call_u32(f_len);
    size_t cap = dyne_input_record_cap(s_live.n, n);
    double *v = malloc(n * sizeof(double));
    char *js = malloc(cap), sub[32];
    int len = -1;
    if (v && js) {
        for (uint32_t k = 0; k < n; k++) v[k] = get_k(k);
        len = dyne_input_record(js, cap, use, s_c.part.part, &s_live.age, s_live.now, s_live.n, v, n);
    }
    snprintf(sub, sizeof(sub), "node/%d/use", g_cfg.idx);
    if (len < 0 || dyne_mqtt_pub_bin(sub, js, len, 1, V2_USE_MAX_OUTBOX) != 0) s_live.log_skip++;
    free(v);
    free(js);
}

/* ---- 2027-01-01 (issue #656): steps by the clock ----
 *
 * Step k begins at t0 + k * period in the synchronised time, on every board by itself. A board sends each message once and
 * never waits for a neighbour longer than wait_ms; the solver gets every message when it comes and computes with the newest
 * it has. A board that is late leaves steps out, and one that was switched off comes back with the step the clock says.
 * With "log" it publishes after every step the messages it gave the solver, in their order, and the checksum of the values: a
 * computer can compute the step again from that (crates/dyne-split/src/motion.rs). */
#define V2_CLOCK_LOG 768
static struct {
    uint64_t steps, skipped, late_us_max, busy_us_max, log_skip;
    char log[V2_CLOCK_LOG];
    int n;
    bool full;
} s_ck;

static void clock_put(const char *fmt, uint32_t a, uint32_t b)
{
    if (!s_c.clock_log) return;
    int k = snprintf(s_ck.log + s_ck.n, sizeof(s_ck.log) - s_ck.n, fmt, (unsigned)a, (unsigned)b);
    if (k < 0 || k >= (int)sizeof(s_ck.log) - s_ck.n) { s_ck.log[s_ck.n] = 0; s_ck.full = true; } else s_ck.n += k;
}

/* Gives the solver the messages that come until `until` (synchronised time, us), or until every neighbour that was heard of in the
 * last second has sent call `want` or a later one. NULL = good */
static const char *clock_receive(int sock, v2link_t *links, int nl, uint32_t app, uint32_t cap, uint8_t *rb, int64_t until,
                                 uint64_t want)
{
    for (;;) {
        int64_t now = dyne_time_now_us();
        bool all = want > 0;
        for (int i = 0; i < nl; i++) all &= links[i].slot[0].step >= want || esp_timer_get_time() - links[i].last_send > 1000000;
        bool more = now < until && !all && !g_stop_req;
        /* (what has come already is taken in any case) */
        struct timeval tv = { .tv_sec = 0, .tv_usec = until - now > 5000 ? 5000 : until - now > 1000 ? (int)(until - now) : 1000 };
        if (more) setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        int rn = recvfrom(sock, rb, DYNE_ENV_MAX_DATAGRAM + 1, more ? 0 : MSG_DONTWAIT, NULL, NULL);
        if (s_c.live) live_receive(rb + DYNE_ENV_MAX_DATAGRAM + 1);
        if (rn <= 0) { if (more) continue; return NULL; }
        if (s_c.test_drop > 0.0 && esp_random() / 4294967296.0 < s_c.test_drop) { st_test_drop++; continue; }
        dyne_env_hdr_t h;
        const uint8_t *pl;
        size_t pn;
        if (dyne_env_decode(rb, (size_t)rn, &h, &pl, &pn) != 0) { st_bad_env++; continue; }
        v2link_t *l = NULL;
        for (int i = 0; i < nl; i++) if (links[i].id == h.iface) l = &links[i];
        if (!l) continue;
        int rc = deliver(app, cap, pl, pn);
        if (rc < 0) return "a message could not be read";
        if (rc != F2_INBOX_OK) { st_rejected++; continue; }
        if (h.step > l->slot[0].step) l->slot[0].step = h.step;
        l->last_send = esp_timer_get_time(); /* here: when this neighbour was last heard of */
        clock_put(s_ck.log[s_ck.n - 1] == '[' ? "[%u,%u]" : ",[%u,%u]", h.iface, (uint32_t)h.step);
    }
}

/* Sends call `call`'s messages, once. NULL = good */
static const char *clock_send(int sock, v2link_t *links, int nl, uint32_t app, uint32_t cap, uint64_t call, uint32_t seq)
{
    /* (send_step notes when it sent and in which slot, for sending again; here both say what came) */
    uint64_t newest[V2_MAX_IFACES];
    int64_t heard[V2_MAX_IFACES];
    for (int i = 0; i < nl; i++) { newest[i] = links[i].slot[0].step; heard[i] = links[i].last_send; }
    const char *fail = send_step(sock, links, nl, app, cap, call, seq);
    for (int i = 0; i < nl; i++) { links[i].slot[0].step = newest[i]; links[i].last_send = heard[i]; }
    return fail;
}

static const char *run_by_clock(int sock, v2link_t *links, int nl, uint32_t app, uint32_t cap, uint8_t *rb, bool *aborted)
{
    const int64_t period = (int64_t)s_c.clock_ms * 1000;
    const uint32_t calls = s_c.part.substeps, steps = s_c.steps / calls;
    char sub[32], json[V2_CLOCK_LOG + 128];
    const char *fail = NULL;
    memset(&s_ck, 0, sizeof(s_ck));
    if (!dyne_time_synced()) return "steps by the clock need the synchronised time";
    wasm_val_t a[1], r[1];
    if (!wasm_runtime_call_wasm_a(s_env, f_by_clock, 1, r, 0, NULL) || r[0].of.i32 != 0) return "the solver refuses steps by the clock";
    int64_t now = dyne_time_now_us();
    int64_t step = now <= s_c.clock_t0 ? 0 : (now - s_c.clock_t0 + period - 1) / period;
    double w_busy = 0, w_comp = 0, w_max = 0;
    uint32_t w_n = 0, seq = 0;
    for (int i = 0; i < nl; i++) { links[i].slot[0].step = 0; links[i].last_send = esp_timer_get_time(); }
    for (bool first = true; step < steps; first = false) {
        int64_t at = s_c.clock_t0 + step * period;
        s_ck.n = 0;
        s_ck.full = false;
        s_ck.log[0] = 0;
        clock_put("{\"step\":%u,\"first\":%u,\"took\":[[", (uint32_t)step, first);
        if ((fail = clock_receive(sock, links, nl, app, cap, rb, at, 0)) != NULL) break;
        if (g_stop_req) { *aborted = true; break; }
        int64_t begun = dyne_time_now_us(), compute = 0;
        if (begun - at > (int64_t)s_ck.late_us_max) s_ck.late_us_max = (uint64_t)(begun - at);
        a[0].kind = WASM_I64; a[0].of.i64 = step * calls;
        if (!wasm_runtime_call_wasm_a(s_env, f_set_step, 1, r, 1, a) || r[0].of.i32 != 0) { fail = "the solver refused its step"; break; }
        if (s_c.live && (fail = live_use(rb)) != NULL) break;
        for (uint32_t c = 0; c < calls && !fail; c++) {
            uint64_t call = (uint64_t)step * calls + c;
            if ((fail = clock_send(sock, links, nl, app, cap, call, ++seq)) != NULL) break;
            clock_put("],[", 0, 0);
            if ((fail = clock_receive(sock, links, nl, app, cap, rb, dyne_time_now_us() + s_c.clock_wait_ms * 1000, call)) != NULL) break;
            int64_t t0 = esp_timer_get_time();
            if (!wasm_runtime_call_wasm_a(s_env, f_step, 1, r, 0, NULL) || r[0].of.i32 != F2_STEP_OK) fail = "dyne_step";
            compute += esp_timer_get_time() - t0;
        }
        if (fail) break;
        int64_t busy = dyne_time_now_us() - begun;
        if (busy > (int64_t)s_ck.busy_us_max) s_ck.busy_us_max = (uint64_t)busy;
        s_ck.steps++;
        s_step_now = (uint64_t)step;
        if (s_ck.full) s_ck.log_skip++;
        if (s_c.clock_log && !s_ck.full) {
            double lo, hi;
            snprintf(json, sizeof(json), "%s]],\"crc32\":\"0x%08X\"}", s_ck.log, (unsigned)state_crc(&lo, &hi));
            snprintf(sub, sizeof(sub), "node/%d/step", g_cfg.idx);
            if (dyne_mqtt_pub_bin(sub, json, (int)strlen(json), 1, V2_USE_MAX_OUTBOX) != 0) s_ck.log_skip++;
        }
        w_busy += busy / 1000.0;
        w_comp += compute / 1000.0;
        if (compute / 1000.0 > w_max) w_max = compute / 1000.0;
        if (++w_n * calls >= (uint32_t)(s_c.rt_every > 0 ? s_c.rt_every : 100)) {
            snprintf(sub, sizeof(sub), "node/%d/rt", g_cfg.idx);
            snprintf(json, sizeof(json), "{\"step\":%u,\"window\":%u,\"step_ms\":{\"mean\":%.3f},\"compute_ms\":{\"mean\":%.3f,\"max\":%.3f},\"wire\":2}",
                     (unsigned)step, (unsigned)w_n, w_busy / w_n, w_comp / w_n, w_max);
            dyne_mqtt_pub(sub, json, 0, false, true);
            w_busy = w_comp = w_max = 0;
            w_n = 0;
        }
        /* the next step whose time has not passed yet */
        int64_t next = (dyne_time_now_us() - s_c.clock_t0 + period - 1) / period;
        if (next > step + 1) { s_ck.skipped += (uint64_t)(next - step - 1); step = next; } else step++;
    }
    return fail;
}

void dyne_v2_run_bsp(void)
{
    char sub[32], json[256];
    const char *fail = NULL;
    int nl = s_c.n_ifaces;
    v2link_t *links = calloc(nl > 0 ? nl : 1, sizeof(v2link_t)); /* 実行中だけ確保 */
    uint8_t *rb = malloc((s_c.clock_ms > 0 ? 2 : 1) * (DYNE_ENV_MAX_DATAGRAM + 1)); /* (by the clock the input has a half of its own) */
    if (!links || !rb) {
        free(links); free(rb);
        dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"v2 alloc\"");
        return;
    }
    for (int i = 0; i < nl; i++) {
        links[i].id = s_c.ifaces[i].id;
        links[i].peer = s_c.ifaces[i].peer;
    }
    /* 2026-11-29 (issue #143): every face open; the face index of each link; the step this run starts at */
    for (int i = 0; i < nl && i < V2_MAX_IFACES; i++) {
        dyne_member_face_init(&s_mem[i]);
        s_mem_open[i] = true;
        s_mem_face[i] = 0;
        for (int f = 0; f < s_faces; f++)
            if (s_c.face_kind[f] == F2_BC_INTERFACE && (uint32_t)s_c.face_param[f] == links[i].id) s_mem_face[i] = f;
    }
    portENTER_CRITICAL(&s_ann_mux);
    s_ann_n = 0;
    portEXIT_CRITICAL(&s_ann_mux);
    uint64_t first = s_join_self == DYNE_MEMBER_NEVER ? 0 : s_join_self;
    s_join_self = DYNE_MEMBER_NEVER;
    if (first > 0 && (!f_set_step || s_c.feed_imu)) {
        dyne_mqtt_pub_status(DYNE_ST_ERR, f_set_step ? "\"err\":\"join: not with an IMU run\""
                                                     : "\"err\":\"join: the actor has no dyne_set_step\"");
        free(links); free(rb);
        return;
    }

    /* アクター初期化 (dyne_cfg → 面の設定 → dyne_init2d。dyne-sim2d と同じ順序) */
    rl_setup_begin(); /* 2026-11-15: 再生の記録 (replay.log のときだけ) */
    /* 2026-11-15: 同じ呼び出しを cfg_call に寄せた (再生の記録に載せるため。呼び出しの中身は同じ) */
    for (int j = 0; j < s_c.n_cfg; j++) cfg_call(s_pairs[j].key, s_pairs[j].val);
    if (s_c.from_part) { /* 2027-01-01 (issue #573) */
        /* the file may lie in flash, and flash can be written between two runs */
        if (dyne_env_crc32(s_part_text, s_part_len) != s_part_crc) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"the part changed in flash since the start: reboot\"");
            rl_setup_end(false);
            free(links); free(rb);
            return;
        }
        cfg_call(DYNE_PART_CFG_CLEAR, 0.0); /* the lists of a run before this one */
        const uint8_t *at = s_c.part.cfg;
        uint32_t key;
        double val;
        while (dyne_part_next(&s_c.part, &at, &key, &val)) cfg_call(key, val);
    }
    /* 2026-11-13: IMU の融合の実行: 開始の時刻 t0 と、わざとずらす設定 (PC の設定の後に注入して上書き) */
    s_imu_t0_run = 0;
    s_imu_late_start_ms = 0;
    if (s_c.feed_imu) {
        if (!dyne_time_synced()) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"imu run needs time sync (not synced yet)\"");
            rl_setup_end(false);
            free(links); free(rb);
            return;
        }
        int64_t t0 = s_c.imu_t0_given ? s_c.imu_t0
                   : dyne_imu_auto_t0(dyne_time_now_us(), (int64_t)s_c.imu_start_delay_ms * 1000,
                                      (int64_t)s_c.imu_grid_ms * 1000);
        s_imu_t0_run = t0;
        cfg_call(IMU_CFG_T0_US, (double)t0);
        if (s_c.imu_time_mode >= 0) cfg_call(IMU_CFG_TIME_MODE, s_c.imu_time_mode);
        if (s_c.imu_off_given) cfg_call(IMU_CFG_TS_OFFSET_US, s_c.imu_off_us);
        char st[160];
        snprintf(st, sizeof(st), "\"imu_t0_us\":%lld,\"imu_time_mode\":%d,\"imu_offset_us\":%.0f,\"step_period_ms\":%d",
                 (long long)t0, s_c.imu_time_mode, s_c.imu_off_given ? s_c.imu_off_us : 0.0, s_c.step_period_ms);
        dyne_mqtt_pub_status(DYNE_ST_RUNNING, st);
        ESP_LOGI(TAG, "imu run: t0=%lld offset=%.0f mode=%d", (long long)t0, s_c.imu_off_us, s_c.imu_time_mode);
    }
    /* 2026-11-13: 測距のセンサの一覧 (dyne-sim2d と同じく、PC の設定の後に注入する) */
    if (s_c.feed_range) {
        int zr = dyne_range_actor_zone_row();
        if (zr >= 0) cfg_call(SDF_CFG_ZONE_ROW, zr);
        uint32_t id[16];
        double sx[16], sy[16], syaw[16];
        int ns = dyne_range_sensors(id, sx, sy, syaw, 16);
        for (int k = 0; k < ns; k++) {
            cfg_call(SDF_CFG_SENSOR_SEL, id[k]);
            cfg_call(SDF_CFG_SENSOR_X, sx[k]);
            cfg_call(SDF_CFG_SENSOR_Y, sy[k]);
            cfg_call(SDF_CFG_SENSOR_YAW, syaw[k]);
            ESP_LOGI(TAG, "sensor id=%u at (%.3f, %.3f) yaw=%.4f rad", (unsigned)id[k], sx[k], sy[k], syaw[k]);
        }
    }
    for (int f = 0; f < s_faces; f++) {
        wasm_val_t a[3];
        a[0].kind = WASM_I32; a[0].of.i32 = f;
        a[1].kind = WASM_I32; a[1].of.i32 = s_c.face_kind[f];
        a[2].kind = WASM_I64; a[2].of.i64 = (int64_t)s_c.face_param[f];
        wasm_runtime_call_wasm_a(s_env, f_set_face, 0, NULL, 3, a);
    }
    {
        wasm_val_t a[7], r[1];
        a[0].kind = WASM_I32; a[0].of.i32 = (int32_t)s_c.nx;
        a[1].kind = WASM_I32; a[1].of.i32 = (int32_t)s_c.ny;
        a[2].kind = WASM_I32; a[2].of.i32 = (int32_t)s_c.ix0;
        a[3].kind = WASM_I32; a[3].of.i32 = (int32_t)s_c.iy0;
        a[4].kind = WASM_F64; a[4].of.f64 = s_c.h;
        a[5].kind = WASM_F64; a[5].of.f64 = s_c.alpha;
        a[6].kind = WASM_F64; a[6].of.f64 = s_c.dt;
        if (!wasm_runtime_call_wasm_a(s_env, f_init2d, 1, r, 7, a) || r[0].of.i32 != 0) {
            snprintf(json, sizeof(json), "\"err\":\"dyne_init2d failed rc=%d\"", (int)r[0].of.i32);
            rl_setup_end(false);
            dyne_mqtt_pub_status(DYNE_ST_ERR, json);
            free(links); free(rb);
            return;
        }
    }
    rl_setup_end(true); /* 2026-11-15: dyne/node/<id>/actor_setup (replay.log のときだけ) */
    if (first > 0) { /* 2026-11-29 (issue #143): this device rejoins as a new device at step `first` */
        wasm_val_t a[1], r[1];
        a[0].kind = WASM_I64; a[0].of.i64 = (int64_t)first;
        if (!wasm_runtime_call_wasm_a(s_env, f_set_step, 1, r, 1, a) || r[0].of.i32 != 0) {
            dyne_mqtt_pub_status(DYNE_ST_ERR, "\"err\":\"dyne_set_step failed\"");
            free(links); free(rb);
            return;
        }
        snprintf(json, sizeof(json), "\"rejoined\":{\"step\":%llu}", (unsigned long long)first);
        dyne_mqtt_pub_status(DYNE_ST_RUNNING, json);
    }
    if (s_c.replay_log && s_c.feed_imu && !s_rl_imu) { /* 実行の間だけ */
        s_rl_imu = malloc(RL_IMU_SZ);
        if (!s_rl_imu) st_rl_skip++; /* 記録できない (PC は imu_fed の数の食い違いでも気づく) */
    }
    s_rl_imu_n = 0;
    s_rl_imu_cnt = s_rl_imu_i0 = 0;
    uint32_t app = call_u32(f_msg_buf), cap = call_u32(f_msg_cap);

    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    struct sockaddr_in me = { 0 };
    me.sin_family = AF_INET;
    me.sin_addr.s_addr = htonl(INADDR_ANY);
    me.sin_port = htons(CONFIG_DYNE_UDP_PORT);
    bind(sock, (struct sockaddr *)&me, sizeof(me));
    struct timeval tv = { .tv_sec = 0, .tv_usec = V2_RECV_SLICE_MS * 1000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    st_sent = st_resend = st_replay = st_bad_env = st_rejected = st_missing = 0;
    st_echo = st_stall = st_test_drop = 0;
    memset(st_wait, 0, sizeof(st_wait));
    st_rf_fed = st_rf_skip = st_rf_rej = st_imu_pushed = st_imu_late = st_imu_early = st_imu_lost = 0;
    st_imu_wait_to = 0;
    st_shape_sent = st_shape_skip = 0;
    st_fused_sent = 0;
    double fused_epoch = -1.0;
    uint32_t rf_seq = 0;
    uint64_t imu_rd = 0;
    if (s_c.feed_range) { dyne_range_frame_t tmp; uint32_t sk; dyne_range_take(&tmp, &rf_seq, &sk); } /* 開始前のフレームは渡さない */
    uint32_t seq = 0;
    bool aborted = false;
    double w_step = 0, w_comp = 0;
    uint32_t w_n = 0;

    ESP_LOGI(TAG, "BSP(v2) start: %u steps, %d iface(s)", (unsigned)s_c.steps, nl);
    perf_begin();
    int64_t pace0 = esp_timer_get_time();
    if (s_imu_t0_run > 0) {
        /* 2026-11-13: ステップ0 = 同期した時刻 t0。それまで待ち、t0 に当たる esp_timer の時刻を起点にする */
        for (;;) {
            int64_t ns = dyne_time_now_us();
            if (ns >= s_imu_t0_run || g_stop_req) break;
            int64_t ms = (s_imu_t0_run - ns) / 1000;
            vTaskDelay(pdMS_TO_TICKS(ms > 50 ? 50 : (ms > 1 ? ms : 1)));
        }
        if (g_stop_req) aborted = true;
        int64_t ns = dyne_time_now_us();
        pace0 = esp_timer_get_time() - (ns - s_imu_t0_run);
        s_imu_late_start_ms = (ns - s_imu_t0_run) / 1000; /* 正 = t0 より遅れて始めた */
        imu_rd = 0; /* 開始前の標本は捨てる (t0 より前は区間に入らない) */
        { uint64_t lost; dyne_imu_sample_t tmp[1]; while (dyne_imu_take(tmp, 1, &imu_rd, &lost) > 0) { } }
    }
    uint32_t calls = s_c.from_part ? s_c.part.substeps : 1; /* 2027-01-01 (issue #608): of dyne_step in one use */
    if (s_c.live && !aborted) fail = live_begin();
    int64_t use_at = esp_timer_get_time();
    if (s_c.clock_ms > 0 && !aborted && !fail) fail = run_by_clock(sock, links, nl, app, cap, rb, &aborted); /* (issue #656) */
    else s_running = true; /* 2026-11-29 (issue #143): leave/join commands are queued from now on */
    for (uint64_t step = first; step < s_c.steps && s_c.clock_ms == 0 && !aborted && !fail; step++) {
        s_step_now = step; /* issue #466 */
        member_faces_at(nl, step); /* 2026-11-29 (issue #143) */
        if (s_c.step_period_ms > 0) {
            int64_t target = pace0 + (int64_t)(step - first) * s_c.step_period_ms * 1000;
            int64_t now = esp_timer_get_time();
            if (now < target) vTaskDelay(pdMS_TO_TICKS((uint32_t)((target - now) / 1000) + 1));
        }
        if (s_c.live && step % calls == 0) { /* 2027-01-01 (issue #608) */
            int64_t now;
            while ((now = esp_timer_get_time()) < use_at && !g_stop_req) {
                live_receive(rb);
                int64_t left = (use_at - now) / 1000;
                vTaskDelay(pdMS_TO_TICKS(left > V2_RECV_SLICE_MS ? V2_RECV_SLICE_MS : (uint32_t)left + 1));
            }
            if (g_stop_req) { aborted = true; break; }
            /* a board that fell behind by more than a period does not hurry to catch up: the input would be the same */
            int64_t period = (int64_t)s_c.live_period_ms * 1000;
            use_at = (now - use_at > period ? now : use_at) + period;
            if ((fail = live_use(rb)) != NULL) break;
        }
        int64_t t0 = esp_timer_get_time();
        seq++;
        /* 1) 全界面へ送信 (控えを残す) */
        if ((fail = send_step(sock, links, nl, app, cap, step, seq)) != NULL) break;
        /* 1b) ノード内のセンサの入力 (ネットワークを通らない。dyne-sim2d と同じ位置) */
        if (s_c.feed_range) feed_range(app, cap, step, &rf_seq);
        /* 2) 取り置き分の即時消費 */
        for (int i = 0; i < nl && !fail; i++) {
            if (links[i].pend.valid && links[i].pend.step == step && s_mem_open[i]) {
                if (deliver(app, cap, links[i].pend.buf, links[i].pend.len) != F2_INBOX_OK) {
                    st_rejected++;
                    fail = "inbox rejected";
                }
                links[i].got = true;
                links[i].pend.valid = false;
                count_wait(0); /* (it was here before this board sent) */
            }
        }
        /* 3) 全界面が揃うまで受信・再送 */
        int64_t wait0 = esp_timer_get_time();
        uint32_t n_stall = 0; /* 2026-11-15: このステップで出した止まっていることの報告の数 */
        while (!fail) {
            member_apply(links, nl, step, true); /* 2026-11-29 (issue #143) */
            bool all = true;
            for (int i = 0; i < nl; i++) all &= links[i].got;
            if (all) break;
            if (g_stop_req) { aborted = true; break; }
            if (s_c.live) live_receive(rb); /* 2027-01-01 (issue #608) */
            /* 返事待ちの上限で再送。2026-11-15 (issue #29): 受信が途切れたときだけでなく毎回確かめる
             * (同じステップの重複への応答で受信が続いても、足りない界面への再送が止まらないように。
             * 再送の間隔は従来と同じ last_send で決まる。dyne-sim2d の待ちの起床も配送とは独立) */
            int64_t now = esp_timer_get_time();
            for (int i = 0; i < nl; i++) {
                if (!links[i].got && now - links[i].last_send >= V2_TIMEOUT_US) {
                    send_slot_rec(sock, &links[i], (int)(step & 1), true);
                    st_resend++;
                    links[i].last_send = now + V2_RESEND_MIN_US - V2_TIMEOUT_US;
                }
            }
            if (dyne_sync_stall_due(wait0, now, (int64_t)s_c.stall_ms * 1000, n_stall)) {
                publish_stall(step, links, nl, now - wait0);
                n_stall++;
            }
            struct sockaddr_in src;
            socklen_t sl = sizeof(src);
            /* 上限+1バイトで受け、上限を超えたデータグラムを検出する */
            int rn = recvfrom(sock, rb, DYNE_ENV_MAX_DATAGRAM + 1, 0, (struct sockaddr *)&src, &sl);
            if (rn <= 0) continue;
            /* 2026-11-15: 試験用のわざとの損失 (mode.test_drop。既定 0 = 何もしない) */
            if (s_c.test_drop > 0.0 && esp_random() / 4294967296.0 < s_c.test_drop) { st_test_drop++; continue; }
            now = esp_timer_get_time();
            dyne_env_hdr_t h;
            const uint8_t *pl;
            size_t pn;
            if (dyne_env_decode(rb, (size_t)rn, &h, &pl, &pn) != 0) { st_bad_env++; continue; }
            v2link_t *l = NULL;
            int li = -1;
            for (int i = 0; i < nl; i++) if (links[i].id == h.iface) { l = &links[i]; li = i; }
            if (!l) continue;
            if (s_perf.rec)
                dyne_perf_rx(&s_perf, h.iface, (uint32_t)h.step, dyne_perf_unit_t_us(pl, pn), dyne_time_at_local(now),
                             (uint32_t)pn);
            /* 2026-11-29 (issue #143): values for a step at which this face is closed are not used */
            if (li < V2_MAX_IFACES && !dyne_member_open(&s_mem[li], h.step)) continue;
            /* 受信の扱い (dyne_sync_core.h。dyne-sim2d の on_deliver と同じ規則) */
            switch (dyne_sync_classify(step, h.step, l->got, &l->echo, now, V2_RESEND_MIN_US)) {
            case DYNE_SYNC_ACCEPT:
                if (deliver(app, cap, pl, pn) != F2_INBOX_OK) {
                    st_rejected++;
                    fail = "inbox rejected";
                }
                l->got = true;
                count_wait(now - t0);
                break;
            case DYNE_SYNC_HOLD:
                memcpy(l->pend.buf, pl, pn);
                l->pend.len = pn;
                l->pend.step = h.step;
                l->pend.valid = true;
                break;
            case DYNE_SYNC_REPLY_PAST: {
                /* 過去分 = 相手はまだ受け取れていない。控えを再送で応答 */
                int ri = (int)(h.step & 1);
                if (l->slot[ri].valid && l->slot[ri].step == h.step) {
                    send_slot_rec(sock, l, ri, true);
                    st_replay++;
                }
                break;
            }
            case DYNE_SYNC_REPLY_SAME: {
                /* 2026-11-15 (issue #29): 同じステップの重複 = 相手はまだこちらの値を受け取れていない (相手の再送)。
                 * 今のステップの控えを再送で応える (界面ごとに再送の最小間隔以上あける) */
                int si = (int)(step & 1);
                if (l->slot[si].valid && l->slot[si].step == step) {
                    send_slot_rec(sock, l, si, true);
                    dyne_sync_echo_mark(&l->echo, now);
                    st_replay++;
                    st_echo++;
                }
                break;
            }
            case DYNE_SYNC_DROP:
                break;
            }
        }
        if (aborted || fail) break;
        if (n_stall > 0) { /* 2026-11-15: 止まっていた後に揃った (retained の status の stall を上書きする) */
            snprintf(json, sizeof(json), "\"step\":%llu,\"stall_cleared\":true,\"wait_ms\":%lld",
                     (unsigned long long)step, (long long)((esp_timer_get_time() - wait0) / 1000));
            dyne_mqtt_pub_status(DYNE_ST_RUNNING, json);
            ESP_LOGW(TAG, "stall cleared at step %llu", (unsigned long long)step);
        }
        int64_t t1 = esp_timer_get_time();
        /* 3b) IMU の標本 (計算の直前) */
        if (s_c.feed_imu) feed_imu(&imu_rd, step);
        /* 4) 計算 */
        wasm_val_t r[1];
        if (!wasm_runtime_call_wasm_a(s_env, f_step, 1, r, 0, NULL)) { fail = "the solver stopped in dyne_step"; break; }
        if (r[0].of.i32 != F2_STEP_OK) {
            st_missing++;
            if (s_c.from_part) { /* 2027-01-01 (issue #573): for example a value outside the fixed-point format */
                snprintf(s_step_err, sizeof(s_step_err), "dyne_step returned %d at call %llu", (int)r[0].of.i32,
                         (unsigned long long)step);
                fail = s_step_err;
                break;
            }
        }
        if (f_imu_push) publish_fused(step, &fused_epoch); /* 2026-11-13: 区間の境目ごと */
        member_apply(links, nl, step, false); /* 2026-11-29 (issue #143): announcements between steps */
        int64_t t2 = esp_timer_get_time();
        if (s_perf.rec)
            dyne_perf_step(&s_perf, (uint32_t)step, dyne_time_at_local(t0), dyne_time_at_local(t1), dyne_time_at_local(t2));

        if (s_c.live_log && (step + 1) % calls == 0) live_record(step / calls); /* 2027-01-01 (issue #608) */
        w_step += (t2 - t0) / 1000.0;
        w_comp += (t2 - t1) / 1000.0;
        w_n++;
        if (s_c.field_every > 0 && (step + 1) % (uint64_t)s_c.field_every == 0) publish_summary(step);
        if (s_c.shape_every > 0 && (step + 1) % (uint64_t)s_c.shape_every == 0) publish_shape(step);
        if ((s_c.rt_every > 0 && (step + 1) % (uint64_t)s_c.rt_every == 0) || g_report_req) {
            snprintf(sub, sizeof(sub), "node/%d/rt", g_cfg.idx);
            snprintf(json, sizeof(json),
                     "{\"step\":%llu,\"window\":%u,\"step_ms\":{\"mean\":%.3f},"
                     "\"compute_ms\":{\"mean\":%.3f},\"wire\":2}",
                     (unsigned long long)step, (unsigned)w_n, w_step / w_n, w_comp / w_n);
            dyne_mqtt_pub(sub, json, 0, false, true);
            w_step = w_comp = 0;
            w_n = 0;
            snprintf(json, sizeof(json), "\"step\":%llu", (unsigned long long)(step + 1));
            dyne_mqtt_pub_status(DYNE_ST_RUNNING, json);
            g_report_req = false;
        }
    }

    s_running = false; /* 2026-11-29 (issue #143) */
    if (!aborted && !fail && s_c.clock_ms == 0) {
        /* 終了時ドレイン: 相手の再要求に応答してから締める */
        int64_t drain_end = esp_timer_get_time() + (int64_t)V2_DRAIN_MS * 1000;
        while (esp_timer_get_time() < drain_end) {
            struct sockaddr_in src;
            socklen_t sl = sizeof(src);
            int rn = recvfrom(sock, rb, DYNE_ENV_MAX_DATAGRAM + 1, 0, (struct sockaddr *)&src, &sl);
            if (rn <= 0) continue;
            dyne_env_hdr_t h;
            const uint8_t *pl;
            size_t pn;
            if (dyne_env_decode(rb, (size_t)rn, &h, &pl, &pn) != 0) continue;
            for (int i = 0; i < nl; i++) {
                int ri = (int)(h.step & 1);
                if (links[i].id == h.iface && links[i].slot[ri].valid && links[i].slot[ri].step == h.step) {
                    send_slot_rec(sock, &links[i], ri, true);
                    st_replay++;
                }
            }
        }
    }
    close(sock);
    char live[160] = ""; /* 2027-01-01 (issue #608) */
    if (s_c.live) {
        snprintf(live, sizeof(live), ",\"input\":{\"msgs\":%llu,\"refused\":%llu,\"oldest_ms\":%d,\"from_file\":%u,\"log_skip\":%llu}",
                 (unsigned long long)s_live.msgs, (unsigned long long)s_live.refused, (int)s_live.worst_ms,
                 (unsigned)s_live.age.from_file, (unsigned long long)s_live.log_skip);
        live_end();
    }
    free(links);
    free(rb);
    free(s_rl_imu);
    s_rl_imu = NULL;

    perf_publish(s_c.steps); /* 2026-11-26: 失敗・中止のときも、記録があれば出す (status より前に) */
    if (fail) {
        snprintf(json, sizeof(json), "\"err\":\"v2: %s\"", fail);
        dyne_mqtt_pub_status(DYNE_ST_ERR, json);
        ESP_LOGE(TAG, "BSP(v2) failed: %s", fail);
        return;
    }
    if (aborted) {
        g_stop_req = false;
        dyne_mqtt_pub_status(DYNE_ST_CONFIGURED, "\"note\":\"stopped\"");
        ESP_LOGW(TAG, "BSP(v2) stopped by ctl");
        return;
    }
    double lo, hi;
    uint32_t crc = state_crc(&lo, &hi);
    publish_summary(s_c.steps - 1);
    if (s_c.shape_every > 0) publish_shape(s_c.steps - 1); /* 最後の場は必ず送る */
    char extra[1024];
    size_t en = dyne_buf_add(extra, sizeof(extra), 0,
             "\"wire\":2,\"crc32\":\"0x%08X\",\"sent\":%llu,\"resend\":%llu,\"replay\":%llu,"
             "\"echo\":%llu,\"stall_reports\":%llu,"
             "\"bad_env\":%llu,\"rejected\":%llu,\"missing\":%llu,\"dropped\":%llu",
             (unsigned)crc, (unsigned long long)st_sent, (unsigned long long)st_resend,
             (unsigned long long)st_replay, (unsigned long long)st_echo, (unsigned long long)st_stall,
             (unsigned long long)st_bad_env,
             (unsigned long long)(st_rejected + call_u64(f_rejected)),
             (unsigned long long)(st_missing + call_u64(f_missing)), (unsigned long long)call_u64(f_dropped));
    if (s_c.feed_imu)
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"imu_fused_sent\":%llu,\"imu_t0_us\":%lld,\"imu_late_start_ms\":%lld",
                       (unsigned long long)st_fused_sent, (long long)s_imu_t0_run, (long long)s_imu_late_start_ms);
    if (s_c.shape_every > 0)
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"shape_sent\":%llu,\"shape_skip\":%llu",
                       (unsigned long long)st_shape_sent, (unsigned long long)st_shape_skip);
    if (s_c.feed_range)
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"range_fed\":%llu,\"range_skip\":%llu,\"range_rej\":%llu",
                       (unsigned long long)st_rf_fed, (unsigned long long)st_rf_skip, (unsigned long long)st_rf_rej);
    if (s_c.feed_imu)
        en = dyne_buf_add(extra, sizeof(extra), en,
                       ",\"imu_pushed\":%llu,\"imu_late\":%llu,\"imu_early\":%llu,\"imu_lost\":%llu,\"imu_wait_to\":%llu",
                       (unsigned long long)st_imu_pushed, (unsigned long long)st_imu_late,
                       (unsigned long long)st_imu_early, (unsigned long long)st_imu_lost,
                       (unsigned long long)st_imu_wait_to);
    if (s_c.from_part) en = dyne_buf_add(extra, sizeof(extra), en, ",\"part\":%u", (unsigned)s_c.part.part);
    en = dyne_buf_add(extra, sizeof(extra), en, "%s", live);
    if (st_wait[4] > 0) /* 2027-01-01 (issue #656) */
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"came_within\":{\"10\":%u,\"20\":%u,\"30\":%u,\"50\":%u,\"all\":%u}", (unsigned)st_wait[0],
                       (unsigned)st_wait[1], (unsigned)st_wait[2], (unsigned)st_wait[3], (unsigned)st_wait[4]);
    if (s_c.clock_ms > 0) /* 2027-01-01 (issue #656) */
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"clock\":{\"steps\":%llu,\"skipped\":%llu,\"late_us_max\":%llu,\"busy_us_max\":%llu,\"log_skip\":%llu}",
                       (unsigned long long)s_ck.steps, (unsigned long long)s_ck.skipped, (unsigned long long)s_ck.late_us_max,
                       (unsigned long long)s_ck.busy_us_max, (unsigned long long)s_ck.log_skip);
    if (s_c.test_drop > 0.0) /* 2026-11-15: 試験用のわざとの損失で捨てた数 */
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"test_drop\":%.3f,\"test_dropped\":%llu", s_c.test_drop,
                       (unsigned long long)st_test_drop);
    if (s_c.replay_log) /* 2026-11-15: 送らなかった再生の記録 (0 でなければ記録は不完全) */
        en = dyne_buf_add(extra, sizeof(extra), en, ",\"replay_skip\":%llu", (unsigned long long)st_rl_skip);
    (void)en;
    dyne_mqtt_pub_status(DYNE_ST_DONE, extra);
    ESP_LOGI(TAG, "BSP(v2) done: crc=0x%08X", (unsigned)crc);
}
