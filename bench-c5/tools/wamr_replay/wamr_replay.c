/* wamr_replay: replays bench-c5 recordings (.rec) and mlp-actor batches in WAMR on a PC, to compare WAMR's execution
 * modes (classic interpreter, fast interpreter, ahead-of-time) on the same calls the devices make (issue #299).
 * The same file builds against any WAMR build; the mode is that of the linked library (see README.md).
 *
 *   wamr_replay <solver.wasm|.aot> <record.rec> [repeats]          2D solvers (dyne-sim2d --dump-node recordings)
 *   wamr_replay --mlp <mlp_actor.wasm|.aot> <model.dynm> <rows> [repeats]
 *
 * Prints the time per step (or per inference row), best of `repeats` runs, and the result CRCs, which must equal
 * the recording's (2D) or bench-c5/expected.txt (mlp). Times on a PC are not ESP32 times; the ratios between modes
 * are what this is for. Written by an AI assistant (Claude Code).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wasm_export.h"

static uint32_t crc32(const uint8_t *d, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1));
    }
    return ~c;
}

static uint8_t *read_file(const char *path, uint32_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { perror(path); exit(2); }
    fclose(f);
    *len = (uint32_t)n;
    return b;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static uint32_t rd32(const uint8_t *b) { uint32_t v; memcpy(&v, b, 4); return v; }
static uint64_t rd64(const uint8_t *b) { uint64_t v; memcpy(&v, b, 8); return v; }

typedef struct {
    wasm_module_inst_t inst;
    wasm_exec_env_t env;
} Vm;

static wasm_function_inst_t fn(Vm *vm, const char *name, int required)
{
    wasm_function_inst_t f = wasm_runtime_lookup_function(vm->inst, name);
    if (!f && required) { fprintf(stderr, "missing export %s\n", name); exit(2); }
    return f;
}

static wasm_val_t I32(uint32_t v) { wasm_val_t x; x.kind = WASM_I32; x.of.i32 = (int32_t)v; return x; }
static wasm_val_t I64(uint64_t v) { wasm_val_t x; x.kind = WASM_I64; x.of.i64 = (int64_t)v; return x; }
static wasm_val_t F64(double v) { wasm_val_t x; x.kind = WASM_F64; x.of.f64 = v; return x; }

static wasm_val_t call(Vm *vm, wasm_function_inst_t f, int nres, int nargs, wasm_val_t *args)
{
    wasm_val_t r[1];
    r[0].kind = WASM_I32;
    r[0].of.i64 = 0;
    if (!wasm_runtime_call_wasm_a(vm->env, f, (uint32_t)nres, r, (uint32_t)nargs, args)) {
        fprintf(stderr, "trap: %s\n", wasm_runtime_get_exception(vm->inst));
        exit(1);
    }
    return r[0];
}

static Vm instantiate(wasm_module_t mod)
{
    char err[128];
    Vm vm;
    vm.inst = wasm_runtime_instantiate(mod, 16384, 0, err, sizeof err);
    if (!vm.inst) { fprintf(stderr, "instantiate: %s\n", err); exit(1); }
    vm.env = wasm_runtime_create_exec_env(vm.inst, 16384);
    return vm;
}

static void destroy(Vm *vm)
{
    wasm_runtime_destroy_exec_env(vm->env);
    wasm_runtime_deinstantiate(vm->inst);
}

/* One replay of a 2D recording; returns seconds spent in dyne_step (and the mailboxes), and checks the CRCs. */
static double replay(wasm_module_t mod, const uint8_t *rec, uint32_t len, int *steps, int *match)
{
    Vm vm = instantiate(mod);
    wasm_function_inst_t f_cfg = fn(&vm, "dyne_cfg", 1), f_face = fn(&vm, "dyne_set_face", 1),
                         f_init = fn(&vm, "dyne_init2d", 1), f_mbuf = fn(&vm, "dyne_msg_buf", 1),
                         f_in = fn(&vm, "dyne_inbox_write", 1), f_out = fn(&vm, "dyne_outbox_read", 1),
                         f_mcap = fn(&vm, "dyne_msg_cap", 1), f_step = fn(&vm, "dyne_step", 1),
                         f_get = fn(&vm, "dyne_get", 1), f_aux = fn(&vm, "dyne_get_aux", 0),
                         f_len = fn(&vm, "dyne_len", 1);
    uint32_t mbuf = (uint32_t)call(&vm, f_mbuf, 1, 0, NULL).of.i32;
    uint32_t mcap = (uint32_t)call(&vm, f_mcap, 1, 0, NULL).of.i32;
    uint8_t *mem = wasm_runtime_addr_app_to_native(vm.inst, mbuf);
    if (len < 8 || memcmp(rec, "DYNEREC1", 8) != 0) { fprintf(stderr, "not a DYNEREC1 recording\n"); exit(2); }
    uint32_t p = 8, exp_n = 0, exp_crc[3] = {0, 0, 0};
    int have_exp = 0;
    double t = 0.0;
    *steps = 0;
    while (p < len) {
        uint8_t tag = rec[p++];
        if (tag == 1) {
            wasm_val_t a[2] = {I32(rd32(rec + p)), F64(0)};
            uint64_t b = rd64(rec + p + 4);
            memcpy(&a[1].of.f64, &b, 8);
            call(&vm, f_cfg, 0, 2, a);
            p += 12;
        } else if (tag == 2) {
            wasm_val_t a[3] = {I32(rd32(rec + p)), I32(rd32(rec + p + 4)), I64(rd64(rec + p + 8))};
            call(&vm, f_face, 0, 3, a);
            p += 16;
        } else if (tag == 3) {
            wasm_val_t a[7] = {I32(rd32(rec + p)), I32(rd32(rec + p + 4)), I32(rd32(rec + p + 8)),
                               I32(rd32(rec + p + 12)), F64(0), F64(0), F64(0)};
            for (int k = 0; k < 3; k++) {
                uint64_t b = rd64(rec + p + 16 + 8 * k);
                memcpy(&a[4 + k].of.f64, &b, 8);
            }
            if (call(&vm, f_init, 1, 7, a).of.i32 != 0) { fprintf(stderr, "dyne_init2d failed\n"); exit(1); }
            p += 40;
        } else if (tag == 4) {
            uint32_t n = rd32(rec + p);
            p += 4;
            if (n > mcap) { fprintf(stderr, "message larger than the mailbox\n"); exit(1); }
            memcpy(mem, rec + p, n);
            wasm_val_t a[2] = {I32(mbuf), I32(n)};
            double t0 = now_s();
            int rc = call(&vm, f_in, 1, 2, a).of.i32;
            t += now_s() - t0;
            if (rc != 0) { fprintf(stderr, "dyne_inbox_write %d\n", rc); exit(1); }
            p += n;
        } else if (tag == 5) {
            wasm_val_t a[2] = {I32(mbuf), I32(mcap)};
            double t0 = now_s();
            call(&vm, f_out, 1, 2, a);
            t += now_s() - t0;
        } else if (tag == 6) {
            double t0 = now_s();
            call(&vm, f_step, 1, 0, NULL);
            t += now_s() - t0;
            (*steps)++;
        } else if (tag == 7) {
            exp_n = rd32(rec + p);
            for (int k = 0; k < 3; k++) exp_crc[k] = rd32(rec + p + 4 + 4 * k);
            have_exp = 1;
            break;
        } else {
            fprintf(stderr, "unknown record tag %u at %u\n", tag, p);
            exit(2);
        }
    }
    uint32_t n = (uint32_t)call(&vm, f_len, 1, 0, NULL).of.i32;
    uint32_t crc[3] = {0, 0, 0};
    uint8_t *buf = malloc((size_t)n * 8 + 1);
    for (int q = 0; q < 3; q++) {
        if (q > 0 && !f_aux) break;
        for (uint32_t k = 0; k < n; k++) {
            wasm_val_t r;
            if (q == 0) {
                wasm_val_t a[1] = {I32(k)};
                r = call(&vm, f_get, 1, 1, a);
            } else {
                wasm_val_t a[2] = {I32((uint32_t)q), I32(k)};
                r = call(&vm, f_aux, 1, 2, a);
            }
            memcpy(buf + 8 * k, &r.of.f64, 8);
        }
        crc[q] = crc32(buf, (size_t)n * 8);
    }
    free(buf);
    *match = have_exp && exp_n == n && crc[0] == exp_crc[0] && crc[1] == exp_crc[1] && crc[2] == exp_crc[2];
    destroy(&vm);
    return t;
}

/* One mlp-actor batch with bench-c5's inputs; returns seconds in dyne_model_eval_batch and the output CRC. */
static double mlp(wasm_module_t mod, const uint8_t *dynm, uint32_t dlen, uint32_t rows, uint32_t *crc)
{
    Vm vm = instantiate(mod);
    uint32_t lb = (uint32_t)call(&vm, fn(&vm, "dyne_load_buf", 1), 1, 0, NULL).of.i32;
    memcpy(wasm_runtime_addr_app_to_native(vm.inst, lb), dynm, dlen);
    wasm_val_t a[1] = {I32(dlen)};
    if (call(&vm, fn(&vm, "dyne_model_load", 1), 1, 1, a).of.i32 != 0) { fprintf(stderr, "model load failed\n"); exit(1); }
    uint32_t n_in = (uint32_t)call(&vm, fn(&vm, "dyne_model_n_in", 1), 1, 0, NULL).of.i32;
    uint32_t n_out = (uint32_t)call(&vm, fn(&vm, "dyne_model_n_out", 1), 1, 0, NULL).of.i32;
    uint32_t ib = (uint32_t)call(&vm, fn(&vm, "dyne_in_buf", 1), 1, 0, NULL).of.i32;
    double *x = wasm_runtime_addr_app_to_native(vm.inst, ib);
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t i = 0; i < n_in; i++) x[r * n_in + i] = (double)((int)((37 * r + 11 * i) % 201) - 100) / 64.0;
    wasm_val_t b[1] = {I32(rows)};
    double t0 = now_s();
    int ret = call(&vm, fn(&vm, "dyne_model_eval_batch", 1), 1, 1, b).of.i32;
    double t = now_s() - t0;
    if (ret != (int)n_out) { fprintf(stderr, "eval returned %d\n", ret); exit(1); }
    uint32_t ob = (uint32_t)call(&vm, fn(&vm, "dyne_out_buf", 1), 1, 0, NULL).of.i32;
    *crc = crc32(wasm_runtime_addr_app_to_native(vm.inst, ob), (size_t)rows * n_out * 8);
    destroy(&vm);
    return t;
}

int main(int argc, char **argv)
{
    int is_mlp = argc > 1 && strcmp(argv[1], "--mlp") == 0;
    if (argc < (is_mlp ? 5 : 3)) {
        fprintf(stderr, "usage: wamr_replay <solver.wasm> <record.rec> [repeats]\n"
                        "       wamr_replay --mlp <mlp_actor.wasm> <model.dynm> <rows> [repeats]\n");
        return 2;
    }
    char **a = argv + (is_mlp ? 2 : 1);
    RuntimeInitArgs init;
    memset(&init, 0, sizeof init);
    init.mem_alloc_type = Alloc_With_System_Allocator;
    if (!wasm_runtime_full_init(&init)) { fprintf(stderr, "WAMR init failed\n"); return 1; }
    uint32_t wlen;
    uint8_t *wasm = read_file(a[0], &wlen);
    char err[128];
    wasm_module_t mod = wasm_runtime_load(wasm, wlen, err, sizeof err);
    if (!mod) { fprintf(stderr, "load: %s\n", err); return 1; }
    uint32_t dlen;
    uint8_t *data = read_file(a[1], &dlen);
    int repeats = 3;
    if (is_mlp) {
        uint32_t rows = (uint32_t)atoi(a[2]);
        if (argc > 5) repeats = atoi(a[3]);
        double best = 1e30;
        uint32_t crc = 0;
        for (int r = 0; r < repeats; r++) {
            double t = mlp(mod, data, dlen, rows, &crc);
            if (t < best) best = t;
        }
        printf("wamr_replay item=mlp rows=%u us_per_row=%.3f crc=0x%08X\n", rows, 1e6 * best / rows, crc);
    } else {
        if (argc > 3) repeats = atoi(a[2]);
        double best = 1e30;
        int steps = 0, match = 0;
        for (int r = 0; r < repeats; r++) {
            double t = replay(mod, data, dlen, &steps, &match);
            if (t < best) best = t;
        }
        printf("wamr_replay item=rec steps=%d us_per_step=%.3f match=%d\n", steps, 1e6 * best / steps, match);
    }
    wasm_runtime_unload(mod);
    wasm_runtime_destroy();
    return 0;
}
