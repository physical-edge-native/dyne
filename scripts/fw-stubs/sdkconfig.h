/* Stub sdkconfig.h for the host compile check: bench-c5's Kconfig defaults, overridable with -D. */
#pragma once
#ifndef CONFIG_IDF_TARGET
#define CONFIG_IDF_TARGET "esp32s3"
#endif
#ifndef CONFIG_BENCH_USE_AOT
#define CONFIG_BENCH_USE_AOT 0
#endif
#ifndef CONFIG_BENCH_RUN_LEGACY
#define CONFIG_BENCH_RUN_LEGACY 1
#endif
#ifndef CONFIG_BENCH_RUN_ERG
#define CONFIG_BENCH_RUN_ERG 1
#endif
#ifndef CONFIG_BENCH_MLP_BATCH_REPS
#define CONFIG_BENCH_MLP_BATCH_REPS 50
#endif
#ifndef CONFIG_BENCH_MLP_SINGLE_CALLS
#define CONFIG_BENCH_MLP_SINGLE_CALLS 1000
#endif
#ifndef CONFIG_BENCH_EXEC_STACK
#define CONFIG_BENCH_EXEC_STACK 16384
#endif
#ifndef CONFIG_WAMR_INTERP_FAST
#define CONFIG_WAMR_INTERP_FAST 1
#endif
