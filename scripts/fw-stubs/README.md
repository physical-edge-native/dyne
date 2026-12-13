# Stub headers for a host compile check of the firmware

`scripts/ci-check.sh` compiles `bench-c5/main/bench.c` with the host C compiler (`-fsyntax-only -Wall -Wextra`)
against these headers, so that errors such as a function used before it is defined are caught without ESP-IDF.
It also checks `pps-recorder/main/main.c` (issue #291; `driver/`, `esp_attr.h`, `esp_err.h`, `freertos/queue.h`). The headers only declare what these files use (ESP-IDF 5.x and WAMR 2.4.0 signatures). `sdkconfig.h` holds bench-c5's
Kconfig defaults; the check also passes other `CONFIG_` values with `-D` (AOT on, the optional parts off). This does not replace `idf.py build` on a PC with ESP-IDF.

*Written with an AI assistant (Claude Code).*
