# Getting started with two ESP32 boards

!!! warning "Needs hardware"
    This page needs two ESP32 boards, a Wi-Fi access point and a PC. Plan on about an hour the first time,
    most of it for installing ESP-IDF and building the firmware. Without hardware, start with the
    [Quickstart](quickstart.md).

You split the 1D heat equation (65 grid points, 2000 steps) over two boards. Each board computes its half and
exchanges border values with the other board directly over Wi-Fi (UDP). At the end, you check that each board's
result is identical, bit for bit, to the simulator's result for the same split.

This is the smallest hardware run. The [Hardware guide](guide/hardware.md) covers the larger 2D runs, over-the-air
updates and clock synchronisation.

## What you need

- Two ESP32 boards. The firmware targets the ESP32-DevKitC-VE; other boards have their own
  `node-esp32/sdkconfig.board.*`.
- A Wi-Fi access point that the boards and the PC join (a phone or PC hotspot works).
- On the PC:
    - [ESP-IDF](https://docs.espressif.com/projects/esp-idf/) 5.5;
    - an MQTT broker on port 1883 that accepts anonymous clients, for example Mosquitto;
    - Rust with the `wasm32-unknown-unknown` target, as in the [installation](guide/installation.md) guide;
    - the Python environment of the [installation](guide/installation.md) guide (`paho-mqtt`, `pyserial`).

## 1. Build and flash the firmware, once per board

Both boards run the same firmware (`node-esp32/`). Only the node number differs: use 0 for the first board and 1
for the second. Put the Wi-Fi settings, the broker address and the node number in `node-esp32/sdkconfig.local`.
Git does not track this file, so never commit it with Wi-Fi credentials.

```text
CONFIG_DYNE_WIFI_SSID="<your network>"
CONFIG_DYNE_WIFI_PASS="<your password>"
CONFIG_DYNE_BROKER_URI="mqtt://<PC>:1883"
CONFIG_DYNE_NODE_ID=0
```

Here `<PC>` is the PC's address on the access point's network. Build and flash the first board, change the last line
to `CONFIG_DYNE_NODE_ID=1`, then build and flash the second board:

```powershell
# Windows, after initialising ESP-IDF 5.5 in this PowerShell window; <port> is the board's USB port, e.g. COM5
powershell -ExecutionPolicy Bypass -File node-esp32\build.ps1 -Board devkitc-ve -Flash <port>
```

`-Flash` writes the image over USB and opens the serial monitor; close it before you flash the next board.

The solver for this run, the small build of `heat1d-actor`, is built into the firmware.

## 2. See both boards online

Start the broker on the PC, power both boards, and watch their status:

```sh
python scripts/mqtt_observe.py --broker localhost
```

Each board reports `online` with its address. Leave this running in its own window.

## 3. Configure and start the run

```sh
python scripts/mqtt_config.py --broker localhost --nodes 2 --points 65 --steps 2000 --peers auto --start
```

`--peers auto` looks up the two boards' addresses from their `online` status. The PC sends each board its half of
the grid, the boundary conditions and its neighbour's address, then starts the run. In the observer window, each
board goes through `configured` and `running`, then reports `done` with a CRC-32 of its final temperatures.

## 4. Compare with the simulator

Run the same split in the simulator on the PC:

```sh
cd crates/heat1d-actor && cargo build --release --target wasm32-unknown-unknown && cd ../..
cargo run --release -p dyne-sim -- \
  --wasm crates/heat1d-actor/target/wasm32-unknown-unknown/release/heat1d_actor.wasm \
  --nodes 2 --points 65 --steps 2000 --crc
```

The output contains a line like:

```text
CRC32(u bytes) = [node 0: 0x3CC6AD26, node 1: 0x8AC47DE7]
```

The run passes if the CRC-32 that each board reported equals the simulator's value for that node. The boards use
the small build of the solver and the simulator uses the full build; the two compute identically, as the
simulator's checks confirm.

## If something goes wrong

- **A board stays silent or the run stalls:** stop the run with
  `python scripts/mqtt_config.py --broker localhost --stop`, then repeat step 3.
- **`peers auto` cannot find a board's address:** restart that board so that it reports `online` again.
- More details, in Japanese: `node-esp32/README.md` and `docs/2026-09-14-mqtt-control-plane.md`.
