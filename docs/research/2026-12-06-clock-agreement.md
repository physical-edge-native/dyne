# How closely do the devices' clocks agree? What to expect, and what each use needs (notes for #154)

Written by an AI assistant (Claude Code) in a scheduled night run on 2026-12-06, from the repository's time-sync design
(`docs/2026-11-11-timesync-ota.md`, in Japanese), one public measurement found by web search, and arithmetic on
Dyne's own step and window lengths. Statements marked *(snippet)* come only from search results and should be
checked in the full text before any public use.

## Question

#154 asks for a hardware measurement of how closely the devices' clocks agree after time sync (target about 1 ms),
with the GPIO toggle test (every device toggles a pin at the same synced whole second; a logic analyser records all
pins; `scripts/pps_analyze.py` gives median, 95th percentile and maximum). Before that hands-on run:

1. What spread is realistic with Dyne's method on ESP32 over Wi-Fi?
2. Which Dyne uses need which accuracy, so the result can be read against them?
3. What else to record during the run so a disappointing number can be explained?

## 1. What to expect

**Dyne's method** (design document, §3.2): ESP-IDF's SNTP sets the system clock roughly (every 15 s). On top of it,
every 2 s the device makes four NTP-format round trips to the PC's time server 30 ms apart and keeps the one with the
smallest round-trip time. It drops samples whose round trip is over twice the window minimum plus 2 ms, and fits a
straight line (offset and drift) to the last 32 kept samples. ESP-IDF's own SNTP does not correct for the round trip,
which is why the extra exchange exists.

**What the design document already showed** (simulation of the C code on a PC, not hardware):

| Simulated delay | Largest error | RMS |
|---|---|---|
| 1 ms one way + 0–200 µs jitter | 14 µs | 5 µs |
| 1.5 ms + a long tail up to 6 ms | 481 µs | 181 µs |

The document is explicit that this checks the arithmetic, not the hardware. It does not model Wi-Fi delay asymmetry, the
PC's Python receive delay, or task wake-up delays on the device.

**One public hardware measurement** *(snippet: [time-nuts mailing list, ESP32 NTP over Wi-Fi against a GNSS pulse](https://www.mail-archive.com/time-nuts@lists.febo.com/msg11603.html))*:
an ESP32 synced by NTP over Wi-Fi to a server about 4 ms away, more than 100,000 samples, gave an absolute error of
median 216 µs, 95th percentile 801 µs and 99th percentile 1,607 µs. The author suspected the Wi-Fi stack, since a
laptop on the same network did not show the same jitter. A follow-up post *(snippet: [same thread](https://www.mail-archive.com/time-nuts@lists.febo.com/msg11604.html))*
describes using the Wi-Fi driver's promiscuous-mode receive callback, which carries a hardware receive time stamp,
to reduce the receive-side error.

**Reading for Dyne (level 0, an estimate, not a result):**
- That measurement is of one device against a reference. #154 measures devices against each other. If each device's
  error were independent with the distribution above, the spread between two devices would be wider than one device's
  error, and the maximum over 16 devices wider still.
- Two things in Dyne's favour: the time server is on the local network (round trips of a few ms, not 4 ms one way),
  and Dyne keeps only the fastest of four round trips.
- So a median spread of a few hundred µs and a 95th percentile near 1 ms are plausible. The 1 ms target is likely
  met by the median, and may be missed in the tail. This is what the hardware run should settle.

## 2. What each use needs

| Use | Time scale in Dyne | Clock error that matters | Is 1 ms enough? |
|---|---|---|---|
| IMU fusion (#194): samples assigned to epochs by time stamp | epoch = M steps (default 10) of dt; at 12.5 Hz sampling a sample is 80 ms apart | only samples within the clock error of an epoch edge can land in the wrong epoch | yes, by far: 1 ms is about 1 % of an 80 ms sample spacing |
| IMU comparison across devices during motion (the 2026-11-22 result: 0.037 against 0.115 rad/s) | motion of a hand-moved board | error × angular acceleration | yes at 1 ms; this result already used synced times |
| Vibration windows (#202): samples assigned to 0.25 s windows by time stamp | window 250 ms; 833 Hz samples are 1.2 ms apart | a tap within the clock error of a window edge can split across two windows on different devices | yes: about 0.8 % of taps are affected at 1 ms (the share of a window within 1 ms of either edge, 2 ms of 250 ms) |
| Vibration onset times, reported but not used in the fit (#202) | wave speed 100 m/s in the simulated floor of #262; real floors are dispersive (the 2026-12-04 note) and their speeds were not measured in Dyne | distance error ≈ speed × clock error | no: at 100 m/s, 1 ms is already 0.1 m, 40 % of the 0.25 m tolerance, and a faster floor makes it worse. Supports keeping the fit energy-based |
| Step pacing of a cooperative run (#167) | steps of tens of ms to 1 s | start-of-step skew between devices | yes for the solvers now in use; the latency measurement of #167 reports the actual skew |
| Rejoin (#144): a device joins at its neighbours' step | step-indexed, not time-indexed | none (step numbers, not times) | not relevant |

So 1 ms is enough for everything Dyne computes today. Only time-of-arrival localisation would need much better
(tens of µs), and #202 deliberately does not use it.

## 3. What to record in the #154 run, to explain the result

The firmware already reports, per device, the round-trip time, the residual of each new sample against the fit
(`resid_us`), the drift, and SNTP minus synced time (`sntp_minus_sync_us`). Suggestions for the run (for the
coordinator to fold into the hands-on plan; none needs new code):

1. Run the toggle test in the three conditions the firmware already has (synced, SNTP only, no sync), so the gain of
   the round-trip exchange is measured, not assumed.
2. Keep the `tsync` reports of the whole run next to the logic-analyser capture. If the spread is large, the
   round-trip times and residuals show whether it comes from the network (long round trips) or from the device (good
   round trips, still a large spread).
3. Record the number of devices on the access point and whether other traffic runs (the 16-device run of 2026-11-21
   is the realistic case).
4. Run long enough to see drift between sync rounds: at the ESP32's stated clock deviation of under ±10 ppm
   *(snippet: [ESP-IDF System Time](https://docs.espressif.com/projects/esp-idf/en/v5.3.6/api-reference/system/system_time.html))*,
   two devices can drift apart by up to 20 µs per second, so 40 µs between the 2 s exchanges before correction. This is
   small against 1 ms, but it shows as a saw-tooth in the toggle times if the fit's drift estimate is off.
5. Report the median, 95th percentile and maximum, as #154 already says, and also the spread per toggle (largest
   minus smallest device), which is the number the uses above depend on.

## If the result misses 1 ms

Options, in increasing effort (for later decisions; none is proposed now):
- Tighten the sample filter (more round trips per round, a smaller acceptance band).
- Take the receive time stamp from the Wi-Fi driver instead of the application task *(snippet: the time-nuts
  follow-up above)*.
- Sync devices to each other over ESP-NOW broadcast (reference-broadcast style: devices compare their receive times
  of the same packet), which removes the PC and the send-side delay from the path.

## Sources

- `docs/2026-11-11-timesync-ota.md` (this repository): the sync method and its simulation.
- [time-nuts mailing list: ESP32 NTP accuracy measured against GNSS PPS](https://www.mail-archive.com/time-nuts@lists.febo.com/msg11603.html), and the [follow-up post](https://www.mail-archive.com/time-nuts@lists.febo.com/msg11604.html)
- [ESP-IDF System Time](https://docs.espressif.com/projects/esp-idf/en/v5.3.6/api-reference/system/system_time.html)
- [Espressif forum thread on syncing two ESP32s over NTP](https://esp32.com/viewtopic.php?p=90481) (a few ms between two boards on a scope; informal)
- [TI: IEEE 1588 time stamping in an Ethernet transceiver](https://e2e.ti.com/blogs_/b/analogwire/posts/how-to-implement-ieee-1588-time-stamping-in-an-ethernet-transceiver): software time stamps limit synchronisation to roughly 100 µs, hardware time stamps go below 10 µs *(snippet)*
- `docs/research/2026-12-04-floor-vibration-localization.md` (this repository): dispersion in floors and why the fit is energy-based; `crates/dyne-native/tests/vibration_floor.rs`: the simulated floor (wave speed 100 m/s).
