# Assumed prices of sensors and computers for the effect studies — PROPOSAL, not agreed (issue #314)

*Written by an AI assistant (Claude Code, the scheduled night run) on 2026-12-11, as pena-meta
`decisions/2026-12-11-effect-studies-first-comparisons.md` (decision 3) asks: "Assumed prices of sensors and computers
are proposed with sources and used only after the maintainer has agreed to them." **No study may use these numbers
until the maintainer has agreed to them in #314.***

## Conventions proposed

- **Public list prices only**, from makers' or distributors' pages, with the date they were read (2026-12-11, through
  web search; the pages themselves should be opened once more before agreement). Prices the project actually paid
  are not used; they are private.
- **Currency: US dollars**, excluding tax and shipping. A listing in another currency is kept as a range, not
  converted, unless the maintainer sets an exchange rate.
- **Quantity one** unless stated; a volume price is shown where the source gives one.
- **A central value and a range** for each item, so the studies can report how the result moves across the range.
- **Not included:** cables, power supplies, mounting, assembly time, the access point, energy (that comes from #247
  and #308), and software licences.

## Table

| item | role in the studies | central (USD) | range (USD) | sources (read 2026-12-11) |
|---|---|---|---|---|
| ESP32-DevKitC-VE | the devices' microcontroller board | 9 | 8.76–14.44 | Mouser listing $8.76 (1 unit); Future Electronics $14.44; DigiKey EU sites €9.44–9.50 ([DigiKey 12091812][dk-devkitc]) |
| Seeed XIAO ESP32-C5 | the devices' planned board (RISC-V) | 8 | ~7–10 | retailer listings only: Core Electronics AUD 10.27 ex GST; RobotShop $9.86 sale; The Pi Hut £6.70 sale. **Seeed's own price not found; to confirm** ([Pi Hut][pihut-c5], [RobotShop][rs-c5]) |
| Seeed XIAO ESP32-S3 | erg's leg board | 9 | ~8–12 | retailer listings only: Core Electronics AUD 14.64 ex GST; Universal Solder CAD 16.95. **Seeed's own price not found; to confirm** ([Core Electronics][ce-s3]) |
| VL53L5CX distance sensor (8 × 8 zones) on a carrier | distance sensing | 20 | 16.89–32.50 | Pololu #3417 $19.95 (1), $16.89 (25); SparkFun Qwiic Mini $25.95; SparkFun full-size $32.50 ([Pololu][pololu-vl53], [SparkFun][sf-vl53]) |
| 6-axis IMU board (LSM6DSOX, Arduino Modulino Movement) | motion sensing | 11.84 | 9.85–11.84 | DigiKey US ABX00101 $11.84 (1), about $9.85 (500) ([DigiKey ABX00101][dk-imu]) |
| Temperature and humidity sensor (DHT20) on a board | temperature | 9 | 7.90–8.95 (bare chip about 1.20) | SparkFun SEN-18364 $8.95; DFRobot SEN0497 $7.90; LCSC bare chip $1.20 ([SparkFun DHT20][sf-dht20]) |
| Edge GPU: NVIDIA Jetson Orin Nano Super Developer Kit | "a GPU inside the robot" | 249 | 249 (list) and above (spot) | NVIDIA's announced price $249; resellers listed $249; spot prices higher ([NVIDIA blog][nv-orin]) |
| Cloud GPU time: AWS g5.xlarge (1 × A10G), us-east-1 | "the cloud" set-up | 1.006 per hour, on demand | 0.41–0.56 spot; 0.435–0.634 reserved | third-party price aggregators (Vantage, DoIT, Holori); **AWS's own price page to be checked** ([Vantage][vantage-g5]) |

## Gaps the maintainer may want to fill or decide

- **A PC (CPU, and optionally a consumer GPU)** for the "central computer" of the comparisons. Not proposed here:
  the right class depends on the study, so it needs a decision first.
- **Volume prices.** The table is for single units. The studies compare tens of devices, and some sources give
  volume prices (VL53L5CX at 25, the IMU at 500), but not all.
- **The Japan market.** Prices in yen at Japanese shops differ, and the project buys there. If the studies should
  use yen, a different set of sources is needed. Prices paid stay private either way.
- **Lifetime and power.** The comparison might count the purchase price only, or the price spread over a lifetime
  plus energy. The convention proposed here is the purchase price only; energy is added from #247.

## Recommendation

Agree to the conventions and the central values above. Then a cloud session confirms each source page once (the
XIAO boards on Seeed's store, the AWS price on AWS's page) and updates the dates before the studies use them. The
alternative, a yen-based table from Japanese shops, would match the project's real costs better but needs new
sources.

[dk-devkitc]: https://www.digikey.com/en/products/detail/espressif-systems/ESP32-DEVKITC-VE/12091812
[pihut-c5]: https://thepihut.com/products/seeed-studio-xiao-esp32-c5
[rs-c5]: https://www.robotshop.com/products/seeedstudio-seeed-studio-xiao-esp32-c5
[ce-s3]: https://core-electronics.com.au/seeed-studio-xiao-esp32s3.html
[pololu-vl53]: https://www.pololu.com/product/3417
[sf-vl53]: https://www.sparkfun.com/sparkfun-qwiic-mini-tof-imager-vl53l5cx.html
[dk-imu]: https://www.digikey.com/en/products/detail/arduino/ABX00101/26744087
[sf-dht20]: https://www.sparkfun.com/humidity-and-temperature-sensor-dht20.html
[nv-orin]: https://blogs.nvidia.com/blog/jetson-generative-ai-supercomputer/
[vantage-g5]: https://instances.vantage.sh/aws/ec2/g5.xlarge?region=us-east-1
