---
en_base: 9af2c78
en_base_date: 2026-11-30
---
# ESP32 の基板2枚ではじめる

!!! note "この日本語のページについて"
    英語版の [Getting started with two ESP32 boards](https://physical-edge-native.github.io/dyne/getting-started-hardware/)
    （2026-11-30、コミット `9af2c78`）をもとにした訳です。英語版が正本で、内容が食い違うときは英語版が正しいとします。
    この訳は AI アシスタント（Claude Code）が作り、メンテナが確認します。日本語版があるのは一部のページだけです。

!!! warning "機材が要ります"
    このページには、ESP32 の基板2枚、Wi-Fi のアクセスポイント、PC が要ります。初めてのときは約1時間を見込んで
    ください。その大半は ESP-IDF の導入とファームウェアのビルドです。機材がなければ、
    [Quickstart](quickstart.md) から始めてください。

1次元の熱伝導方程式（格子点 65、2000 ステップ）を、2枚の基板に分けて解きます。それぞれの基板は自分の半分を計算し、
境目の値をもう1枚と Wi-Fi で直接（UDP で）交換します。最後に、それぞれの基板の結果が、同じ分け方をしたシミュレータの
結果とビット単位まで同じ（ビット一致）であることを確かめます。

これは実機でのいちばん小さな実行です。もっと大きな2次元の実行、無線での更新、時計の同期は
[Hardware guide](guide/hardware.md) で説明しています。

## 必要なもの

- ESP32 の基板2枚。ファームウェアは ESP32-DevKitC-VE 向けです。ほかの基板には、それぞれの
  `node-esp32/sdkconfig.board.*` があります。
- 基板と PC がつながる Wi-Fi のアクセスポイント（スマートフォンや PC のテザリングでもかまいません）。
- PC に：
    - [ESP-IDF](https://docs.espressif.com/projects/esp-idf/) 5.5
    - ポート 1883 で匿名の接続を受け付ける MQTT ブローカー（例：Mosquitto）
    - [installation](guide/installation.md) のガイドと同じ、`wasm32-unknown-unknown` のターゲットを入れた Rust
    - [installation](guide/installation.md) のガイドの Python の環境（`paho-mqtt`、`pyserial`）

## 1. ファームウェアをビルドして書き込む（基板ごとに1回）

2枚とも同じファームウェア（`node-esp32/`）を動かします。違うのはノード番号だけで、1枚目を 0、2枚目を 1 にします。
Wi-Fi の設定、ブローカーのアドレス、ノード番号は `node-esp32/sdkconfig.local` に書きます。このファイルは git で
管理していません。Wi-Fi のパスワードが入るので、決してコミットしないでください。

```text
CONFIG_DYNE_WIFI_SSID="<ネットワークの名前>"
CONFIG_DYNE_WIFI_PASS="<パスワード>"
CONFIG_DYNE_BROKER_URI="mqtt://<PC>:1883"
CONFIG_DYNE_NODE_ID=0
```

`<PC>` は、アクセスポイントのネットワークでの PC のアドレスです。1枚目をビルドして書き込み、最後の行を
`CONFIG_DYNE_NODE_ID=1` に変えてから、2枚目をビルドして書き込みます。

```powershell
# Windows。この PowerShell の窓で ESP-IDF 5.5 を初期化してから。<port> は基板の USB のポート（例：COM5）
powershell -ExecutionPolicy Bypass -File node-esp32\build.ps1 -Board devkitc-ve -Flash <port>
```

`-Flash` は USB でイメージを書き込み、シリアルモニタを開きます。次の基板に書き込む前に閉じてください。

この実行で使う計算部品（`heat1d-actor` の縮小版）は、ファームウェアに組み込まれています。

## 2. 2枚がつながったことを確かめる

PC でブローカーを起動し、2枚の基板の電源を入れて、その状態を見ます。

```sh
python scripts/mqtt_observe.py --broker localhost
```

それぞれの基板が、自分のアドレスとともに `online` を報告します。これは別の窓で動かしたままにしておきます。

## 3. 設定を送って実行を始める

```sh
python scripts/mqtt_config.py --broker localhost --nodes 2 --points 65 --steps 2000 --peers auto --start
```

`--peers auto` は、2枚の基板のアドレスを、それぞれの `online` の状態から調べます。PC は、それぞれの基板に、
受け持つ格子の半分、境界条件、隣の基板のアドレスを送り、実行を始めます。状態を見ている窓では、それぞれの基板が
`configured`、`running` と進み、最後の温度の CRC-32 とともに `done` を報告します。

## 4. シミュレータと比べる

同じ分け方を、PC のシミュレータで実行します。

```sh
cd crates/heat1d-actor && cargo build --release --target wasm32-unknown-unknown && cd ../..
cargo run --release -p dyne-sim -- \
  --wasm crates/heat1d-actor/target/wasm32-unknown-unknown/release/heat1d_actor.wasm \
  --nodes 2 --points 65 --steps 2000 --crc
```

出力には、次のような行があります。

```text
CRC32(u bytes) = [node 0: 0x3CC6AD26, node 1: 0x8AC47DE7]
```

それぞれの基板が報告した CRC-32 が、シミュレータのその番号の値と等しければ合格です。基板は計算部品の縮小版を、
シミュレータは完全版を使いますが、両者は同じ計算をします。これはシミュレータの検査で確かめています。

## うまくいかないとき

- **基板が黙ったまま、または実行が止まった：** `python scripts/mqtt_config.py --broker localhost --stop` で
  実行を止め、手順3をやり直します。
- **`peers auto` が基板のアドレスを見つけられない：** その基板を再起動して、もう一度 `online` を報告させます。
- 詳しくは（日本語）：`node-esp32/README.md` と `docs/2026-09-14-mqtt-control-plane.md`。
