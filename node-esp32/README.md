# Dyne node-esp32: 設定注入駆動の汎用ノードファームウェア(発注7)

全ノード同一ファームウェア。役割は起動時のMQTT設定注入で決まる
(ロードマップv3 4章)。m2-esp32(2台固定・コンパイル時役割)がベース。
m2-esp32 はマイルストーン成果物として凍結し、以後の実機実験は本ファームを使う。

- 制御面の規約: `../docs/2026-09-14-mqtt-control-plane.md`(トピック・メッセージ形式)
- レポート: `../docs/2026-09-14-order7-report.md`

## 構成

- ブートストラップ設定(menuconfig「Dyne Node」): Wi-Fi SSID/パスワード、
  ブローカーURI、ノードID、I2Cピン(既定 SDA=21/SCL=22)、BME280アドレス。
  **それ以外の設定はすべてMQTTで注入**(担当区間・境界条件キー・界面の結線・
  シード・モード・観測周期)。
- データ面(境界同期)は従来どおり 40バイト意味論+UDP直送(ポート7777)。
- センサ: DHT20(0x38)/ BME280(0x76 or 0x77)。設定注入 `mode.sensor` で切替。
- RSSI: AP受信強度+プロミスキャス受信による近傍MACごとの受信強度。
- リアルタイム率: ステップ実時間・計算時間・Δt余裕の統計を周期発行。

## 使い方(最小2台)

1. PC側: mosquitto を起動(ポート1883、匿名許可)。PCのモバイルホットスポット
   (またはルーター)に全ノードとPCを同一セグメントで接続。
2. 各ボード: `idf.py menuconfig` → Dyne Node で SSID/パスワード/ブローカーURI/
   ノードID(0, 1, …)を設定 → `idf.py build flash monitor`。
3. 観測を開始: `python scripts/mqtt_observe.py --broker localhost`
   → 各ノードの `status: online`(MACとIP)が見える。
4. 設定を注入し開始 (`--peers auto` が status の online から IP を自動解決):
   `python scripts/mqtt_config.py --broker localhost --nodes 2 --points 65
    --steps 2000 --peers auto --sensor dht20 --start`
5. `ack` → `configured` → `running` → 完走で `done`(温度配列CRC32つき)。
   2台のCRCの組をシミュレータの同一構成の値(`dyne-sim.exe ... --crc`)と
   照合すれば協調の検証になる。
6. 復旧(ストール・離脱時): `python scripts/mqtt_config.py --broker localhost --stop`
   → 再設定(手順4)→ start(規約§3.5の stop→再設定→再start)。

## 分割の計画の部分を動かす(issue #573、2027-01-01)

`dyne partition` が書いた部分のファイル(`parts/part-NNNN.wasm`)を、そのまま動かせる。部分の設定(担当する点、
初期値、隣との受け渡し)はファイルの中にあり、ファームはフラッシュから読む。MQTT で渡すのはステップ数と隣のアドレスだけ。

1. `dyne partition problem.toml --devices device.yaml -o out/`(全部の部分が `class: mcu` の機器にあること)
2. `dyne-split-boards out/ --addresses boards.txt -o messages/`。`boards.txt` は1行に1台、機器の名前と `IP:ポート`(ポートは menuconfig の値)。
   各台への設定(`messages/part-NNNN.json`)と、報告されるべき CRC-32(`messages/expected.json`)を書く。
   CRC-32 は PC での実行の値で、1台で計算した結果とビット一致することを確かめてから書く。
3. 各台へ `scripts/dyne_ota.py actor` で部分のファイルを送り、再起動のあと `messages/part-NNNN.json` を
   `dyne/cfg/<番号>` へ、`{"cmd":"start"}` を `dyne/ctl/<番号>` へ送る。`done` の `crc32` を表と照合する。

別の部分や別の計画のファイルを持つ台は、設定を断る。**実機ではまだ確かめていない。** ファームの C のコードは、PC で
1台を1プロセスとして動かして確かめている(`host_run/`、CI の 100 番)。

### 変換したモデルの小モデル(issue #574)

`dyne partition --ai-mode structure-native` で変換したモデルも、小モデルをマイコンで、大域モデルを PC などの大きな機器で
動かせる。`dyne partition` が `boards/part-NNNN.wasm` に書くファイルの入力は、指定のない `dyne run` と同じもの。別の入力のファイルと、
各台への設定は `dyne-split-boards` が書く。

1. `boards.txt` に、大域モデルの行 `global IP:ポート` を足す(PC のアドレス)。
2. `dyne-split-boards out/ --addresses boards.txt --input-seed 0 -o messages/` が、`messages/parts/part-NNNN.wasm` と
   各台への設定と CRC-32 を書く。上と同じ手順で各台へ送る。
3. PC で `dyne-split-boards out/ --addresses boards.txt --input-seed 0 --join global`。PC は同じメッセージで実行に加わる。
   小モデルを PC に置いた計画では、その機器の名前で `--join` をもう1つ動かす。

ポアソン方程式(`kind = "poisson"`)も同じ手順で動く(issue #575)。大域成分が `global` にあたり、入力は問題のファイルのもの。

**使うたびに新しい入力を渡す**(issue #608): `dyne-split-boards` に `--live 回数 --period-ms 間隔` を足すと、各台は使うたびに、
手元にある最新の値を使う(センサは待たない)。値は、その台のセンサの処理が `dyne_input_put`(main/dyne_input.h)で渡すか、
ほかの機器が UDP(待受ポートの次の番号)で送る。センサの読みそのものではなく、そこから計算した値を渡す。各台は使った入力・
値の古さ・出力を `dyne/node/<idx>/use` に出し、`--replay` がそれを1台で計算し直してビットの一致を確かめる。センサなしで
試すときは `--feed` が作り物の値を送る。手順と限界は docs/design/2027-01-01-live-input.md。

**用途ごとの処理を足す**(issue #697。ファームだけの仕組みで、メッセージの形式と計算部品の約束は変わらない): 別のフォルダの
C のファイルを `build.ps1 -App <フォルダ>` でファームに入れられる。そのファイルは `dyne_app_start`(起動のときに1回。自分のタスクを
作る)と `dyne_app_on_ctl`(ファームの知らない命令。設定に使う)を用意する。使ってよい関数は main/dyne_app.h、例は
app_example/(測距のフレームから作った値を `dyne_input_put` で渡し、ほかの台へ自分のメッセージを送る)。指定しなければ、ファームは
今までと同じ。PC で試すときは host_run を `DYNE_APP_DIR=<フォルダ>` でビルドし、測距の記録(vl53-eval の行の形)を
`DYNE_HOST_FRAMES` で渡す。**実機ではまだ動かしていない。**

1台の相手は9つまで(隣の8つと大域モデル。issue #594)。計算部品が `dyne_max_links` を持たなければ、今までどおり4つまで。上限と費用の見積もりは docs/design/2027-01-01-small-models-on-boards.md。
**これも実機ではまだ確かめていない。**

## 備考

- **WASMは縮小版 heat1d_actor_small.wasm(線形メモリ1ページ=64KB)を使う**
  (2026-09-18 実機不具合対応(b)): ESPr32(PSRAMなし)はDRAM区画の都合で連続
  ヒープが最大約108KBのため、フル版の128KBは構造的に確保できない。縮小版は
  N_MAX=2048・スタック8KBで、数値経路はフル版と同一(シミュレータで全出力
  バイト一致を確認済み)。再生成は `scripts\build-actor-wasm.ps1`。
  WASM初期化はWi-Fiより先(起動直後の未断片ヒープで確保)。起動ログの
  `[dyne] heap(...)` 4点が余裕の定点観測。経緯はレポート§6.6。
- Wi-FiはSTA専用(APはPC側)。M2のノードA=AP方式は第1段では使わない
  (制御面の中心=接続時のみのPC、の原則に合わせた)。
- `ctl: start` は再実行可(dyne_init のやり直しで場と透過境界の補助変数が
  リセットされる=担当替えのリセット規定と同じ扱い)。
- transparent の指数和係数はPCが計算して設定注入する(規約§2.1。ノード側で
  exp/log を再実装しない)。
