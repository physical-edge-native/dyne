# 分割した部分を実機で動かす日の手順(issue #581)

作成: 2027-01-01(AI アシスタント(Claude Code)が書いた)。実機では**まだ一度も通していない**手順。PC の上では、
ファームの C のコードを動かす偽のボード3台で、手順 5 の9つの場合がすべて通っている(CI の 101 番)。

- 確かめること: `dyne partition` が書いた部分のファイルが実機で動き、CRC-32 が1台の結果と一致すること(#573)。
  変換したモデルの小モデル(#574)とポアソン方程式(#575)も同じ日に測る。1回の推論の時間と、無線の1回の交換の時間が出る。
- 要るもの(すべて手持ち): ESP32-DevKitC-VE 3台、USB ケーブル 3本、アクセスポイント、PC(ESP-IDF 5.5.5)。
- 時間の見積もり: 手順 1〜4 が約 45 分、手順 5 が約 15 分、予備を入れて約 1 時間 30 分。

`<PC>` は PC の LAN 側の IPv4 アドレス(`ipconfig` で見る)。コマンドはリポジトリの根の PowerShell で、上から順に1つずつ。
**期待する出力が出たら次へ進む。** 出ないときは、その行の下の「出ないとき」だけを試し、直らなければ最後の節へ。

## 1. PC の道具を作る(前の日までに。約 10 分)

```powershell
git switch main; git pull
rustup target add wasm32-unknown-unknown
cargo build --release -p dyne-split
```

期待する出力: 最後の行が `Finished`(`release` を含む行)。

ボードなしで練習する(約 2 分。見せかけのボード3台がこの PC の中で動く):

```powershell
python scripts\hwday_parts.py --practice
```

期待する出力: 最後の行が `9 of 9 cases PASS. This was practice; ...`。時間の欄は `-` になる(測るのは実機だけ)。

## 2. ファームを作る(前の日までに。約 15 分)

`node-esp32\sdkconfig.local` に、Wi-Fi の名前・パスワードと `CONFIG_DYNE_BROKER_URI="mqtt://<PC>:1883"` があることを確かめてから:

```powershell
powershell -ExecutionPolicy Bypass -File node-esp32\build.ps1 -Board devkitc-ve
```

期待する出力: `Project build complete.` と、`node-esp32\build-ota-devkitc-ve\dyne_node.bin`。
同じソースのビルドは CI(Firmware の `devkitc-ve`)でも確かめている。

- 出ないとき: `-Reconfigure` を付けて、もう一度。
- それでも出ないとき: 画面の `error:` を含む最初の行から 20 行を #581 に貼る。**この日の実機はここで終わり。** ソースは直さない。

## 3. 通信の用意をして、ブローカーを動かす(当日。約 5 分)

**アドレスを配るもの。** マイコンは、ネットワークからアドレスをもらえないと1台も見つからない。アクセスポイントだけの機器は、
アドレスを配らないことがある。次のどれか1つにする(詳しくは docs/2026-11-13-pc-pipeline-rl.md の 7 節)。

- ルーターにつないでいる: ルーターが配る。何もしない。
- Windows の「インターネット接続の共有」を使う: Windows が配る。何もしない。
- どちらもない(PC とアクセスポイントだけの閉じた網): PC の有線の口に固定のアドレスを付けておき、窓をもう1つ開けて次を動かす。
  窓は最後まで開けたままにする。下のアドレスは例。

```powershell
python scripts\dyne_dhcp_server.py --bind 192.0.2.1 --range 192.0.2.100-192.0.2.199
```

期待する出力: `DHCP: 192.0.2.1:67 で待つ` で始まる行。`結び付けられない` と出たら、PC の口のアドレスが `--bind` と同じかを見る。
**ルーターのある網では動かさない**(アドレスを配るものが2つになる)。

**ブローカー。** 窓をもう1つ開けて、これも最後まで開けたままにする。

```powershell
python scripts\dyne_mqtt_lite.py broker --host 0.0.0.0 --port 1883
```

期待する出力: `dyne_mqtt_lite broker listening on 0.0.0.0:1883`。Windows が通信の許可を聞いたら「許可」を押す。

- `port 1883 cannot be used` と出たとき(ポートが使用中): mosquitto が動いている。それを使えばよいので、この窓は閉じて次へ。

## 4. 3台にファームを入れる(約 15 分)

3台を USB で PC につなぎ、`[System.IO.Ports.SerialPort]::getportnames()` で出る COM の番号ごとに:

```powershell
powershell -ExecutionPolicy Bypass -File node-esp32\build.ps1 -Board devkitc-ve -Flash COM5
```

期待する出力: `==== Dyne node-esp32 (node id NN) ====`、`wire v2 envelope selftest: PASS`。NN がそのボードの番号。書き留めて、
`Ctrl+]` でモニタを閉じ、次のボードへ。3台とも終わったら、番号を使って:

```powershell
python scripts\hwday_parts.py --broker <PC> --nodes 11,12,13 --check
```

期待する出力: `ready: boards [11, 12, 13] are online, this PC is <PC>`。

- `port ... is in use by another program, or Windows has reserved it: using port ... instead` と出ても、そのまま続けてよい
  (別のポートを自動で使う)。Windows が通信の許可を聞いたら「許可」を押す。
- 3台とも `not online` のとき: 手順 3 のアドレスを配るものが動いているか。Windows で、その網が「プライベート ネットワーク」か。
- `NOT READY: boards [...] are not online` のとき: そのボードの電源を入れ直し、30 秒待って、もう一度。
- それでもだめなとき: `sdkconfig.local` の Wi-Fi とブローカーのアドレスを見直して、手順 2 から。

## 5. 全部を動かす(約 15 分。コマンドは1つ)

```powershell
python scripts\hwday_parts.py --broker <PC> --nodes 11,12,13
```

期待する出力: 9つの場合ごとに `PASS`、最後に `9 of 9 cases PASS. Paste this file into issue #581: ...results.md`。
途中で通信の許可を聞かれたら「許可」を押す(モデルとポアソン方程式では PC も計算に加わる)。

| 場合 | 中身 |
|---|---|
| heat / wave | 熱伝導・波動方程式、200 ステップ |
| loss | 熱伝導。各ボードが受信の 3 割をわざと捨てる |
| room | 3次元の気流 |
| model | 変換したモデルの小モデル3つと、PC の上の大域モデル。50 回 |
| demo | デモの最初の小モデルと同じ大きさ(幅 8、1台 21 箇所)。重みは学習していない。50 回 |
| poisson | ポアソン方程式。大域成分は PC |
| motion | 等速の予測。1台 25 区画、1ステップに比べる行は 700 まで。**見積もりは 1 ステップ 46〜67 ms(計算だけ)**(#656) |
| motionfull | 同じ予測で、全部のずれを調べる。見積もりは 1 ステップ約 1.4 秒。10 ステップだけ |

- 1つが `FAIL` でも残りは続く。終わってから、失敗したものだけもう一度: `... --nodes 11,12,13 --only heat,model`
- `not done within` や `did not answer` のとき: 3台の電源を入れ直して、その場合だけもう一度。

### 使うたびに新しい入力を渡す(issue #618。別の日。約 5 分)

```powershell
python scripts\hwday_parts.py --broker <PC> --nodes 11,12,13 --live
```

デモの大きさのモデルに、PC が作り物の値を1秒に10回送る。ボードは使うたびに、そのとき持っている値で計算し、使った値と答えを記録する。
PC がその記録を計算し直し、ビットの一致を確かめる。期待する出力: 最後に `2 of 2 cases PASS. Paste this file into issue #618: ...results.md`。

| 場合 | 中身 |
|---|---|
| live | 0.2 秒ごとに 150 回 |
| livefast | 休まず 300 回。1回の使用の最短の時間 |

見る所: 1回の使用の時間、使った値のいちばん古いもの、届いた値の数、記録できなかった回数。この場合の練習(`--practice`)はない
(見せかけのボードは、ファームの C のコードを動かさないため)。Linux と macOS の CI では、C のコードで通っている(101 番)。

## 6. 結果を貼る

最後の行に出た `results.md` の中身を、そのまま #581 に貼る。**失敗が残っていても貼る**(失敗も結果)。Wi-Fi の名前・IP アドレス・
MAC アドレスは入っていない。`hwday_out\` のその日のフォルダは消さない。

## 読み方

- `checksum as expected` が yes: そのボードの値が、1台で計算した結果とビット一致した。
- `exchange per call`: 1回の交換にかかった時間(送信・待ち・受信)。2026-11-17 の波動方程式では中央値 17〜20 ms。
- `one use of the model took`: **予測を 0.1 秒ごとに動かせるか**の答え。見積もりは、1台 4 箇所・幅 32 で計算が約 85 ms、
  交換2回が約 35〜40 ms、合わせて約 0.12 秒で、**0.1 秒に少し足りない**。幅 8 なら約 0.06 秒。どちらも見積もりで、この日の値で
  置き換える。`demo` の行は、デモの最初の小モデルと同じ大きさの時間。見積もりは計算が約 125 ms、交換2回を足して約 165 ms で、**0.2 秒に1回なら
  収まるが余裕は小さい**。重みは学習していないので、答えの良し悪しは分からない(時間は重みによらない)。

## それでも止まったとき

止まった手順の番号、打ったコマンド、画面の最後の 20 行を #581 に貼って終わりにする。手順 5 まで進んでいれば、
`hwday_out\` のその場合のフォルダの `pc.log` と `send-NN.log` の最後の 20 行も貼る(IP アドレスが入るので、貼る前に消す)。
