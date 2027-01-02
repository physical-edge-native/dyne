# 2台の PC で分割した部分を動かす手順(issue #625)

作成: 2027-01-01(AI アシスタント(Claude Code)が書いた)。2台の実際の PC では**まだ一度も通していない**手順。1台の PC の中の
複数のプロセスでは通っている(CI の 150 番)。

- 確かめること: 熱の問題と密な ONNX モデルを2台に分けて動かし、結果が1台のときとビット一致すること。時間は、測った値を
  そのまま記録する(2台のほうが遅くても失敗ではない)。
- 要るもの: GPU のある Windows の PC(下の「PC」)と、Windows のノート PC(下の「ノート」)。同じ家庭内のネットワークにつなぐ。
  PC へは、ノートから SSH で入る。
- 時間の見積もり(どれも実測ではない): 手順 1 が約 10 分(ほとんどはビルドの待ち時間)、手順 2〜5 が約 15 分。
  合わせて 30 分以内。手順 6 と 7 は任意。

**窓は2つ、どちらもノートで開く cmd。** どの手順をどちらの窓に貼るかを、見出しに書いてある。

| 窓 | 何が動くか |
|---|---|
| **窓 A** | `ssh <ユーザー>@<PC>` で PC に入った窓。ここに貼ったものは **PC** で動く |
| **窓 B** | SSH で入っていない、ふつうの窓。ここに貼ったものは **ノート** で動く |

待つ側(`dyne node`)はノートで動かす。この向きにするのは、Windows のファイアウォールの確認の画面が、待つ側の画面に出るため
(SSH の先で待たせると、画面が出ずに止められる)。PC の側では、ファイアウォールの設定は要らない。

`<ノート>` はノートの IPv4 アドレス(窓 B で `ipconfig`)、`<PC>` は SSH で使っている PC の名前かアドレス、`<鍵>` は手順 4 で
出る文字列。

## 1. 窓 A(PC で動く): 道具を作る(約 10 分)

```
ssh <ユーザー>@<PC>
```

入ったら、`cd` で PC のリポジトリのフォルダへ移り、次を貼る。

```
git switch main
git pull
cargo build --release -p dyne-split
python scripts\two_computers.py --practice --small
```

期待する出力: 最後の行が `4 of 4 cases PASS. This was practice: ...`

## 2. 窓 B(ノートで動く): プログラムを1つ写す(約 2 分)

```
mkdir C:\dyne-node
cd /d C:\dyne-node
scp <ユーザー>@<PC>:<PC のリポジトリのフォルダ。区切りは />/target/release/dyne.exe .
ipconfig
```

例: `scp me@gpu-pc:C:/work/dyne/target/release/dyne.exe .`。ノートに Rust や Python は要らない。両方とも同じ版でなければ
動かない(違うときは、両方の版を書いたエラーが出る)。

## 3. ノート: ファイアウォール(約 3 分)

1. ノートの「設定」→「ネットワークとインターネット」で、今の接続の種類が**「プライベート ネットワーク」**かを見る。
   「パブリック」なら「プライベート」に変える(自宅のネットワークのときだけ)。
2. 次の手順 4 で確認の画面が出たら、「プライベート ネットワーク」だけにチェックを入れて許可する。「パブリック」には入れない。

画面が出なかったとき、前に「キャンセル」を押してしまったときは、**管理者として開いた cmd**(ノート)に次を貼る。同じネットワークの
機器からの、このプログラムの 4700 番だけを許す。

```
netsh advfirewall firewall add rule name="dyne node" dir=in action=allow program="C:\dyne-node\dyne.exe" protocol=TCP localport=4700 profile=private remoteip=localsubnet
```

前に「キャンセル」を押したときは、止める規則も残っている。「セキュリティが強化された Windows Defender ファイアウォール」の
「受信の規則」で、`dyne.exe` の赤い印の規則を消す(止める規則は、許す規則より優先されるため)。

## 4. 窓 B(ノートで動く): 待たせる(約 1 分)

```
cd /d C:\dyne-node
dyne.exe node --listen <ノート>:4700
```

期待する出力: `listening on <ノート>:4700` と `key <鍵>`。**この窓は開いたままにする。** 終えるときは Ctrl+C。

## 5. 窓 A(PC で動く): 動かす(約 5 分)

まず、PC からノートに届くかを見る。

```
powershell -Command "Test-NetConnection <ノート> -Port 4700"
```

`TcpTestSucceeded : True` なら次へ。`False` なら手順 3 に戻る。

```
python scripts\two_computers.py <ノート>:4700 <鍵>
```

期待する出力: 4つの行に `the same bits`、最後の行が `4 of 4 cases PASS`。

出ないとき:

| 出た文 | すること |
|---|---|
| `no connection to the computer of there within 10 s` | 窓 B が開いたままか、アドレスが合っているか、手順 3 のとおりかを見る |
| `the key is wrong` | `dyne node` を始めるたびに鍵は変わる。今の窓 B の鍵を写す |
| `both need the same version` | 手順 2 をやり直す |
| `DIFFERENT` | 直そうとせず、その行を写して記録する(これは見つけたい失敗) |

## 6. 途中でノートを止めてみる(任意。約 2 分)

手順 5 の最後のコマンドをもう一度窓 A に貼り、`heat` の行が出たら、窓 B で Ctrl+C を押す。
期待する出力: 約 10 秒で、窓 A に `the computer of there ... is lost` と出て終わる。

(ノートの Wi-Fi を切って戻す試し方は、窓 A の SSH も切れるので、この手順には入れていない。接続が切れても結果が変わらない
ことは、1台の PC の中の試験で確かめてある。)

## 7. 窓 A(PC で動く): GPU も使う(任意。#569 と #585 の確認が済んでいるときだけ)

手順 4 の窓 B を、もう一度待たせておく(鍵は新しくなる)。

```
cargo build --release -p dyne-gpu --features onnxruntime,cuda
python scripts\two_computers.py <ノート>:4700 <鍵> --engine cuda
```

期待する出力: 4つの行に `within the tolerance`。GPU の結果はビット一致を約束しない。

## 8. 記録する

窓 A(PC)で `type target\two-computers\results.md` と打ち(手順 7 もしたら `results-cuda.md` も)、出たものを issue #625 に
貼る。つなぎ方(有線か Wi-Fi か)を1行添える。アドレスと鍵は入っていない。

片づけ: ノートの `C:\dyne-node` を消し、「受信の規則」の `dyne.exe` を消す。手順 3 の規則を足したときは、管理者の cmd で
`netsh advfirewall firewall delete rule name="dyne node"`。
