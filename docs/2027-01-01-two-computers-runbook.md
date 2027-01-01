# 2台の PC で分割した部分を動かす手順(issue #625)

作成: 2027-01-01(AI アシスタント(Claude Code)が書いた)。2台の実際の PC では**まだ一度も通していない**手順。1台の PC の中の
複数のプロセスでは通っている(CI の 150 番)。

- 確かめること: 熱の問題と密な ONNX モデルを2台に分けて動かし、結果が1台のときとビット一致すること。時間は、測った値を
  そのまま記録する(2台のほうが遅くても失敗ではない)。
- 要るもの: GPU のある PC(下の「PC」)とノート PC(下の「ノート」)。同じ家庭内のネットワークにつなぐ。**どちらも Windows の
  前提で書いた**。ノートが Windows でないときは、手順 2 の代わりにノートでも手順 1 のビルドをする。
- 時間の見積もり(どれも実測ではない): 手順 1 が約 10 分(ほとんどはビルドの待ち時間)、手順 2〜4 が約 10 分、手順 5 が約 5 分。
  合わせて 30 分以内。

ノートで `dyne node` を動かし、PC から実行する。この向きにするのは、Windows のファイアウォールの確認の画面が、待つ側の
画面に出るため(SSH の先で待たせると、画面が出ずに止められる)。

`<ノート>` はノートの IPv4 アドレス(ノートで `ipconfig`)、`<鍵>` は手順 3 で出る文字列。コマンドは cmd に貼る。

## 1. PC: 道具を作る(約 10 分。PC のリポジトリのフォルダで)

```
git fetch origin
git switch 625-several-computers
git pull
cargo build --release -p dyne-split
python scripts\two_computers.py --practice --small
```

期待する出力: 最後の行が `4 of 4 cases PASS. This was practice: ...`

## 2. ノート: プログラムを1つ写す(約 2 分)

PC の `target\release\dyne.exe` を、ノートの新しいフォルダ `C:\dyne-node` に写す。SSH で PC に入れるなら、ノートの cmd で:

```
mkdir C:\dyne-node
cd /d C:\dyne-node
scp <ユーザー>@<PC>:<リポジトリのフォルダ>/target/release/dyne.exe .
```

両方とも同じ版でなければ動かない(違うときは、両方の版を書いたエラーが出る)。

## 3. ノート: 待たせる(約 1 分)

```
cd /d C:\dyne-node
dyne.exe node --listen <ノート>:4700
```

- 初回は **Windows のファイアウォールの確認**が出る。「プライベート ネットワーク」だけを許可する。「パブリック」は許可しない。
- 期待する出力: `listening on <ノート>:4700` と `key <鍵>`。窓は開いたままにする。終えるときは Ctrl+C。

## 4. PC: 動かす(約 5 分)

```
python scripts\two_computers.py <ノート>:4700 <鍵>
```

期待する出力: 4つの行に `the same bits`、最後の行が `4 of 4 cases PASS`。

出ないとき:

| 出た文 | すること |
|---|---|
| `no connection to the computer of there within 10 s` | ノートの窓が開いたままか、アドレスが合っているかを見る。合っているなら、Windows の「設定」→「ネットワークとインターネット」でノートの接続が「プライベート」かを見る。「パブリック」なら「プライベート」に変えて、手順 3 から |
| `the key is wrong` | `dyne node` を始めるたびに鍵は変わる。今の窓の鍵を写す |
| `both need the same version` | 手順 2 をやり直す |
| `DIFFERENT` | 直そうとせず、その行を写して記録する(これは見つけたい失敗) |

## 5. 接続を切ってみる(約 5 分。C5 には要らないが、あると助かる)

1. 手順 4 をもう一度始め、`heat` の行が出た直後(`heat in turns` の計算中)に、ノートの Wi-Fi を切ってすぐ戻す。
   期待する出力: 全部 `the same bits` で、どれかの行の `connections made again` が 1 以上。つながるまでに 10 秒より長くかかると、
   下の 2 と同じ文で終わる(それも正しい動作)。0 のままなら、切った時が計算の間ではなかった。
2. もう一度始め、今度はノートの窓を Ctrl+C で終える。
   期待する出力: 約 10 秒で、`the computer of there ... is lost` と出て終わる。

## 6. GPU も使う(任意。#569 と #585 の確認が済んでいるときだけ)

PC で:

```
cargo build --release -p dyne-gpu --features onnxruntime,cuda
python scripts\two_computers.py <ノート>:4700 <鍵> --engine cuda
```

期待する出力: 4つの行に `within the tolerance`。GPU の結果はビット一致を約束しない。

## 7. 記録する

`target\two-computers\results.md`(手順 6 もしたら `results-cuda.md` も)の中身を issue #625 に貼る。つなぎ方(有線か Wi-Fi か)を1行添える。アドレスと鍵は
入っていない。片づけは、ノートの `C:\dyne-node` を消し、ファイアウォールの許可(`dyne.exe`)を消すだけ。
