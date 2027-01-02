# 実行モード

ここでは、Dyneが用意する様々なモードを一覧で見せます。

Dyneライブラリは用途が幅広く、ユーザーの視点に立つと設定の分岐がたくさんあります。まず以下の表に、Dyneが提供する実行モードの全体を示します。

Dyneには2種類のユーザーが存在します。

- **ユーザー1**：学習や推論に高価なGPUを要求するPhysical AI モデルや物理シミュレーションを、手元の機器で学習・推論・計算実行し、正確な結果を得たいユーザー
- **ユーザー2**：Physical AI モデルを、性能をできるだけ落とさずに現場のCPU/マイコン/既存IoTデバイスに配布できるサイズへ分割したいユーザー

ユーザー1,2にわけてページ下部にフロー図を用意しています。**ユーザーはこの表から実行モードを選ぶ必要はなく、**自分がどれを選ぶかは、フロー図をたどれば簡単に選択ができるようになっています。

| 番号 | 分岐 | 選べるモード(★=デフォルト) | 内容 | 主なユーザー(ユーザー1 or ユーザー2)| 指定のしかた |
|---|---|---|---|---|---|
| 1 | 計算の対象 | AIモデル | Physical AI モデルを分割する | 1・2 | `model.onnx`, `model.dynm` |
| | | 物理シミュレーション | 室内の気流などの計算領域を分割する | 1・2 | `problem.toml` |
| 2 | 分割の方法 | 厳密分割（モデル並列）★ | 元のモデルの重みと計算内容を変えずに分割する。元のモデルと計算した結果が一致する | 1 | `--ai-mode exact` |
| | | Structure-Native Model への変換 | 近傍とだけ通信する小モデル群と、1つの大域モデルに作り替える | 2 | `--ai-mode structure-native` |
| 3 | AIモデルに対して行うタスク | 推論★ | 学習済みのモデルで計算する | 1・2 | `--task infer` |
| | | 学習 | モデルのパラメータを更新する | 1 | `--task train` |
| 4 | 学習の再現性 | 厳しい再現性を要求 | 分割前のモデルとの計算結果の一致を要求する | 1 | `--train-guarantee bit_exact` ★ |
| | | 単に再現性を要求 | 分割後のモデルに再現性があれば十分とする | 1 | `--train-guarantee deterministic` |
| 5 | Structure-Native Model の構成 | すべてAIモデル | 大域モデルも小モデル群もAIモデル | 2 | — |
| | | 一部が物理シミュレーション | 小モデル群の一部に、古典的な物理シミュレーションが採用される | 2 | `dyne replace` |
| | | すべて物理シミュレーション | 大域モデルも小モデル群も物理シミュレーション | 2 | — |
| 6 | 変換の方法 | 重みを引き継ぐ | 元のモデルの重みをそのまま使う。学習は不要 | 2 | `--convert-mode inherit` |
| | | 学習しなおす(蒸留する) | 元のモデルを教師モデルとして、小モデル群と大域モデル（生徒モデル）を学習する | 2 | `--convert-mode train` |
| 7 | 機器の使い方 | 並列：全部の機器を使う★ | 渡した機器すべてに、計算能力に応じてモデルを配布する| 1・2 | `--set parts=all` |
| | | 並列：使用する機器の最適化 | 最もトータルの計算能力が高くなる台数を Dyne が指定する | 1・2 | `--set parts=auto` |
| | | 順番に実行 | 1台の機器で、分割した部分を順番に計算する | 1 | `--parts auto`、`--parts N` |
| | | 並列と順番の組み合わせ | 複数の機器に部分を割り当て、各機器が担当の部分を順番に計算する。全機器のメモリの合計に収まらないモデルも扱える | 1 | `--parts auto`、`--parts N` |
| 8 | 実行のしかた | 同期モード★ | 近傍ノードの値が届くまで待ってから進む | 1・2 | `--mode exact` |
| | | リアルタイムモード | 近傍ノードから最新の値が届いていなければ、すでに受け取っている古い値を使う。 | 2 | `--mode realtime` |
| 9 | 機器が落ちたとき | 最初からやり直す★ | 落ちたノードの計算を別のノードが引き継ぎ、最初から計算し直す | 1・2 | `--recovery none` |
| | | 保存した時点に戻る | 落ちたノードの計算を別のノードが引き継ぎ、保存した時点から計算し直す | 1・2 | `--recovery rollback` |
| | | 近傍の値から推定する | 落ちたノードの計算を別のノードが引き継ぎ、失われた値を近傍ノードから推定して続ける | 2 | `--recovery reconstruct` |
| | | 引き継がない | 落ちたノードの計算を止め、残りの機器だけで続ける | 2 | `--on-loss go_on` |

「指定のしかた」は、`dyne replace` を除いて `dyne partition` のオプションです。★は、指定しないときのモードです。すべてのモードを自由に組み合わせられるわけではなく、対応していない組み合わせは、その旨のエラーで止まります。一覧は [Status and limits](status.md#組み合わせられるモード) にあります。

## 例で使うファイル

このページのコマンドを試すには、次のファイルを1つのフォルダに置いてください。どれも、あなたの PC が3台の機器を模擬して動きます。

```yaml device.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2]}
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
  - {id: pc1, class: cpu, memory_bytes: 17179869184}
  - {id: pc2, class: cpu, memory_bytes: 17179869184}
```

```toml heat.toml
[problem]
kind = "heat"
grid = [16, 12]
spacing = 0.1       # m
dt = 0.001          # s
steps = 1500

[coefficients]
alpha = 0.5         # m^2/s
```

小さな AI モデルは、リポジトリから用意します。

```sh
cp path/to/dyne/crates/split-actor/models/test-67-48-48-8.dynm policy.dynm
pip install numpy onnx
python path/to/dyne/examples/structure-native/make_models.py models
```

`policy.dynm` は、ロボットの歩行の制御モデルくらいの大きさのネットワークです。`models/` には、網目の上のネットワーク（`mesh.onnx`）と、ある場を次の時刻の場に変えるネットワーク（`field.onnx`）ができます。重みは乱数か、例のために作った値で、コマンドを示すためのものです。実際には、自分の `model.onnx` を渡してください。

`--verify-single` は、分割した結果を1台の結果と比べます。このページで、機器を落とさずにこれを使う例では、部分どうしが必要な値を実際に受け渡しています。自分の ONNX モデルでは例外があります（[実行で確かめていること](status.md#1台の-pc-での実行で確かめていること)）。

## ユーザー1

上記の表のうち、ユーザー1は以下のフローチャートに沿ってDyneの実行モードを選択します。

```mermaid
flowchart TB
    U1(["ユーザー1"]) --> Q0{"計算の対象は？"}

    Q0 -->|"AIモデル"| S1["厳密分割<br>（モデル並列）"]
    Q0 -->|"物理シミュレーション"| S2["計算領域の分割"]

    S1 --> Q1{"タスクは？"}
    Q1 -->|"推論"| T0["推論"]
    Q1 -->|"学習"| Q2{"1台の結果と<br>完全に一致？"}
    Q2 -->|"はい"| T1["ビット単位で<br>一致"]
    Q2 -->|"いいえ<br>（大きなモデル向け）"| T2["毎回同じ結果に<br>なることを保証"]

    T0 --> Q3{"使う機器は？"}
    T1 --> Q3
    T2 --> Q3
    S2 --> Q3

    Q3 --> W1(["渡した機器を<br>全部使う"]) --> P1["並列に実行"]
    Q3 --> W2(["最も速い台数を<br>Dyne が選ぶ"]) --> P1
    Q3 -->|"1台"| P2["順番に実行"]
    Q3 -->|"複数台だが<br>メモリが足りない"| P3["並列と順番の<br>組み合わせ"]

    P1 --> R["同期モード"]
    P2 --> R
    P3 --> R
```

### AIモデル：推論

```console
$ dyne partition policy.dynm --devices device.yaml -o infer
infer: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 96 units
part 1 on pc1: 30 units
part 2 on pc2: 45 units
fallback plans for the loss of a device: 3 of 3, in fallback/; one inference leaves no state to save for the next
$ dyne run infer --verify-single
network: one inference (3 steps) of the input of seed 1
3 parts ran 3 steps; sha256 of the final values 22582caafc51174ce6e07e11339ecfc2183f7995343c6ac196b8ca6b9e3687ed
interface 0, part 0 to part 1: 1 exchanges of 536 bytes
interface 0, part 0 to part 1: 1 exchanges of 232 bytes
interface 1, part 0 to part 2: 1 exchanges of 232 bytes
interface 2, part 1 to part 2: 1 exchanges of 152 bytes
interface 2, part 1 to part 2: 1 exchanges of 88 bytes
largest absolute value: 1.4201609352600728
equal to one device bit for bit: yes
```

### AIモデル：学習（1台の結果とビット単位で一致）

```console
$ dyne partition policy.dynm --devices device.yaml --task train -o train
train: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 100 units
part 1 on pc1: 34 units
part 2 on pc2: 37 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run train --steps 3 --verify-single
training: 3 steps of sgd on a batch of 1 (inputs of seed 1, targets of seed 2), rate 1/100, guarantee bit_exact
step 1: loss before the step 4.653485578373465e-1
step 2: loss before the step 3.6688932553237313e-1
step 3: loss before the step 2.9204632096881805e-1
sha256 of the parameters after the last step 90101c2f31e2e3a9a08951fd0c81bfc4f06c2107f71433647512d14df5fd4a50
interface 0, parts 0 and 1: 920 bytes of values forward and 4272 bytes of gradient terms backward in the last step
interface 1, parts 0 and 2: 264 bytes of values forward and 7152 bytes of gradient terms backward in the last step
interface 2, parts 1 and 2: 272 bytes of values forward and 5200 bytes of gradient terms backward in the last step
equal to one device bit for bit (gradients, parameters, optimizer state, every step): yes
3 parts ran 3 steps; sha256 of the final values 90101c2f31e2e3a9a08951fd0c81bfc4f06c2107f71433647512d14df5fd4a50
equal to one device bit for bit: yes
```

### AIモデル：学習（毎回同じ結果になることを保証）

大きなモデル向けです。部分どうしが送り合う量が、厳しい再現性を要求する場合よりずっと少なくなります。1台の結果とは、丸め誤差の分だけ違うことがあります。

```console
$ dyne partition policy.dynm --devices device.yaml --task train --train-guarantee deterministic -o train2
train2: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 98 units
part 1 on pc1: 32 units
part 2 on pc2: 41 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run train2 --steps 3 --verify-single
training: 3 steps of sgd on a batch of 1 (inputs of seed 1, targets of seed 2), rate 1/100, guarantee deterministic
step 1: loss before the step 4.653485578373465e-1
step 2: loss before the step 3.6688932553237313e-1
step 3: loss before the step 2.9204632096881805e-1
sha256 of the parameters after the last step f92d9727fdbf5828db4e17ea4cbcfda9ba96d4a2da191804dbdd4a8ba94cca2e
interface 0, parts 0 and 1: 784 bytes of values forward and 248 bytes of gradient terms backward in the last step
interface 1, parts 0 and 2: 248 bytes of values forward and 248 bytes of gradient terms backward in the last step
interface 2, parts 1 and 2: 256 bytes of values forward and 256 bytes of gradient terms backward in the last step
difference from one device after the last step: loss 0e0 relative, parameters 6.2481554301144724e-18 relative L2
largest difference from one device: loss 0e0 relative, parameters 6.2481554301144724e-18 relative L2
largest difference of one step from the same parameters: loss 0e0 relative, parameters 4.9103885945625085e-18 relative L2; at most 1e-6 is allowed
the same bits when the split run is repeated: yes
3 parts ran 3 steps; sha256 of the final values f92d9727fdbf5828db4e17ea4cbcfda9ba96d4a2da191804dbdd4a8ba94cca2e
the same bits when the split run is repeated: yes
```

### 物理シミュレーション

```console
$ dyne partition heat.toml --devices device.yaml -o heat
heat: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run heat --verify-single
problem: heat, 1500 steps, initial pattern "centre_block"
3 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
interface 0, part 0 to part 1: 1500 exchanges of 64 bytes
interface 1, part 0 to part 2: 1500 exchanges of 72 bytes
interface 0, part 1 to part 0: 1500 exchanges of 48 bytes
interface 2, part 1 to part 2: 1500 exchanges of 56 bytes
interface 1, part 2 to part 0: 1500 exchanges of 72 bytes
interface 2, part 2 to part 1: 1500 exchanges of 48 bytes
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

### 使う機器の台数

上の例は、マップに書いた機器をすべて使います。`--set parts=auto` を付けると、1ステップの時間の見積もりが最も短くなる台数を Dyne が選びます。このくらい小さな問題では、1台がいちばん速くなります。

```console
$ dyne partition heat.toml --devices device.yaml --set parts=auto -o fastest
fastest: 1 parts, 0 interfaces, global component: none
part 0 on pc0: 192 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
note: Devices pc1, pc2 get no part: using them would not shorten the step.
```

### 機器の数より多い部分に分ける

モデルがメモリに収まらないときは、機器の数より多い部分に分けます。各機器が担当の部分を順番に計算し、複数の機器があれば分担します。`--parts auto` を付けると分け方を Dyne が選び、`--parts 4` なら4つに分けます。Dyne は動かし方を比べ、実行の前に時間の見込みを表示します。次の例では、古い計算機2台が2つずつ順番に計算します（小さな問題でも分担したほうが速くなるように、`old.yaml` の計算の速度をとても低くしてあります）。

```yaml old.yaml
networks:
  - {id: lan, kind: wired, latency_s: 0.0001, devices: [old0, old1]}
devices:
  - {id: old0, class: cpu, flops: 1000000}
  - {id: old1, class: cpu, flops: 1000000}
```

```console
$ dyne partition heat.toml --devices old.yaml --parts 4 -o turns
turns: 4 parts: 2 devices x 2 turns, 1 step per load, loading ahead
old0: layers 0 to 5, up to 3 at a time, needs 2048 bytes of memory
old1: layers 6 to 11, up to 3 at a time, needs 2176 bytes of memory
compared:
  1 device x 4 turns, 1 step per load: 17.9 s
  1 device x 4 turns, 1 step per load, loading ahead: 17.9 s
  1 device x 4 turns, 1 step per load: 17.9 s
  1 device x 4 turns, 1 step per load, loading ahead: 17.9 s
  2 devices x 2 turns, 1 step per load: 9.2 s
  2 devices x 2 turns, 1 step per load, loading ahead: 9.2 s
estimated time: 9.2 s for 1500 steps (computing 8.8 s, waiting for parts to load and store 4 ms, messages 165 ms, writing the first state and reading the last 278 ms), from the speeds in resource.yaml
$ dyne run turns --verify-single
problem: heat, 1500 steps
4 parts ran, 2 devices x 2 turns, 1 step per load, loading ahead; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
old0 to old1: 192000 bytes in 1500 exchanges
old1 to old0: 192000 bytes in 1500 exchanges
measured time: ...
the estimate ...
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

AIモデルも同じです。

```text
$ dyne partition models/field.onnx --devices old.yaml --parts 4 -o aiturns
aiturns: 4 parts: 2 devices x 2 turns, sharing along the first dimension, loading ahead
turn 0 on old0: operators 0 to 1, loads 0 bytes, needs 82688 bytes of memory
turn 0 on old1: operators 0 to 1, loads 0 bytes, needs 82688 bytes of memory
turn 1 on old0: operators 2 to 3, loads 0 bytes, needs 82816 bytes of memory
turn 1 on old1: operators 2 to 3, loads 0 bytes, needs 82816 bytes of memory
compared:
  1 device x 4 turns, loading ahead: 226 ms
  1 device x 4 turns: 226 ms
  2 devices x 2 turns, sharing along the first dimension, loading ahead: 114 ms
  2 devices x 2 turns, sharing along the first dimension: 114 ms
estimated time: 114 ms (computing 114 ms, waiting for parts to load 0.000 ms, messages 0.110 ms), from the speeds in resource.yaml
$ dyne run aiturns --verify-single
model: 1 inferences (192 points, 1 outputs)
4 parts ran, 2 devices x 2 turns, sharing along the first dimension, loading ahead; sha256 of the final values ...
old0 to old1: 128 bytes
old1 to old0: 128 bytes
measured time: ...
the estimate ...
equal to one device bit for bit: yes
```

時間の見込みは、機器のマップの数値から計算します。自分の計算機の数値は `dyne measure` で測れます。この使い方ができるのは、ONNX モデルの推論と、熱伝導・波動・振動・気流（`lbm`）を、CPU で計算する場合です。学習とマイコンでは実装予定で、収まらないモデルは `E_INFEASIBLE_MEMORY` で止まります。長い計算は、`--save` と `--resume` で、途中から再開できます。

## ユーザー2

上記の表のうち、ユーザー2は以下のフローチャートに沿ってDyneの実行モードを選択します。

```mermaid
flowchart TB
    U2(["ユーザー2"]) --> K{"大域モデルと<br>局所モデルの構成は？"}

    K -->|"すべてAIモデル"| Q1{"元の重みを<br>引き継げる？"}
    K -->|"局所モデルの一部が<br>物理シミュレーション"| C3["AIモデルを<br>学習し直して変換"]
    K -->|"すべて<br>物理シミュレーション"| C4["計算領域の分割と<br>大域成分の追加"]

    Q1 -->|"はい"| C1["重みを引き継いで<br>変換"]
    Q1 -->|"いいえ"| C2["学習し直して<br>変換"]
    C3 --> C5["一部をソルバーに<br>差し替え"]

    C1 --> SN["Structure-Native<br>Model"]
    C2 --> SN
    C5 --> SN
    C4 --> SN

    SN --> Q2{"通信の遅れを<br>待てる？"}
    Q2 -->|"待てる"| M1["同期モード"]
    Q2 -->|"待てない"| M2["リアルタイム<br>モード"]

    M1 --> Q3{"機器が落ちたら？"}
    M2 --> Q3
    Q3 --> W1(["保存した<br>時点に戻る"]) --> H1["別の機器が<br>引き継いで続行"]
    Q3 --> W2(["近傍の値から<br>推定する"]) --> H1
    Q3 --> W3(["最初から<br>やり直す"]) --> H1
    Q3 -->|"引き継がない"| H2["残りだけで続行"]
```

### すべてAIモデル：重みを引き継ぐ

対応している ONNX モデルは2種類です。決まった辺のリストに沿ってメッセージをやり取りするネットワークと、トークンに場所がある Transformer です。頂点やトークンの場所のファイルが要ります（ここでは `places.txt`）。`--representatives 16` は、互いに離れた最初の16個の頂点どうしのつながりを、大域モデルに受け持たせる指定です。

```text
$ dyne partition models/mesh.onnx --devices device.yaml --ai-mode structure-native --convert-mode inherit --representatives 16 --places-file models/places.txt -o kept
kept: kind structure_native, 3 small models, 3 neighbour pairs, global model: on pc0, 48 edges between 16 vertices
computes in f32, the model's own format, whatever the devices' numeric
weights inherited, nothing trained; 3 rounds; to agree with the original within 1e-4 (1 + |expected|)
bytes per inference: 4032 between small models, 1152 summaries, 1152 corrections
part 0 on pc0: 52 places
part 1 on pc1: 56 places
part 2 on pc2: 61 places
$ dyne run kept --verify-single
converted model (structure_native), weights inherited: 3 small models, 3 rounds, 1 inferences
part 0 to part 1: 768 bytes per inference
part 0 to part 2: 672 bytes per inference
part 1 to part 0: 768 bytes per inference
part 1 to part 2: 576 bytes per inference
part 2 to part 0: 672 bytes per inference
part 2 to part 1: 576 bytes per inference
global model on pc0: 1152 bytes of summaries, 1152 bytes of corrections per inference from and to other devices
of the bytes between small models, for the edges of set 0 (672 edges): 4032
largest absolute value: ...
against the original model on one device: largest |got - expected| / (1 + |expected|) = ...
```

### すべてAIモデル：学習し直す

元のモデルの出力に近づくように、小モデル群と大域モデルを学習します。元のモデルの入力と出力の記録（`pairs.txt`）と、入力・出力の場所のファイル（`elements.txt`）が要ります。

```text
$ dyne partition models/field.onnx --devices device.yaml --ai-mode structure-native --convert-mode train --places 8x8 --elements-file models/elements.txt --data models/pairs.txt --metric-threshold none --max-steps 300 -o trained
trained: kind structure_native, 3 small models, 2 neighbour pairs, global model: on pc0
computes in f32, the model's own format, whatever the devices' numeric
weights trained: one_minus_relative_l2 = ...
part 0 on pc0: 22 places
part 1 on pc1: 20 places
part 2 on pc2: 22 places
$ dyne run trained --verify-single
converted model (structure_native): 3 small models, 1 steps, input from the seed 1
part 0 to part 1: 1 exchanges of 28 bytes
part 1 to part 0: 1 exchanges of 32 bytes
part 1 to part 2: 1 exchanges of 32 bytes
part 2 to part 1: 1 exchanges of 28 bytes
global model on pc0: per step 2 summaries of 4 bytes and 2 corrections of 4 bytes from and to other devices
largest absolute value: ...
equal to the same converted model on one device, every step, bit for bit: yes
```

`one_minus_relative_l2` は、学習に使わなかった記録での「1 − 相対誤差」で、1 が完全な一致です。必要な値を `--metric-threshold` で指定すると、届かない変換は失敗になります。この方法で変換したモデルは**元とは別のモデル**なので、自分のタスクで確かめてください。

### 小モデルの一部が物理シミュレーション

先に学習し直して変換し、そのあとで、小モデルを1つずつソルバーに差し替えます。差し替えられるのは、線形の方程式のソルバーです（熱伝導、波動、振動、向きのある流れ、軸ごとに違う拡散、4階の拡散）。気流（`lbm`）にも使えます。ここでは、元のモデルも熱伝導の問題です。

```console
$ dyne partition heat.toml --devices device.yaml --ai-mode structure-native --convert-mode train --data-gen seed=3,count=64 --direct-conversion forbid --metric-threshold none --max-steps 60 -o mixed
mixed: kind structure_native, 3 small models, 3 neighbour pairs, global model: on pc0
computes in f64, the devices' number format
weights trained: one_minus_relative_l2 ...
part 0 on pc0: 63 places
part 1 on pc1: 63 places
part 2 on pc2: 66 places
$ dyne replace mixed --part 0 --solver heat.toml
part 0: the small model replaced by one step of the heat solver of heat.toml; one_minus_relative_l2 ...
$ dyne run mixed --steps 1 --verify-single
converted model (structure_native): 3 small models, 1 steps, the problem's initial values
part 0 to part 1: 1 exchanges of 88 bytes
part 0 to part 2: 1 exchanges of 40 bytes
part 1 to part 0: 1 exchanges of 88 bytes
part 1 to part 2: 1 exchanges of 56 bytes
part 2 to part 0: 1 exchanges of 40 bytes
part 2 to part 1: 1 exchanges of 56 bytes
global model on pc0: per step 2 summaries of 8 bytes and 2 corrections of 8 bytes from and to other devices
largest absolute value: ...
equal to the same converted model on one device, every step, bit for bit: yes
```

### すべて物理シミュレーション

Structure-Native Model には、大域モデルを必ず1つ置きます。熱伝導・向きのある流れ・気流・波動・振動では、`--convert-mode solvers` を付けると、近傍どうしの受け渡しの過不足を補う大域モデルが加わります。同期モードでは、計算結果を変えません。リアルタイムモードでは、遅れたり失われたりした値の分を補います。

```console
$ dyne partition heat.toml --devices device.yaml --ai-mode structure-native --convert-mode solvers -o balanced
balanced: 3 parts, 3 interfaces, global component: yes
kind structure_native: the parts compute with the equation's own solver; the global model on pc0 balances what they exchange every 50 steps
its summaries and answers add 1920.0 bytes per second to the 360000.0 that the parts exchange: a split without a global model (--ai-mode exact) sends less
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
note: `dyne run --runtime` cannot go on with this split after the loss of a device: a global model that balances what the parts exchange (--convert-mode solvers) runs without --runtime only, so far
$ dyne run balanced --verify-single
problem: heat, 1500 steps, initial pattern "centre_block"
3 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
interface 0, part 0 to part 1: 1500 exchanges of 64 bytes
interface 1, part 0 to part 2: 1500 exchanges of 72 bytes
interface 0, part 1 to part 0: 1500 exchanges of 48 bytes
interface 2, part 1 to part 2: 1500 exchanges of 56 bytes
interface 1, part 2 to part 0: 1500 exchanges of 72 bytes
interface 2, part 2 to part 1: 1500 exchanges of 48 bytes
the global model on pc0 balanced what the parts exchange every 50 steps: 90 summaries, 90 answers, 0 late, 0 lost; largest change of a cell: 0e0
the whole before step 1450, as the global model saw it: total 2e1, values from 1.029620100155122e-1 to 1.0536605432491107e-1
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

ポアソン方程式には、問題を粗くした大域モデルがあり、反復の回数を減らします。

```toml poisson.toml
[problem]
kind = "poisson"
grid = [16, 12]
spacing = 0.1
dt = 1
steps = 1

[boundary]
kind = "fixed"
```

```console
$ dyne partition poisson.toml --devices device.yaml -o solve
solve: 3 parts, 3 interfaces, global component: yes
part 0 on pc0: 68 units
part 1 on pc1: 66 units
part 2 on pc2: 58 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run solve --verify-single
problem: poisson, 1 steps, initial pattern "centre_block"
solved by iteration with the global component: 363 iterations (362 sweeps), residual within the plan's tolerance: yes
equal to the same iteration on one device (363 iterations) bit for bit: yes
iterations with the global component: 363; without its correction: 569
relative L2 difference from the plain solve on one device: 1.7212929320494035e-6; within the plan's bound 1.72e-4: yes
3 parts ran 1 steps; sha256 of the final values 9c76e364601500f705b71cf7b739bf9f25bb098936ba87a38b4ea62798f3896d
interface 0, part 0 to part 1: 363 exchanges of 40 bytes
interface 1, part 0 to part 2: 363 exchanges of 80 bytes
interface 0, part 1 to part 0: 363 exchanges of 40 bytes
interface 2, part 1 to part 2: 363 exchanges of 56 bytes
interface 1, part 2 to part 0: 363 exchanges of 80 bytes
interface 2, part 2 to part 1: 363 exchanges of 56 bytes
largest absolute value: 0.051297445945135314
with a global component the comparison is the plan's residual tolerance: yes
```

### 同期モードとリアルタイムモード

ここまでの例は、すべて同期モードです。リアルタイムモードでは、どの機器も待たずに進むので、結果は1台の結果と一致しなくなります。違いの大きさは、実行の最後に表示されます。

```console
$ dyne partition heat.toml --devices device.yaml --mode realtime -o realtime
realtime: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run realtime
problem: heat, 1500 steps, initial pattern "centre_block"
mode realtime: every part goes on with the newest values that have arrived; a message arrives after its sender's computation and its path's latency
3 parts ran 1500 steps; sha256 of the final values e8b4eecd484269f5d5fee49cf5d80403810e7803249a316d4a220d7d12b8b78b
interface 0, part 0 to part 1: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.860e-5 steps)
interface 1, part 0 to part 2: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.860e-5 steps)
interface 0, part 1 to part 0: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 6.540e-5 steps)
interface 2, part 1 to part 2: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 6.540e-5 steps)
interface 1, part 2 to part 0: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.680e-5 steps)
interface 2, part 2 to part 1: 1500 sent, 1500 late, 0 lost, 1500 steps on an older value (delay 1 steps, computation 5.680e-5 steps)
number format of the one device compared with: f64
relative L2 difference of the final state from one device: 2.275174049648792e-2 (largest over the steps 2.3843706910999598e-2); within the tolerance 1e-5: NO
```

最後の行が、1台の結果との比較です。この例では、どのメッセージも1ステップ遅れて届き、違いは約2%です。熱の計算では、値が遅れても届かなくても、結果が際限なく大きくなることはなく、分割計画にもそう書かれます（`guarantees.stability`）。ただし、1台の結果との差がどこまでに収まるかは保証しません。また、失われた分を補う大域モデルを使う場合（`--ai-mode structure-native --convert-mode solvers`）は、補正が値に加わるため、この保証の対象外で、「確かめられていない」と表示します。ほかの問題では、リアルタイムモードの安定性は確かめられていないので、Dyne は警告（`W_STABILITY_UNVERIFIED`）を出します。波動方程式は、値が遅れると結果が大きくなっていくことがわかっています。

変換した AI モデルも、変換するときに同じオプションを付けると、リアルタイムモードで動きます（学習し直したもの、重みを引き継いだもの、役割ごと（`--roles-file`）や体の部位ごと（`--limbs-file`）に分けたもの）。`dyne run` は、変換した同じモデルを同期モードで動かした結果との差を表示します。通信の遅れと損失は、1台の PC の中で模擬します。自分の出力を次の入力にするモデルは、値が遅れたり失われたりしても問題がないことを示せる場合だけ「確認済み」とし、示せない場合は `--allow-unverified` を求めます。

### 大域モデルを置く機器を選ぶ

大域モデルを置く機器は、Dyne が選びます。自分で選ぶときは、機器のマップに `global_model` を書きます。`parts: false` は、小モデルを置かない機器の印です。次の例では、server が大域モデルだけを受け持ちます。

```yaml server.yaml
global_model: server
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2, server]}
devices:
  - {id: pc0, class: cpu}
  - {id: pc1, class: cpu}
  - {id: pc2, class: cpu}
  - {id: server, class: cpu, parts: false}
```

```console
$ dyne partition heat.toml --devices server.yaml --ai-mode structure-native --data-gen seed=3,count=64 -o placed
placed: kind structure_native, 3 small models, 3 neighbour pairs, global model: on server
computes in f64, the devices' number format
weights cut out of the Jacobian: one_minus_relative_l2 = ...
part 0 on pc0: 63 places
part 1 on pc1: 63 places
part 2 on pc2: 66 places
```

`parts: false` と書いて `global_model` に書かない機器には、何も計算させません（状態を表示するだけの PC など）。どちらの設定もポアソン方程式で使えます。`parts: false` は、どの分割でも使えます。

### 機器が落ちたとき

`runtime.yaml` は、ステップ100で機器 `pc1` を止める指定です。故障は模擬で、`pc1` の値は実際に消えます。残るのは、ほかの機器がすでに受け取っていた値だけです。

```yaml runtime.yaml
version: 1
events:
  - {step: 100, stop_device: pc1}
```

**保存した時点に戻る：**

```console
$ dyne partition heat.toml --devices device.yaml --recovery rollback -o saved
saved: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; the state is saved every 100 steps
$ dyne run saved --runtime runtime.yaml --verify-single
2 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
self-healing: 1 switches, 1 rewrites of resource.yaml, 1501 steps computed
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

**近傍の値から推定する。** 計算をやり直さずに続けるので、結果は近似になります（警告 `W_DEGRADED`）。

```console
$ dyne partition heat.toml --devices device.yaml --recovery reconstruct -o estimated
estimated: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; the state of a lost part is made up from its neighbours
$ dyne run estimated --runtime runtime.yaml
2 parts ran 1500 steps; sha256 of the final values a3f6abcf904f39c4f02cac8f6cb172ab9e497c4cd63d135473ae1948e4071589
self-healing: 1 switches, 1 rewrites of resource.yaml, 1500 steps computed
```

**最初からやり直す**（デフォルト）：

```console
$ dyne partition heat.toml --devices device.yaml -o again
again: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run again --runtime runtime.yaml --verify-single
2 parts ran 1500 steps; sha256 of the final values 4b479ad30dda97c7dc63a74441ea51578e934a36c90c6f16cb16f6d744ac50c0
self-healing: 1 switches, 1 rewrites of resource.yaml, 1601 steps computed
largest absolute value: 0.10525668112312772
equal to one device bit for bit: yes
```

**引き継がない。** ほかの機器は、`pc1` から最後に受け取った値を使って、そのまま続けます。`pc1` が受け持っていた点は計算されなくなり、どの点かが表示されます（`W_DEGRADED`）。

```console
$ dyne partition heat.toml --devices device.yaml --on-loss go_on -o alone
alone: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 62 units
part 1 on pc1: 70 units
part 2 on pc2: 60 units
nobody takes over what a lost device computes (--on-loss go_on): no fallback plans were made and no state is saved, its neighbours go on with its last values, and it computes its parts again when it is back
$ dyne run alone --runtime runtime.yaml
2 of 3 parts ran 1500 steps; sha256 of the values at the end, some of them old, 53d87da60ac1b315e947be33e913ee2288726ffd03068c466d91f627acdbde31
not computed from step 101 to the end, and not taken over: places 11 to 15, ...
part 0 on pc0, plan from step 0: 0 steps not computed, 1399 steps on an older value
part 1 on pc1, plan from step 0: 1399 steps not computed, 0 steps on an older value
part 2 on pc2, plan from step 0: 0 steps not computed, 1399 steps on an older value
self-healing: 0 switches, 1 rewrites of resource.yaml, 1500 steps computed
```

この使い方ができるのは、熱伝導・波動・振動・気流・流れによる輸送・ポアソン方程式と、学習し直して変換したモデルです。変換したモデルでは、`runtime.yaml` に `on_loss: go_on` と書きます。重みを引き継いで変換した AI モデルの自己修復は限られています。メッセージをやり取りするネットワークは、残った機器で部分を分け直して続けられます。Transformer と、役割ごとに分けたモデルは、まだ続けられません。

## マイコン

マップで `class: mcu` と書いた機器には、物理シミュレーションの担当部分が WebAssembly のモジュールとして出力されます。例は [`dyne` コマンドの手引き](guide/split-with-dyne.md#6-put-a-part-on-a-microcontroller)（英語）にあります。ポアソン方程式と、学習し直して変換したモデルのファイルも、`boards/` に出力します。大域モデルは計算機で動かします。Dyne はファイルに必要なメモリを数え、マイコンのメモリが足りなければ止まります。どれも、確認は1台の PC の中で、部分に分けてメッセージを受け渡しながら行いました。マイコンの実機で動かすことは、実装中です。
