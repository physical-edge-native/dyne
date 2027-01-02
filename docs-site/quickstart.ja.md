# Quickstart（クイックスタート）

あなたが以下のような問題を抱えているなら、この Quickstart と [実行モード](modes.md) タブを読むことで、あなたのペインを解消できます：「学習や推論に高価なGPUを要求するPhysical AI モデルや物理シミュレーションを、手元の機器で学習・推論・計算実行し、正確な結果を得たい」

まず、[Install](install.md) タブの通りにインストールを完了してください。

## Dyne がすること

Dyneは以下を提供するRustライブラリです。

- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、より安価な GPU で並列実行/キュー実行できるモデルやSubdomain Solver（領域分割法（Domain Decomposition Method: DDM）で分けた部分領域ごとのソルバー）へ分割する。
- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、CPU で並列実行/キュー実行できるモデルやSubdomain Solverへ分割する。
- CPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、マイコンで並列実行/キュー実行（実装予定）できるモデルやSubdomain Solverへ分割する。
- 上記で出力されたモデルやSubdomain Solverを実行する、GPU（実装中）/CPU/マイコン（実装中）向けのランタイムを提供する。

Dyneは以下のような特徴をもちます。

- **並列、キュー、その組み合わせ。** Dyneによって分割したモデルやSubdomain Solverは、複数のGPU/CPU/マイコンで並列して学習・推論を実行できる。また、同じGPU/CPU/マイコンのキューに入れて逐次計算する使い方もできる。両方を組み合わせることもできる。例えば、モデルを12個に分割し、4台のGPUに3個ずつ割り当て、各GPUが担当の3個を順番に計算する。（推論と、熱伝導・波動・振動・気流では、`--parts` で使える。学習とマイコンでは実装予定で、1台の機器に1つの部分を割り当てる。）
- **機器のマップ。** device.yamlファイルから、使用可能なデバイスの情報を受け取り、resource.yamlにパースして、分割の参考にします。ユーザーは device.yaml を埋める必要があります。具体的には以下の情報を受け取り、空欄があればデフォルト値で埋めます：無線・有線ネットワークの一覧と、各ネットワークに属するデバイスの一覧、ネットワークの帯域と強度。各デバイスの計算の速度、メモリの大きさ、ざっくりとした物理的位置関係、デバイスがアクセスできるセンサーの種類。
- **自己修復性。** 運用中に、resource.yamlから状況が変化することがあります：使用可能なデバイスが落ちる、位置関係の大幅な変化など。この変化に対して、Dyneはresource.yamlを編集することで自己修復性を持ちます。また、ユーザーも、実行中に適宜device.yamlを修正することができます。Dyneは一定間隔（指定しなければ1秒）でdevice.yamlをポーリングして確認します。
- **数値計算上の安定性の保証（限定的）。** DyneからアウトプットされたモデルやSubdomain Solverの実行時の数値計算上の安定性を、限られた条件のもとで保証します。何を保証し、何を保証しないかは、[Status and limits](status.md#数値計算上の安定性) タブを参照してください。

## 例：70 GB を超えるメモリが要るロボットのモデル

自分のロボットのデータで π0 を追加学習したいが、70 GB 超の GPU は買えない、という状況を考えます（70 GB 超は、モデル全体を追加学習する場合の条件として [π0 の作者が示している値](https://github.com/Physical-Intelligence/openpi#requirements)です）。この場合、あなたが持っているデバイスに応じてモデルを分割して、学習または推論を行います。

!!! warning "いまできること"
    このようなモデルを、下のマップに合わせて分割できます。ただし、分割した部分は、いまは**1台の PC の CPU の上で、機器を模擬して**動きます。GPU での計算は実装中で、複数の計算機に配る動かし方は、1台の計算機の中でだけ確かめています。π0 は、この方法で、8 GB の機器6台（模擬）に分割し、推論と、学習の1ステップを動かしました。この実行では、各機器が持つ量と送る量を数えただけで、部分ごとにメモリを分けた計算はまだ行っていません（[実行で確かめていること](status.md#1台の-pc-での実行で確かめていること)）。これは分割の確認で、計算は遅く、π0 の追加学習を実用できる段階ではありません（[Status and limits](status.md#速さ)）。

### 手順1：持っている機器を書く

`device.yaml` というファイルを作ります。4つの例を示します（すべて試せるように、ファイル名を変えてあります）。

**1. 8 GB の GPU が6台。**（6台持っている人は少ないと思いますが、実装が進めば、この数は2〜3台まで減らせます。）

```yaml six-gpus.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [gpu0, gpu1, gpu2, gpu3, gpu4, gpu5]}
devices:
  - {id: gpu0, class: gpu, memory_bytes: 8589934592}
  - {id: gpu1, class: gpu, memory_bytes: 8589934592}
  - {id: gpu2, class: gpu, memory_bytes: 8589934592}
  - {id: gpu3, class: gpu, memory_bytes: 8589934592}
  - {id: gpu4, class: gpu, memory_bytes: 8589934592}
  - {id: gpu5, class: gpu, memory_bytes: 8589934592}
```

**2. CPU しかない PC が数台。** ここでは、メモリ 16 GB の PC が3台です。

```yaml cpus.yaml
networks:
  - {id: lan, kind: wired, bandwidth_bps: 1000000000, devices: [pc0, pc1, pc2]}
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
  - {id: pc1, class: cpu, memory_bytes: 17179869184}
  - {id: pc2, class: cpu, memory_bytes: 17179869184}
```

**3. 8 GB の GPU が1台のみ。**

```yaml one-gpu.yaml
devices:
  - {id: gpu0, class: gpu, memory_bytes: 8589934592}
```

**4. CPU しかない PC が1台のみ。**

```yaml one-cpu.yaml
devices:
  - {id: pc0, class: cpu, memory_bytes: 17179869184}
```

機器が1台の場合（3と4）、メモリに収まるモデルは、分割せずにそのまま動きます。収まらないモデルは、エラー `E_INFEASIBLE_MEMORY` で止まり、必要な量と使える量を示します。推論なら、`--parts auto` を付けると[部分ごとに順番に計算](modes.md#機器の数より多い部分に分ける)します。学習では実装予定です。

`memory_bytes` の単位はバイトです（8589934592 は 8 GiB）。同じネットワークに書いた機器どうしは通信できます。書かなかった項目はデフォルト値で埋まります。**デフォルト値は切りのよい仮の値で、測った値ではありません。**速さが大事なら、`flops`（1秒あたりの演算の回数）と `bandwidth_bps`（1秒あたりのビット数）を書いてください。

### 手順2：モデルを分割する

π0 のパラメータは約33億個あるので、まず小さなモデルでコマンドを試してください。このリポジトリには、ロボットの歩行の制御モデルくらいの大きさの、重みが乱数のネットワークがあります。マップを置いたフォルダにコピーします。

```sh
cp path/to/dyne/crates/split-actor/models/test-67-48-48-8.dynm policy.dynm
```

GPU 6台で推論する場合：

```console
$ dyne partition policy.dynm --devices six-gpus.yaml -o inference
inference: 6 parts, 15 interfaces, global component: none
part 0 on gpu0: 36 units
part 1 on gpu1: 20 units
part 2 on gpu2: 36 units
part 3 on gpu3: 36 units
part 4 on gpu4: 21 units
part 5 on gpu5: 22 units
fallback plans for the loss of a device: 6 of 6, in fallback/; one inference leaves no state to save for the next
```

PC 3台で学習する場合：

```console
$ dyne partition policy.dynm --devices cpus.yaml --task train -o training
training: 3 parts, 3 interfaces, global component: none
part 0 on pc0: 100 units
part 1 on pc1: 34 units
part 2 on pc2: 37 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
```

自分のモデルは、ONNX 形式のファイルにして、`policy.dynm` の代わりに `model.onnx` を渡します。`dyne onnx-coverage model.onnx` で、モデルの中のオペレータと、Dyne が対応しているかどうかを一覧できます。`{"code":"W_...` で始まる行は警告で、分割は行われています。

### 手順3：動かす

分割されたモデルは、`dyne run` で、Dyne のランタイムで動かすことができます。`--verify-single` を付けると、モデル全体を1台でも計算して、結果を比べます。PC に載らない大きなモデルでは外してください。

```console
$ dyne run training --steps 3 --verify-single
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

最後の行は、3台で学習した結果が、1台で学習した結果とビット単位で一致したことを示します。この実行では、各機器が自分の値だけを持ち、ほかの値はメッセージとしてだけ受け取ります。パラメータの更新は1か所で計算します。ほかのモデルについては、[実行で確かめていること](status.md#1台の-pc-での実行で確かめていること)を参照してください。ここでは、入力と目標の値を乱数で作っています。推論に自分の入力を使うときは、入力を置いたフォルダを `--inputs` で指定します。

物理シミュレーションも、同じ2つのコマンドで分割して動かします。モデルの代わりに、小さなテキストファイルを渡します。例は [`dyne` コマンドの手引き](guide/split-with-dyne.md)（英語）にあります。

## 適切なモードを選ぶ

次のフローチャートをたどってください。部分を順番に計算できるのは、推論と物理シミュレーションです。学習では実装予定です。それぞれの道のコマンドは、[実行モード](modes.md#ユーザー1)タブにあります。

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
