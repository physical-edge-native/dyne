# Dyne

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24241009.svg)](https://doi.org/10.5281/zenodo.24241009)

[English](README.md) | 日本語

Dyneは以下を提供するRustライブラリです。

- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**より安価な GPU** で並列実行/キュー実行できるモデルやSubdomain Solver（領域分割法（Domain Decomposition Method: DDM）で分けた部分領域ごとのソルバー）へ分割する。
- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**CPU** で並列実行/キュー実行できるモデルやSubdomain Solverへ分割する。
- CPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**マイコン**で並列実行/キュー実行（実装予定）できるモデルやSubdomain Solverへ分割する。
- 上記で出力されたモデルやSubdomain Solverを実行する、GPU（実装中）/CPU/マイコン（実装中）向けのランタイムを提供する。

いま動くもの・まだ動かないものは「[実装状況](#実装状況)」にまとめています。

## もしあなたが：

1. **学習や推論に高価なGPUを要求するPhysical AI モデルや物理シミュレーションを、手元の機器で学習・推論・計算実行し、正確な結果を得たいユーザーなら：** ドキュメントの [Quickstart](https://physical-edge-native.github.io/dyne/ja/quickstart/) タブを参照してください。
2. **Physical AI モデルを、性能をできるだけ落とさずに現場のCPU/マイコン/既存IoTデバイスに配布できるサイズへ分割したい/Physical AI 実機を、あなたが住んでいる部屋や職場へ進入させ、最終的には現場を自律稼働させたいユーザーなら：** [現場の自律稼働](https://physical-edge-native.github.io/dyne/ja/autonomous-sites/) タブを参照してください。こちらは現在このプロジェクトの中核として開発を進めていますが、まだ途上にあります。Physical AI を可能な限り低コストで現場に導入し現場を自律稼働させるために提案するPhysical-Edge Native Architectureと、それに対応するPhysical AI モデルアーキテクチャ（[Structure-Native Model](https://physical-edge-native.github.io/dyne/ja/structure-native-model/)）を説明し、私たちがどのような段階にあるかをクリアに説明します。

## インストール

[Rust](https://rustup.rs/)（stable）と Git が必要です。Linux・macOS・Windows で動きます。

```sh
rustup target add wasm32-unknown-unknown   # マイコンに置く部分を作るときだけ必要
git clone https://github.com/physical-edge-native/dyne.git
cd dyne
cargo install --path crates/dyne-split --bin dyne
```

ビルドには数分かかります。`dyne` というコマンドが1つ入ります。詳しくは [Install](https://physical-edge-native.github.io/dyne/ja/install/) タブへ。

## 短い例

熱のシミュレーションを3台の計算機に分割し、1台で計算した結果と一致するかを確かめます。3台はあなたの PC の上で模擬するので、ほかの機器は要りません。小さなファイルを2つ書きます。

`heat.toml`（何を計算するか）：16 x 12 点の板の中を熱が広がる問題です。

```toml heat.toml
[problem]
kind = "heat"
grid = [16, 12]
spacing = 0.1       # メートル
dt = 0.001          # 秒
steps = 1500

[coefficients]
alpha = 0.5         # 平方メートル毎秒
```

`device.yaml`（使用可能な機器のマップ）：書かなかった項目（計算の速度、メモリ、帯域など）はデフォルト値で埋まります。デフォルト値は切りのよい仮の値で、測った値ではありません。

```yaml device.yaml
networks:
  - {id: lan, kind: wired, devices: [desk, lab, shelf]}
devices:
  - {id: desk, class: cpu}
  - {id: lab, class: cpu}
  - {id: shelf, class: cpu}
```

分割して、実行します。

```console
$ dyne partition heat.toml --devices device.yaml -o out
out: 3 parts, 3 interfaces, global component: none
part 0 on desk: 62 units
part 1 on lab: 70 units
part 2 on shelf: 60 units
fallback plans for the loss of a device: 3 of 3, in fallback/; no state is saved (--recovery rollback saves it)
$ dyne run out --verify-single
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

最後の行は、分割して計算した結果が、1台で計算した結果とビット単位で一致したことを示します。この実行でわかるのは計算した値と送ったバイト数で、実際の機器でかかる時間ではありません。

ニューラルネットワークも `dyne partition model.onnx --devices device.yaml -o out` で同じように分割できます（推論。学習は `--task train` を付けます）。

## 実装状況

研究段階の試作（v0.x）です。インターフェースは予告なく変わります。GPU・CPU・マイコンのマップに合わせた分割と、CPU 向けのランタイムは動きます。**次のものは、まだできていません。**

- **GPU 向けのランタイム：実装中。** GPU 向けにモデルやシミュレーションを分割することはできますが、分割した部分を GPU で計算することはまだできません。
- **マイコン向けのランタイム：実装中。** このリポジトリの以前のソルバーは ESP32 で動いていて、最大16台に分割しても PC とビット単位で一致しました。`dyne` コマンドが出力する部分と、Structure-Native Model の小モデルは、まだマイコンで動かした実績がありません。
- **複数の計算機での動作：1台の計算機の中でだけ確認。** `dyne run --on` で、推論と一部の物理シミュレーションの部分を複数の計算機に配って動かせます。確認は、1台の PC の中で複数のプロセスを動かして行いました。実際の2台の計算機では、まだ動かしていません。ほかの実行で部分どうしをどこまで切り離しているかは、[Status and limits](https://physical-edge-native.github.io/dyne/ja/status/#1台の-pc-での実行で確かめていること) タブにあります。
- **機器の数より多い部分への分割（キュー実行）と、並列実行との組み合わせ：学習とマイコンでは、まだ使えません。** ONNX モデルの推論と、熱伝導・波動・振動・気流では、CPU で使えます（`--parts`）。
- **数値計算上の安定性の保証は、限定的です。** 時間刻みの条件がわかっている物理シミュレーションを同期モードで動かす場合は、実行の前に条件を確かめ、満たさない時間刻みを受け付けません。遅れた値を待たないリアルタイムモードでは、一般には安定性を保証できません。分割ごとに何が保証されるかは、出力される計画（`plan.json`）に書かれます。

詳しくは [Status and limits](https://physical-edge-native.github.io/dyne/ja/status/) タブへ。多数の機器に分割して動かすほうが、中央の計算機や GPU より優れている、という主張はしません。

## ドキュメント

ドキュメントは <https://physical-edge-native.github.io/dyne/ja/> にあります（日本語・英語）。[実行モード](https://physical-edge-native.github.io/dyne/ja/modes/) タブに、使い方ごとのコマンドがあります。リポジトリの中の手引き（英語）の一部：

- [`dyne` コマンドの手引き](docs/en/split-with-dyne.md)：小さなファイル2つで問題を分割する、マイコンに置く部分を作る、実行中に機器が落ちる、ニューラルネットワークの分割、エラーの一覧
- [自分のモデルを分割する手引き](docs/en/split-your-own-model.md)（Rust で書いたモデル）
- [自分のソルバーを書くチュートリアル](docs/en/tutorial.md)
- [ハードウェアの手引き](docs/en/hardware.md)（ESP32、以前のソルバー）

質問やアイデアは [GitHub Discussions](https://github.com/physical-edge-native/dyne/discussions) へどうぞ。

**部屋のデジタルツインをお探しですか？** 距離センサーから部屋の形を写し取る機能（Dyne の使い方の1つ）は、別のリポジトリ [biot](https://github.com/physical-edge-native/biot) に移りました。

## コントリビューション

Issue とプルリクエストを歓迎します（日本語でも英語でもかまいません）。[CONTRIBUTING.md](CONTRIBUTING.md) を読んでください。
`bash scripts/ci-check.sh` で、機材なしの回帰テスト全体を、CI（Linux・macOS・Windows）と同じように実行できます。

## このソフトウェアの開発について

何を作るかと、なぜ作るかは作者が決めています。実装の多くは AI のコーディングアシスタント（Anthropic Claude）が書いています。すべての変更は、マージの前に CI の回帰テストで確かめています。

## 記事・発表

- 2026-12-05: [分散・エッジ環境で物理モデルを並列実行するライブラリDyneの紹介](https://qiita.com/gunjou-like/items/ae5adaf86567974e9847)（gunjou-like、Qiita）

## 引用

[CITATION.cff](CITATION.cff) を参照してください。

## 謝辞

本プロジェクトは、IPA の未踏IT人材発掘・育成事業（2026年度）の支援を受けています。

## ライセンス

[Apache License 2.0](LICENSE-APACHE) または [MIT ライセンス](LICENSE-MIT) の、どちらかを選んで利用できます。
あなたがこのリポジトリへの取り込みを意図して提出したコントリビューションは、別に明記しない限り、追加の条件なしに、上記の二重ライセンスで提供されるものとします（正文は英語版の README です）。
