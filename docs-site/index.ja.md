# Dyne

Dyneは以下を提供するRustライブラリです。

- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**より安価な GPU** で並列実行/キュー実行（実装予定）できるモデルやSubdomain Solver（領域分割法（Domain Decomposition Method: DDM）で分けた部分領域ごとのソルバー）へ分割する。
- GPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**CPU** で並列実行/キュー実行（実装予定）できるモデルやSubdomain Solverへ分割する。
- CPU が必要な Physical AI モデルの学習・推論タスク/物理シミュレーションと使用可能な機器のマップを受け取り、**マイコン**で並列実行/キュー実行（実装予定）できるモデルやSubdomain Solverへ分割する。
- 上記で出力されたモデルやSubdomain Solverを実行する、GPU（実装中）/CPU/マイコン（実装中）向けのランタイムを提供する。

!!! note "いま動くもの"
    このドキュメントで「実装予定」「実装中」と書いていないものは、1台の PC の中で、マップに書いた機器を Dyne が模擬して動きます。詳しくは [Status and limits](status.md) を参照してください。

## もしあなたが：

1. **学習や推論に高価なGPUを要求するPhysical AI モデルや物理シミュレーションを、手元の機器で学習・推論・計算実行し、正確な結果を得たいユーザーなら：** [Quickstart](quickstart.md) タブを参照してください。
2. **Physical AI モデルを、性能をできるだけ落とさずに現場のCPU/マイコン/既存IoTデバイスに配布できるサイズへ分割したい/Physical AI 実機を、あなたが住んでいる部屋や職場へ進入させ、最終的には現場を自律稼働させたいユーザーなら：** [現場の自律稼働](autonomous-sites.md) タブを参照してください。こちらは現在このプロジェクトの中核として開発を進めていますが、まだ途上にあります。Physical AI を可能な限り低コストで現場に導入し現場を自律稼働させるために提案するPhysical-Edge Native Architectureと、それに対応するPhysical AI モデルアーキテクチャ（[Structure-Native Model](structure-native-model.md)）を説明し、私たちがどのような段階にあるかをクリアに説明します。

**部屋のデジタルツインをお探しですか？** 別のリポジトリ [biot](https://github.com/physical-edge-native/biot) に移りました。

ソースコード：[github.com/physical-edge-native/dyne](https://github.com/physical-edge-native/dyne)。引用には、全版共通の DOI [10.5281/zenodo.24241009](https://doi.org/10.5281/zenodo.24241009) を使ってください。
