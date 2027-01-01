# Install（インストール）

Linux・macOS・Windows で動きます。[Rust](https://rustup.rs/)（stable）と Git が必要です。

```sh
rustup target add wasm32-unknown-unknown   # マイコンに置く部分を作るときだけ必要
git clone https://github.com/physical-edge-native/dyne.git
cd dyne
cargo install --path crates/dyne-split --bin dyne
```

ビルドには数分かかります。`dyne` コマンドは Cargo のフォルダ（`~/.cargo/bin`）に入ります。このフォルダは、rustup が `PATH` に加えています。次のコマンドで確かめてください。

```sh
dyne --help
```

WebAssembly のターゲットを後から加えたときは、最初のブロックの最後の行を `--force` を付けてもう一度実行してください。マイコン用のソルバーは、コマンドの中に組み込まれるためです。

## ほかに必要になるもの

| やりたいこと | 必要なもの |
|---|---|
| PyTorch などで作ったモデルを分割する | ONNX 形式のファイル。書き出しと確認には、Python と `numpy`・`onnx`・`onnxruntime` を使います |
| Dyne が対応していないオペレータを含むモデルを動かす | `--features onnxruntime` を付けたビルドと、`onnx`・`onnxruntime` の入った Python。そのオペレータは ONNX Runtime が計算します |
| Python から Dyne を使う | リポジトリの `python/dyne` にあるパッケージ（`dyne` コマンドを呼び出します） |
| ソルバーを書く、シミュレータ・回帰テスト・ESP32 を使う | [詳しいインストールの手引き](guide/installation.md)（英語） |

crates.io と PyPI には、まだ登録していません。次は [Quickstart](quickstart.md) へ進んでください。
