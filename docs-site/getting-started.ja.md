---
en_base: 898a2a6
en_base_date: 2026-11-21
---
# はじめる（機材なし）

!!! note "この日本語のページについて"
    英語版の [Getting started](https://physical-edge-native.github.io/dyne/getting-started/)（2026-11-21、
    コミット `898a2a6`）をもとにした訳です。英語版が正本で、内容が食い違うときは英語版が正しいとします。
    この訳は AI アシスタント（Claude Code）が作り、メンテナが確認します。

必要なものは、Rust（stable 版）と、WebAssembly 向けにビルドするためのターゲット `wasm32-unknown-unknown` です。

```sh
git clone https://github.com/physical-edge-native/dyne.git
cd dyne
rustup target add wasm32-unknown-unknown
# 1次元の熱伝導方程式を解く計算部品を、WebAssembly のモジュールとしてビルドする
cd crates/heat1d-actor && cargo build --release --target wasm32-unknown-unknown && cd ../..
# シミュレータの中の16台の機器に分けて解き、1台で解いた結果と比べる
cd crates/dyne-sim && cargo run --release -- \
  --wasm ../heat1d-actor/target/wasm32-unknown-unknown/release/heat1d_actor.wasm \
  --nodes 16 --points 65 --steps 2000
```

期待される結果は `RESULT: PASS (bit-exact)` です。分けて解いた結果が、1台で解いた結果とビット単位まで同じ
（ビット一致）だった、という意味です。シミュレータは決定的で、同じ入力からは Linux・macOS・Windows のどれでも同じ
出力が得られます。CI（変更のたびに自動で走る検査）が実行する検査の全体は `scripts/ci-check.sh` です。
