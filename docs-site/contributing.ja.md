# Contributing（開発への参加）

Issue とプルリクエストを歓迎します。日本語でも英語でもかまいません。詳しくは [CONTRIBUTING.md](https://github.com/physical-edge-native/dyne/blob/main/CONTRIBUTING.md)（英語）を読んでください。

## コードを変更する

作業は GitHub の Issue から始め、`<Issue番号>-<短い英語の説明>` という名前のブランチで進めます。Linux・macOS・Windows の自動テスト（CI）がすべて通ったら、プルリクエストでマージします。

- **初めての方：** [good first issue](https://github.com/physical-edge-native/dyne/labels/good%20first%20issue) の中から選び、始める前に Issue にコメントしてください。
- **テスト：** `bash scripts/ci-check.sh` で、CI と同じ確認を実行できます。初回は、4コアの計算機で23分かかりました。テストを1つだけ動かすには `cargo test --release -p <crate> --test <name>` を使います。
- **計算結果はビット単位で比べます。** 数値が変わる変更は、意図したもので、説明がある場合を除いて、誤りとして扱います。
- **AI のコーディングアシスタント**を使ってもかまいません。使ったことをプルリクエストに書いてください。

## 質問・アイデア・不具合

- **使い方の質問：** GitHub Discussions の [Q&A](https://github.com/physical-edge-native/dyne/discussions/categories/q-a)
- **新しい機能のアイデア：** [Ideas](https://github.com/physical-edge-native/dyne/discussions/categories/ideas)
- **Dyne で作ったもの・試したこと：** [Show and tell](https://github.com/physical-edge-native/dyne/discussions/categories/show-and-tell)
- **不具合：** [Issue](https://github.com/physical-edge-native/dyne/issues) を立ててください。
