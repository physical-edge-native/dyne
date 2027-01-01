# Contributing

Issues and pull requests are welcome, in English or Japanese. [CONTRIBUTING.md](https://github.com/physical-edge-native/dyne/blob/main/CONTRIBUTING.md) has the details.

## Changing the code

Work starts from a GitHub issue, goes to a branch named `<issue>-<short-description>`, and is merged through a pull request when the checks (CI) on Linux, macOS and Windows are green.

- **First contribution?** Look at the [good first issues](https://github.com/physical-edge-native/dyne/labels/good%20first%20issue), and comment on the issue before you start.
- **Checks.** `bash scripts/ci-check.sh` runs what CI runs. The first run took 23 minutes on a computer with four cores. For one test: `cargo test --release -p <crate> --test <name>`.
- **Results are compared bit for bit.** A change in a number counts as a fault unless it is intended and explained.
- **AI coding assistants** may be used; say so in the pull request.

## Questions, ideas and bugs

- **Questions** about using Dyne: [Q&A](https://github.com/physical-edge-native/dyne/discussions/categories/q-a) in GitHub Discussions.
- **Ideas** for new features: [Ideas](https://github.com/physical-edge-native/dyne/discussions/categories/ideas).
- **Something you built or tried** with Dyne: [Show and tell](https://github.com/physical-edge-native/dyne/discussions/categories/show-and-tell).
- **Bugs**: open an [issue](https://github.com/physical-edge-native/dyne/issues).
