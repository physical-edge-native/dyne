//! The operators an ONNX model uses, and whether Dyne supports them (issue #561).
//!
//!     dyne-onnx-ops MODEL.onnx
//!     dyne-onnx-ops --supported
//!
//! Prints one line per operator, sorted by name: `<operator>\t<count>\t<supported|unsupported>`, and exits with
//! status 0 if every operator is supported. If any is not, nothing is printed on standard output; one line of JSON
//! goes to standard error, `{"code":"E_UNSUPPORTED_OP","message":"…","details":{"ops":[…]}}`, listing every
//! unsupported operator with its count and its first node, and the exit status is 1. A file that is not an ONNX
//! model gives `E_BAD_INPUT` in the same form.
//!
//! `--supported` prints the supported operators, one per line, sorted.
//!
//! Only the list of nodes is read (`dyne_split::onnx_ops`), not the weights. `scripts/onnx_import.py` runs this
//! before it converts a model.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::error::SplitError;
use dyne_split::onnx_ops::{check_supported, SUPPORTED_OPS};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("dyne-onnx-ops MODEL.onnx | --supported");
        return;
    }
    if args.len() == 1 && args[0] == "--supported" {
        for op in SUPPORTED_OPS {
            println!("{op}");
        }
        return;
    }
    if args.len() != 1 {
        SplitError::bad_input("command line", "usage: dyne-onnx-ops MODEL.onnx | --supported").exit();
    }
    match check_supported(&args[0]) {
        Ok(coverage) => print!("{}", coverage.to_text()),
        Err(e) => e.exit(),
    }
}
