//! Computing the parts of a divided model on a GPU (issue #569; `docs/design/2027-01-01-gpu-backend.md`).
//!
//! `dyne-split` says which device computes which elements of a model. This crate computes them somewhere else than in
//! Dyne's own arithmetic:
//!
//! 1. [`parts::write`] writes what each device computes between two exchanges as one ONNX file ([`parts::Piece`]).
//! 2. A [`Backend`] computes such a file: [`cpu::DyneCpu`] with Dyne's own arithmetic, the reference; `ort::OrtBackend`
//!    (Cargo feature `onnxruntime`, off by default) with ONNX Runtime on a GPU or on the CPU.
//! 3. [`session::Session`] runs the pieces in their order, hands the values on between them, and says how the result
//!    agrees with the CPU ([`Agreement`]).
//!
//! **Physics simulation.** The built-in heat, wave and vibration solvers have a kernel of Dyne's own instead of an ONNX
//! file: [`stencil::Stencil`] is a problem as the kernel reads it, whole or in parts, and `kernels::KernelRunner` (Cargo
//! feature `cuda`, off by default) computes its steps.
//!
//! **What is promised.** With [`cpu::DyneCpu`] the pieces give the bits of the undivided model: the files say exactly what
//! the model says. Any other backend adds in an order of its own, so its result agrees with the CPU **within a tolerance
//! and never bit for bit**, whatever a single run shows. [`Agreement::record`] writes that into a plan.
//!
//! **Limits.** Inference of neural networks read from ONNX files, no training. While a piece is
//! written, the weights of one operator at a time are held as 64-bit numbers, and the file itself. What [`parts`] cannot write is an error that names it.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

pub mod backend;
pub mod cpu;
pub mod engine;
mod lower;
pub mod models;
mod onnx;
#[cfg(feature = "onnxruntime")]
pub mod ort;
#[cfg(feature = "cuda")]
pub mod kernels;
pub mod parts;
pub mod session;
pub mod stencil;
#[cfg(any(feature = "onnxruntime", feature = "cuda"))]
mod worker;

pub use backend::{Agreement, Backend, PieceId};
