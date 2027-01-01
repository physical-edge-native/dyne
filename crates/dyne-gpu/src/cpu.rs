//! Dyne's own arithmetic on the CPU as a backend: the reference.

use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::Tensor;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun;

use crate::parts::Piece;
use crate::{Agreement, Backend, PieceId};

/// Reads each piece back from its ONNX file and computes it with [`dyne_split::oprun::infer`]: the same operations in
/// the same order as in the undivided model, so the same bits.
#[derive(Default)]
pub struct DyneCpu {
    pieces: Vec<Option<OpGraph>>,
}

impl DyneCpu {
    pub fn new() -> DyneCpu {
        DyneCpu::default()
    }
}

impl Backend for DyneCpu {
    fn device(&self) -> String {
        "CPU, Dyne's own arithmetic (one thread)".to_string()
    }

    fn plan_name(&self) -> Option<String> {
        None
    }

    fn agreement(&self, _format: Format) -> Agreement {
        Agreement::BitExact
    }

    fn load(&mut self, piece: &Piece) -> SplitResult<PieceId> {
        self.pieces.push(Some(OpGraph::from_onnx(&piece.onnx, &[])?));
        Ok(self.pieces.len() - 1)
    }

    fn run(&mut self, piece: PieceId, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        let g = self.pieces.get(piece).and_then(Option::as_ref).ok_or_else(|| SplitError::bad_input("piece", format!("no piece {piece} is loaded")))?;
        oprun::infer(g, inputs)
    }

    fn unload(&mut self, piece: PieceId) -> SplitResult<()> {
        self.pieces.get_mut(piece).and_then(Option::take).map(drop).ok_or_else(|| SplitError::bad_input("piece", format!("no piece {piece} is loaded")))
    }
}
