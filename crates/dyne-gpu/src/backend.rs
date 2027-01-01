//! What computes a part, and how its result agrees with the CPU.

use dyne_split::error::SplitResult;
use dyne_split::num::Format;
use dyne_split::onnx_run::Tensor;
use dyne_split::plan::PartitionPlan;
use dyne_split::rational::Rational;

use crate::parts::Piece;

/// The number a backend gives a piece it has loaded.
pub type PieceId = usize;

/// Something that computes pieces of a model. A piece is loaded once and then computed as often as wanted.
pub trait Backend {
    /// The device and the program, for reports.
    fn device(&self) -> String;

    /// The word a plan records for it, for example `onnxruntime-cuda`; `None` for Dyne's own arithmetic.
    fn plan_name(&self) -> Option<String>;

    /// How its results agree with Dyne's own arithmetic on the CPU, for a model in `format`.
    fn agreement(&self, format: Format) -> Agreement;

    fn load(&mut self, piece: &Piece) -> SplitResult<PieceId>;

    /// Computes a loaded piece: `inputs[k]` are the elements of `piece.inputs[k]`, and the result holds those of
    /// `piece.outputs`, in that order, as tensors of one dimension.
    fn run(&mut self, piece: PieceId, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>>;

    /// Gives back the memory a piece takes. Its number is not used again.
    fn unload(&mut self, piece: PieceId) -> SplitResult<()>;
}

/// How a result agrees with Dyne's own arithmetic on one CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agreement {
    BitExact,
    /// `|got - cpu| <= t * (1 + |cpu|)` for every number.
    Within(Rational),
}

impl Agreement {
    /// The tolerance for a runtime that is not Dyne's own. In 32 bits it is the one `dyne-split` uses for ONNX Runtime
    /// ([`dyne_split::fallback::TOLERANCE`], 1/10000); in 64 bits 1/10^9. Both were set before anything was measured on
    /// a GPU.
    pub fn of_another_runtime(format: Format) -> Agreement {
        let (num, den) = match format {
            Format::F32 => dyne_split::fallback::TOLERANCE,
            Format::F64 => (1, 1_000_000_000),
        };
        Agreement::Within(Rational::new(num, den).expect("a fraction"))
    }

    /// The weaker of two.
    pub fn and(self, other: Agreement) -> Agreement {
        match (self, other) {
            (Agreement::BitExact, x) | (x, Agreement::BitExact) => x,
            (Agreement::Within(a), Agreement::Within(b)) => Agreement::Within(if a.to_f64() >= b.to_f64() { a } else { b }),
        }
    }

    /// Whether `got` agrees with `cpu` in this sense, number by number. Not-a-number agrees with itself only.
    pub fn holds(&self, got: &[f64], cpu: &[f64]) -> bool {
        got.len() == cpu.len()
            && got.iter().zip(cpu).all(|(g, c)| match self {
                Agreement::BitExact => g.to_bits() == c.to_bits(),
                Agreement::Within(t) => g == c || (g.is_nan() && c.is_nan()) || (g - c).abs() <= t.to_f64() * (1.0 + c.abs()),
            })
    }

    /// Writes into a plan that `backend` computes parts of it. The plan's guarantee of equivalence becomes this tolerance:
    /// a plan whose parts another runtime computes never says `bit_exact`. A tolerance the plan has already stays if it is
    /// the wider one.
    pub fn record(&self, backend: &str, plan: &mut PartitionPlan) {
        let Agreement::Within(t) = *self else { return };
        let g = &mut plan.guarantees;
        let wider = match g.equivalence_tolerance {
            Some(had) if g.equivalence == "tolerance" && had.to_f64() > t.to_f64() => had,
            _ => t,
        };
        g.equivalence = "tolerance".to_string();
        g.equivalence_reference = None;
        g.equivalence_tolerance = Some(wider);
        g.backend = Some(backend.to_string());
    }
}

/// The largest `|got - cpu| / (1 + |cpu|)`: the measure of [`Agreement::Within`]. Infinite where only one of the two is
/// finite, or where the lengths differ.
pub fn difference(got: &[f64], cpu: &[f64]) -> f64 {
    if got.len() != cpu.len() {
        return f64::INFINITY;
    }
    got.iter().zip(cpu).fold(0.0, |most, (g, c)| {
        let d = if g == c || (g.is_nan() && c.is_nan()) { 0.0 } else { (g - c).abs() / (1.0 + c.abs()) };
        if d.is_nan() { f64::INFINITY } else { f64::max(most, d) }
    })
}
