//! The backends of this crate as an engine of `dyne-split`'s runners ([`dyne_split::engine::Engine`]).

use dyne_split::engine::{Engine, Loaded, Share, Stretch};
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::Tensor;
use dyne_split::opgraph::OpGraph;
use dyne_split::rational::Rational;

use crate::parts::write_stretch;
use crate::{Agreement, Backend, PieceId};

/// Writes every stretch as an ONNX file and lets a backend compute it.
pub struct PieceEngine<B> {
    backend: B,
    /// Per stretch: its number in the backend (`None` once it is put away, or if it computes nothing), and what it reads.
    loaded: Vec<(Option<PieceId>, Vec<Share>)>,
}

impl<B: Backend> PieceEngine<B> {
    pub fn new(backend: B) -> PieceEngine<B> {
        PieceEngine { backend, loaded: Vec::new() }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }
}

impl<B: Backend + Send> Engine for PieceEngine<B> {
    fn name(&self) -> String {
        self.backend.device()
    }

    fn plan_name(&self) -> Option<String> {
        self.backend.plan_name()
    }

    fn tolerance(&self, format: Format) -> Option<Rational> {
        match self.backend.agreement(format) {
            Agreement::BitExact => None,
            Agreement::Within(t) => Some(t),
        }
    }

    fn load(&mut self, g: &OpGraph, stretch: &Stretch) -> SplitResult<Loaded> {
        if stretch.gives.is_empty() {
            self.loaded.push((None, Vec::new()));
            return Ok(self.loaded.len() - 1);
        }
        let piece = write_stretch(g, stretch)?;
        let id = self.backend.load(&piece)?;
        let reads = piece.inputs.iter().map(|p| {
            let mut elements: Vec<(usize, usize)> = Vec::new();
            for e in p.elements.iter().map(|&e| e as usize) {
                match elements.last_mut() {
                    Some(run) if run.1 == e => run.1 += 1,
                    _ => elements.push((e, e + 1)),
                }
            }
            Share { value: p.value, elements }
        });
        self.loaded.push((Some(id), reads.collect()));
        Ok(self.loaded.len() - 1)
    }

    fn reads(&self, loaded: Loaded) -> &[Share] {
        self.loaded.get(loaded).map_or(&[], |l| &l.1)
    }

    fn compute(&mut self, loaded: Loaded, given: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        match self.loaded.get(loaded) {
            Some((Some(id), _)) => self.backend.run(*id, given),
            Some((None, _)) => Ok(Vec::new()),
            None => Err(SplitError::bad_input("stretch", format!("no stretch {loaded} is loaded"))),
        }
    }

    fn unload(&mut self, loaded: Loaded) -> SplitResult<()> {
        match self.loaded.get_mut(loaded) {
            Some((id, reads)) => {
                reads.clear();
                id.take().map_or(Ok(()), |id| self.backend.unload(id))
            }
            None => Err(SplitError::bad_input("stretch", format!("no stretch {loaded} is loaded"))),
        }
    }
}
