//! Couplings held as blocks: all the edges between two ranges of units in one record (issue #561).
//!
//! A dense layer of 1024 rows reading 1024 units is a million couplings; a large model has billions. A [`Block`]
//! stands for all of them at once: every unit of a range of receiving units reads every unit of a range of sending
//! units (also where the weight is zero). It holds what a split needs without the weights themselves: the two
//! ranges, the kind, the bytes of one value, the time scale, a reference to the weights (where they are stored,
//! their shape, type and SHA-256), and for each receiving unit the sum of the magnitudes of its weights.
//!
//! - [`dense_blocks`] makes the blocks of a dense network, one per layer.
//! - [`Block::canonical`] is the block's canonical text, the form in which a graph with blocks is hashed: it
//!   contains the SHA-256 of the weights, so two models with the same shape and different weights have different
//!   hashes, and it leaves out where the weights are stored (a path is not part of the model).
//! - [`Block::couplings`] writes a block out as single couplings, given a way to read the weights, for the parts
//!   of Dyne that still work edge by edge and for checking the two forms against each other.
//! - An interface's data is counted as for single couplings: by the distinct sending units ([`Block::cut`]).
//!
//! The weights are identified by the SHA-256 of their values as [`weights_sha256`] lays them out: row by row for
//! the receiving units, each value in the model's format, little-endian. That is independent of how a file
//! happens to store the matrix (ONNX stores a `MatMul` matrix the other way round).
//!
//! `no_std` with `alloc`; [`dense_blocks`] needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::coupling::{Coupling, Kind, Timescale, UnitId};
#[cfg(feature = "std")]
use crate::dense::Network;
use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::rational::Rational;
use crate::sha256::Sha256;

/// Where a block's weights are, and what they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightRef {
    /// The file that stores them (empty: they are only in memory). Not part of the canonical text.
    pub file: String,
    /// The byte position of the first value in the file. Not part of the canonical text.
    pub offset: u64,
    /// `[receiving units, sending units]`.
    pub shape: [u64; 2],
    /// The values' format.
    pub dtype: Format,
    /// The SHA-256 of the values ([`weights_sha256`]), as 64 hexadecimal digits.
    pub sha256: String,
}

/// Which weights of a dense block are not exactly zero, one bit each (`prune_zero_weights`): a pair of units whose
/// weight is zero has no coupling then, and a run does not read the value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightMarks {
    columns: u64,
    /// 64-bit words of one row; bit `c % 64` of word `c / 64` is column `c`.
    row_words: usize,
    words: Vec<u64>,
}

impl WeightMarks {
    /// The memory the table of a matrix takes.
    pub fn bytes_of(rows: u64, columns: u64) -> u64 {
        rows.saturating_mul(columns.div_ceil(64)).saturating_mul(8)
    }

    /// A table without a mark and without a row; rows are added with [`WeightMarks::push_row`].
    pub fn new(columns: u64) -> WeightMarks {
        WeightMarks { columns, row_words: columns.div_ceil(64) as usize, words: Vec::new() }
    }

    /// Marks the weights of the next row that are not zero (a zero of either sign is one).
    pub fn push_row(&mut self, weights: impl IntoIterator<Item = f64>) {
        let first = self.words.len();
        self.words.resize(first + self.row_words, 0);
        for (c, w) in weights.into_iter().take(self.columns as usize).enumerate() {
            if w != 0.0 {
                self.words[first + c / 64] |= 1 << (c % 64);
            }
        }
    }

    pub fn rows(&self) -> u64 {
        self.words.len().checked_div(self.row_words).unwrap_or(0) as u64
    }

    /// Whether the weight of receiving unit `row` for sending unit `column` is not zero.
    #[inline]
    pub fn has(&self, row: u64, column: u64) -> bool {
        self.words[row as usize * self.row_words + column as usize / 64] >> (column % 64) & 1 == 1
    }

    /// The number of weights that are not zero.
    pub fn count(&self) -> u64 {
        self.words.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    /// For the rows `rows` together: the columns at least one of them reads.
    pub fn columns_read(&self, rows: impl IntoIterator<Item = u64>) -> Vec<bool> {
        let mut any = alloc::vec![0u64; self.row_words];
        for r in rows {
            let at = r as usize * self.row_words;
            any.iter_mut().zip(&self.words[at..at + self.row_words]).for_each(|(a, w)| *a |= w);
        }
        (0..self.columns as usize).map(|c| any[c / 64] >> (c % 64) & 1 == 1).collect()
    }

    /// The table as text: 16 hexadecimal digits a word.
    pub fn text(&self) -> String {
        self.words.iter().map(|w| format!("{w:016x}")).collect()
    }

    /// Reads [`WeightMarks::text`]; `None` if it is not the table of a matrix of this shape.
    pub fn parse(rows: u64, columns: u64, text: &str) -> Option<WeightMarks> {
        let row_words = columns.div_ceil(64) as usize;
        if !text.is_ascii() || text.len() as u128 != rows as u128 * row_words as u128 * 16 {
            return None;
        }
        let digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)).then(|| u64::from_str_radix(t, 16).ok()).flatten();
        let words = (0..text.len() / 16).map(|k| digits(&text[16 * k..16 * k + 16])).collect::<Option<Vec<u64>>>()?;
        // no mark beyond the last column
        let last = columns % 64;
        if last != 0 && words.chunks(row_words).any(|row| row[row_words - 1] >> last != 0) {
            return None;
        }
        Some(WeightMarks { columns, row_words, words })
    }
}

/// The form of a convolution's couplings: which sending units a receiving unit reads.
///
/// The sending range is one sample of the input, `in_channels` channels of `in_spatial` positions each, channel
/// by channel and row-major inside a channel (ONNX's order); the receiving range is `out_channels` channels of
/// `out_spatial` positions in the same order. Output position `o` of a channel in group `g` reads, along every
/// dimension `d`, the input positions `o[d] * strides[d] - pads[d] + k * dilations[d]` for `k` in
/// `0..kernel[d]` that lie inside the input, of the `in_channels / group` channels of group `g`. The weights have
/// the shape `[out_channels, in_channels / group * kernel positions]`: for an output channel, input channel by
/// input channel of its group, the kernel row-major (ONNX's kernel, flattened per output channel). A model run
/// on a batch has one block per sample, with the same weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvWindow {
    pub in_channels: u64,
    pub out_channels: u64,
    pub group: u64,
    pub in_spatial: Vec<u64>,
    pub out_spatial: Vec<u64>,
    pub kernel: Vec<u64>,
    pub strides: Vec<u64>,
    /// The padding before the first position of each dimension.
    pub pads: Vec<u64>,
    pub dilations: Vec<u64>,
}

impl ConvWindow {
    fn product(v: &[u64]) -> u64 {
        v.iter().product()
    }

    /// Why the window is not a window, if it is not.
    fn check(&self) -> Result<(), &'static str> {
        let rank = self.kernel.len();
        if rank == 0 || [&self.in_spatial, &self.out_spatial, &self.strides, &self.pads, &self.dilations].iter().any(|v| v.len() != rank) {
            return Err("the window's lists must have one entry per dimension, at least one");
        }
        let positive = |v: &[u64]| v.iter().all(|&x| x > 0);
        if !positive(&self.in_spatial) || !positive(&self.out_spatial) || !positive(&self.kernel) || !positive(&self.strides) || !positive(&self.dilations) {
            return Err("sizes, strides and dilations of the window must be 1 or more");
        }
        if self.group == 0 || self.in_channels == 0 || self.out_channels == 0 || self.in_channels % self.group != 0 || self.out_channels % self.group != 0 {
            return Err("the channels must be positive multiples of the group");
        }
        Ok(())
    }

    /// The input position along dimension `d` that output position `o` reads with kernel position `k`, if it is
    /// inside the input.
    fn tap(&self, d: usize, o: u64, k: u64) -> Option<u64> {
        let at = (o * self.strides[d] + k * self.dilations[d]).checked_sub(self.pads[d])?;
        (at < self.in_spatial[d]).then_some(at)
    }

    /// Calls `f(row, column, sending index, receiving index)` for every coupling of the window, receiving unit
    /// by receiving unit: `row` and `column` name the weight, the indices count from the start of the two ranges.
    fn each(&self, f: &mut dyn FnMut(u64, u64, u64, u64)) {
        let rank = self.kernel.len();
        let (in_len, out_len, k_len) = (Self::product(&self.in_spatial), Self::product(&self.out_spatial), Self::product(&self.kernel));
        let (per_group_in, per_group_out) = (self.in_channels / self.group, self.out_channels / self.group);
        let coords = |mut index: u64, sizes: &[u64]| {
            let mut c = alloc::vec![0u64; rank];
            for d in (0..rank).rev() {
                c[d] = index % sizes[d];
                index /= sizes[d];
            }
            c
        };
        for m in 0..self.out_channels {
            let g = m / per_group_out;
            for o in 0..out_len {
                let oc = coords(o, &self.out_spatial);
                for k in 0..k_len {
                    let kc = coords(k, &self.kernel);
                    let mut at = 0u64;
                    let mut inside = true;
                    for d in 0..rank {
                        match self.tap(d, oc[d], kc[d]) {
                            Some(i) => at = at * self.in_spatial[d] + i,
                            None => {
                                inside = false;
                                break;
                            }
                        }
                    }
                    if !inside {
                        continue;
                    }
                    for cg in 0..per_group_in {
                        f(m, cg * k_len + k, (g * per_group_in + cg) * in_len + at, m * out_len + o);
                    }
                }
            }
        }
    }

    /// The number of couplings: per pair of channels of a group, the kernel positions inside the input, summed
    /// over the output positions (a product over the dimensions).
    fn edges(&self) -> u128 {
        let mut per_channel_pair: u128 = 1;
        for d in 0..self.kernel.len() {
            let mut inside = 0u128;
            for o in 0..self.out_spatial[d] {
                inside += (0..self.kernel[d]).filter(|&k| self.tap(d, o, k).is_some()).count() as u128;
            }
            per_channel_pair *= inside;
        }
        per_channel_pair * self.out_channels as u128 * (self.in_channels / self.group) as u128
    }

    fn text(&self) -> String {
        let list = |v: &[u64]| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(",");
        format!(
            "{{\"in_channels\":{},\"out_channels\":{},\"group\":{},\"in_spatial\":[{}],\"out_spatial\":[{}],\"kernel\":[{}],\"strides\":[{}],\"pads\":[{}],\"dilations\":[{}]}}",
            self.in_channels,
            self.out_channels,
            self.group,
            list(&self.in_spatial),
            list(&self.out_spatial),
            list(&self.kernel),
            list(&self.strides),
            list(&self.pads),
            list(&self.dilations)
        )
    }
}

/// All the couplings from a range of sending units to a range of receiving units: every receiving unit reads
/// every sending unit (a dense layer), or, with [`Block::conv`] set, the sending units inside its window (a
/// convolution).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// The sending units: `src_first .. src_first + src_count`.
    pub src_first: UnitId,
    pub src_count: u64,
    /// The receiving units: `dst_first .. dst_first + dst_count`.
    pub dst_first: UnitId,
    pub dst_count: u64,
    pub kind: Kind,
    /// Bytes of one value sent.
    pub bytes: u64,
    pub timescale_s: Timescale,
    pub weights: WeightRef,
    /// For each receiving unit, in order: the sum of the magnitudes of its weights, exactly. For a convolution:
    /// one sum per output channel, over its whole kernel (what a unit away from the border reads; a unit at the
    /// border reads a part of it).
    pub row_abs_sum: Vec<Rational>,
    /// The window of a convolution; `None` for a block in which every receiving unit reads every sending unit.
    pub conv: Option<ConvWindow>,
    /// With `prune_zero_weights`, for a dense block: the pairs that are couplings; `None`: every pair is.
    pub nonzero: Option<WeightMarks>,
}

/// The SHA-256 of a matrix of weights: `rows` receiving units by `cols` sending units, `weight(row, col)` read row
/// by row, each value written in `dtype` (4 or 8 bytes, little-endian).
pub fn weights_sha256(rows: u64, cols: u64, dtype: Format, weight: &dyn Fn(u64, u64) -> f64) -> String {
    let mut h = Sha256::new();
    let mut buf: Vec<u8> = Vec::with_capacity(8 * cols as usize);
    for r in 0..rows {
        buf.clear();
        for c in 0..cols {
            let v = weight(r, c);
            match dtype {
                Format::F32 => buf.extend_from_slice(&(v as f32).to_le_bytes()),
                Format::F64 => buf.extend_from_slice(&v.to_le_bytes()),
            }
        }
        h.update(&buf);
    }
    h.finish_hex()
}

fn timescale_text(t: &Timescale) -> String {
    match t {
        Timescale::Seconds(r) => r.text(),
        Timescale::Inf => "inf".to_string(),
    }
}

impl Block {
    /// A block for `weight(row, col)`: the weight from sending unit `src_first + col` to receiving unit
    /// `dst_first + row`. Reads every weight once, for the hash and the row sums. A weight that is not finite, or
    /// a row whose sum of magnitudes is not an exact rational of 128 bits, is `E_BAD_INPUT`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        src_first: UnitId,
        src_count: u64,
        dst_first: UnitId,
        dst_count: u64,
        kind: Kind,
        bytes: u64,
        timescale_s: Timescale,
        dtype: Format,
        weight: &dyn Fn(u64, u64) -> f64,
    ) -> SplitResult<Block> {
        if src_count == 0 || dst_count == 0 {
            return Err(SplitError::bad_input("block", "a block needs at least one sending and one receiving unit"));
        }
        let overlap = src_first < dst_first + dst_count && dst_first < src_first + src_count;
        if overlap {
            return Err(SplitError::bad_input("block", "the sending and the receiving range overlap: a unit would read itself"));
        }
        let mut row_abs_sum = Vec::with_capacity(dst_count as usize);
        for r in 0..dst_count {
            let mut sum = Rational::ZERO;
            for c in 0..src_count {
                let at = || format!("block weight[{r}][{c}]");
                let w = Rational::from_f64_abs(weight(r, c)).ok_or_else(|| SplitError::bad_input(at(), "the weight is not finite or is not an exact rational of 128 bits"))?;
                sum = sum.checked_add(w).ok_or_else(|| SplitError::bad_input(at(), "the sum of the row's magnitudes is not an exact rational of 128 bits"))?;
            }
            row_abs_sum.push(sum);
        }
        let sha256 = weights_sha256(dst_count, src_count, dtype, weight);
        Ok(Block {
            src_first,
            src_count,
            dst_first,
            dst_count,
            kind,
            bytes,
            timescale_s,
            weights: WeightRef { file: String::new(), offset: 0, shape: [dst_count, src_count], dtype, sha256 },
            row_abs_sum,
            conv: None,
            nonzero: None,
        })
    }

    /// A block for a convolution on one sample: the sending units are the input's elements from `src_first`, the
    /// receiving units the output's elements from `dst_first`, both laid out as [`ConvWindow`] says.
    /// `weight(row, col)` is the kernel's value for output channel `row` and column `col` (input channel of the
    /// group, then kernel position). Reads every weight once, for the hash and the sums per output channel.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(src_first: UnitId, dst_first: UnitId, kind: Kind, bytes: u64, timescale_s: Timescale, dtype: Format, window: ConvWindow, weight: &dyn Fn(u64, u64) -> f64) -> SplitResult<Block> {
        window.check().map_err(|why| SplitError::bad_input("block", why))?;
        let (rows, cols) = (window.out_channels, window.in_channels / window.group * ConvWindow::product(&window.kernel));
        let (src_count, dst_count) = (window.in_channels * ConvWindow::product(&window.in_spatial), window.out_channels * ConvWindow::product(&window.out_spatial));
        if src_first < dst_first + dst_count && dst_first < src_first + src_count {
            return Err(SplitError::bad_input("block", "the sending and the receiving range overlap: a unit would read itself"));
        }
        let mut row_abs_sum = Vec::with_capacity(rows as usize);
        for r in 0..rows {
            let mut sum = Rational::ZERO;
            for c in 0..cols {
                let at = || format!("block weight[{r}][{c}]");
                let w = Rational::from_f64_abs(weight(r, c)).ok_or_else(|| SplitError::bad_input(at(), "the weight is not finite or is not an exact rational of 128 bits"))?;
                sum = sum.checked_add(w).ok_or_else(|| SplitError::bad_input(at(), "the sum of the channel's magnitudes is not an exact rational of 128 bits"))?;
            }
            row_abs_sum.push(sum);
        }
        let sha256 = weights_sha256(rows, cols, dtype, weight);
        Ok(Block { src_first, src_count, dst_first, dst_count, kind, bytes, timescale_s, weights: WeightRef { file: String::new(), offset: 0, shape: [rows, cols], dtype, sha256 }, row_abs_sum, conv: Some(window), nonzero: None })
    }

    /// The block without the couplings whose weight is exactly zero (`prune_zero_weights`); a convolution is left as
    /// it is. `weight` must be the weights the block was made from.
    pub fn pruned(mut self, weight: &dyn Fn(u64, u64) -> f64) -> Block {
        if self.conv.is_none() {
            let mut marks = WeightMarks::new(self.src_count);
            (0..self.dst_count).for_each(|r| marks.push_row((0..self.src_count).map(|c| weight(r, c))));
            self.nonzero = Some(marks);
        }
        self
    }

    /// Whether the block's sums, its weights' shape and its ranges fit together; the reason if they do not.
    pub fn check_shape(&self) -> Result<(), &'static str> {
        if self.nonzero.as_ref().is_some_and(|m| self.conv.is_some() || m.columns != self.src_count || m.rows() != self.dst_count) {
            return Err("the table of weights that are not zero is for a dense block and has its shape");
        }
        match &self.conv {
            None => {
                if self.row_abs_sum.len() as u64 != self.dst_count || self.weights.shape != [self.dst_count, self.src_count] {
                    return Err("the block needs one sum per receiving unit and weights of shape [receiving, sending]");
                }
            }
            Some(w) => {
                w.check()?;
                let cols = w.in_channels / w.group * ConvWindow::product(&w.kernel);
                if self.row_abs_sum.len() as u64 != w.out_channels || self.weights.shape != [w.out_channels, cols] {
                    return Err("a convolution's block needs one sum per output channel and weights of shape [output channels, input channels of a group times kernel positions]");
                }
                if self.src_count != w.in_channels * ConvWindow::product(&w.in_spatial) || self.dst_count != w.out_channels * ConvWindow::product(&w.out_spatial) {
                    return Err("a convolution's ranges must hold channels times positions units");
                }
            }
        }
        Ok(())
    }

    /// How many couplings the block stands for.
    pub fn edges(&self) -> u128 {
        match &self.conv {
            Some(w) => w.edges(),
            None => self.nonzero.as_ref().map_or(self.src_count as u128 * self.dst_count as u128, |m| u128::from(m.count())),
        }
    }

    /// The block's canonical text: one line of JSON with the keys in this order, without the weights' location.
    pub fn canonical(&self) -> String {
        self.text(false)
    }

    /// The block as one line of JSON. With `location`, the weights' `file` and `offset` come first inside
    /// `"weights"` (the form of a `.dcg` file); without, the text is [`Block::canonical`].
    pub fn text(&self, location: bool) -> String {
        let sums: Vec<String> = self.row_abs_sum.iter().map(|r| format!("\"{}\"", r.text())).collect();
        let mut place = String::new();
        if location {
            place.push_str("\"file\":");
            crate::json::write_str(&mut place, &self.weights.file);
            place.push_str(&format!(",\"offset\":{},", self.weights.offset));
        }
        // the window is written only for a convolution: a dense block has the text and the hash it always had
        let conv = self.conv.as_ref().map(|w| format!(",\"conv\":{}", w.text())).unwrap_or_default();
        // so is the table of weights that are not zero: their number says that zeros are left out, and the table
        // follows from the weights, whose hash is in the text
        let nonzero = self.nonzero.as_ref().map(|m| format!(",\"nonzero\":{{\"count\":{}{}}}", m.count(), if location { format!(",\"marks\":\"{}\"", m.text()) } else { String::new() })).unwrap_or_default();
        format!(
            "{{\"src\":[{},{}],\"dst\":[{},{}],\"kind\":\"{}\",\"bytes\":{},\"timescale_s\":\"{}\",\"weights\":{{{}\"shape\":[{},{}],\"dtype\":\"{}\",\"sha256\":\"{}\"}},\"row_abs_sum\":[{}]{}{}}}",
            self.src_first,
            self.src_count,
            self.dst_first,
            self.dst_count,
            self.kind.name(),
            self.bytes,
            timescale_text(&self.timescale_s),
            place,
            self.weights.shape[0],
            self.weights.shape[1],
            self.weights.dtype.name(),
            self.weights.sha256,
            sums.join(","),
            conv,
            nonzero
        )
    }

    /// Whether the pair `(src, dst)` is one of the block's couplings.
    pub fn covers(&self, src: UnitId, dst: UnitId) -> bool {
        let in_ranges = (self.src_first..self.src_first + self.src_count).contains(&src) && (self.dst_first..self.dst_first + self.dst_count).contains(&dst);
        let Some(w) = &self.conv else {
            return in_ranges && self.nonzero.as_ref().is_none_or(|m| m.has(dst - self.dst_first, src - self.src_first));
        };
        if !in_ranges {
            return false;
        }
        let (in_len, out_len) = (ConvWindow::product(&w.in_spatial), ConvWindow::product(&w.out_spatial));
        let (c, mut i) = ((src - self.src_first) / in_len, (src - self.src_first) % in_len);
        let (m, mut o) = ((dst - self.dst_first) / out_len, (dst - self.dst_first) % out_len);
        if c / (w.in_channels / w.group) != m / (w.out_channels / w.group) {
            return false;
        }
        // along every dimension some position of the kernel must lead from the output position to the input one
        for d in (0..w.kernel.len()).rev() {
            let (id, od) = (i % w.in_spatial[d], o % w.out_spatial[d]);
            i /= w.in_spatial[d];
            o /= w.out_spatial[d];
            if !(0..w.kernel[d]).any(|k| w.tap(d, od, k) == Some(id)) {
                return false;
            }
        }
        true
    }

    /// The block as single couplings, sorted by `(src, dst)`: one for every pair, with the strength `|weight|`
    /// (zero weights included, as the block includes them, unless it was [`Block::pruned`]). `weight(row, col)` must be the weights the block was
    /// made from: their hash is checked first (`E_BAD_INPUT` if it differs).
    pub fn couplings(&self, weight: &dyn Fn(u64, u64) -> f64) -> SplitResult<Vec<Coupling>> {
        if weights_sha256(self.weights.shape[0], self.weights.shape[1], self.weights.dtype, weight) != self.weights.sha256 {
            return Err(SplitError::bad_input("block weights", "the weights given are not the block's: their SHA-256 differs"));
        }
        if let Some(w) = &self.conv {
            // a pair of units is read through one kernel position only, so every coupling is one weight
            let mut out = Vec::new();
            let mut bad = None;
            w.each(&mut |row, col, src, dst| match Rational::from_f64_abs(weight(row, col)) {
                Some(s) => out.push(Coupling::new(self.src_first + src, self.dst_first + dst, s, self.timescale_s.clone(), self.kind, self.bytes)),
                None => bad = Some((row, col)),
            });
            if let Some((r, c)) = bad {
                return Err(SplitError::bad_input(format!("block weight[{r}][{c}]"), "the weight is not an exact rational of 128 bits"));
            }
            out.sort_by_key(|c| (c.src, c.dst));
            return Ok(out);
        }
        let mut out = Vec::with_capacity(self.edges() as usize);
        for c in 0..self.src_count {
            for r in 0..self.dst_count {
                if let Some(m) = &self.nonzero {
                    if m.has(r, c) != (weight(r, c) != 0.0) {
                        return Err(SplitError::bad_input(format!("block weight[{r}][{c}]"), "the table of weights that are not zero is not that of the weights"));
                    }
                    if !m.has(r, c) {
                        continue;
                    }
                }
                let s = Rational::from_f64_abs(weight(r, c)).ok_or_else(|| SplitError::bad_input(format!("block weight[{r}][{c}]"), "the weight is not an exact rational of 128 bits"))?;
                out.push(Coupling::new(self.src_first + c, self.dst_first + r, s, self.timescale_s.clone(), self.kind, self.bytes));
            }
        }
        Ok(out)
    }

    /// What crosses a cut of the block, for an assignment `part(unit)`: for every ordered pair of parts
    /// `(from, to)`, the number of distinct sending units of `from` that some receiving unit of `to` reads. Since
    /// every receiving unit reads every sending unit, that is the number of sending units in `from` whenever `to`
    /// holds a receiving unit. The bytes of that direction are the count times [`Block::bytes`]. The result is
    /// sorted by `(from, to)`.
    ///
    /// For a convolution the count is taken over the windows: a sending unit counts for `to` when a receiving
    /// unit of `to` has it in its window (this walks every coupling of the block once).
    pub fn cut(&self, part: &dyn Fn(UnitId) -> usize) -> Vec<((usize, usize), u64)> {
        if let Some(w) = &self.conv {
            let mut read: alloc::collections::BTreeSet<(usize, usize, u64)> = alloc::collections::BTreeSet::new();
            w.each(&mut |_, _, src, dst| {
                let (from, to) = (part(self.src_first + src), part(self.dst_first + dst));
                if from != to {
                    read.insert((from, to, src));
                }
            });
            let mut out: Vec<((usize, usize), u64)> = Vec::new();
            for (from, to, _) in read {
                match out.last_mut() {
                    Some((pair, n)) if *pair == (from, to) => *n += 1,
                    _ => out.push(((from, to), 1)),
                }
            }
            return out;
        }
        if let Some(marks) = &self.nonzero {
            // per receiving part the columns its rows read, then those per sending part
            let mut rows: alloc::collections::BTreeMap<usize, Vec<u64>> = alloc::collections::BTreeMap::new();
            (0..self.dst_count).for_each(|r| rows.entry(part(self.dst_first + r)).or_default().push(r));
            let mut out: alloc::collections::BTreeMap<(usize, usize), u64> = alloc::collections::BTreeMap::new();
            for (to, rows) in rows {
                for (c, _) in marks.columns_read(rows).into_iter().enumerate().filter(|x| x.1) {
                    let from = part(self.src_first + c as u64);
                    if from != to {
                        *out.entry((from, to)).or_insert(0) += 1;
                    }
                }
            }
            return out.into_iter().collect();
        }
        let mut senders: alloc::collections::BTreeMap<usize, u64> = alloc::collections::BTreeMap::new();
        for u in self.src_first..self.src_first + self.src_count {
            *senders.entry(part(u)).or_insert(0) += 1;
        }
        let mut receivers: Vec<usize> = (self.dst_first..self.dst_first + self.dst_count).map(part).collect();
        receivers.sort_unstable();
        receivers.dedup();
        let mut out = Vec::new();
        for (&from, &count) in &senders {
            for &to in &receivers {
                if from != to {
                    out.push(((from, to), count));
                }
            }
        }
        out
    }
}

/// The blocks of a dense network, one per layer: layer `l`'s rows (units `offset[l + 1]..`) read all units of the
/// layer below. Units are numbered as [`crate::build::mlp`] numbers them. A value sent is one value of the
/// network's format; the couplings carry information and have no time scale.
#[cfg(feature = "std")]
pub fn dense_blocks(net: &Network) -> SplitResult<Vec<Block>> {
    net.check()?;
    let off = crate::build::mlp_offsets(&net.widths());
    let dtype = if net.weights_f32 { Format::F32 } else { Format::F64 };
    let mut out = Vec::with_capacity(net.layers.len());
    for (l, ly) in net.layers.iter().enumerate() {
        out.push(Block::new(
            off[l] as u64,
            ly.n_in as u64,
            off[l + 1] as u64,
            ly.n_out as u64,
            Kind::Info,
            net.arithmetic.format.bytes(),
            Timescale::Inf,
            dtype,
            &|r, c| ly.w[r as usize * ly.n_in + c as usize],
        )?);
    }
    Ok(out)
}

/// The coupling graph of a dense network with its couplings as blocks: the fields and units of
/// [`crate::entries::dense_network_with`] (a row's memory counted in the model's weight type) and one block per
/// layer from [`dense_blocks`], no single coupling. Split it with
/// [`crate::plan::partition_graph_with_weights`] and `&|block, row, col| net.weight(block, row as usize, col as
/// usize)`. Its hash contains the weights' SHA-256 and differs from the hash of the same network's graph
/// written edge by edge.
#[cfg(feature = "std")]
pub fn dense_graph(net: &Network, rate_hz: Rational) -> SplitResult<crate::coupling::CouplingGraph> {
    dense_graph_with(net, rate_hz, false)
}

/// [`dense_graph`]; with `prune_zero_weights` a weight of exactly zero gives no coupling ([`Block::pruned`]).
#[cfg(feature = "std")]
pub fn dense_graph_with(net: &Network, rate_hz: Rational, prune_zero_weights: bool) -> SplitResult<crate::coupling::CouplingGraph> {
    let mut blocks = dense_blocks(net)?;
    if prune_zero_weights {
        blocks = blocks.into_iter().zip(&net.layers).map(|(b, ly)| b.pruned(&|r, c| ly.w[r as usize * ly.n_in + c as usize])).collect();
    }
    // the entry's fields and units, without its couplings
    let mut options = crate::entries::DenseOptions::new(rate_hz);
    options.weight_bytes = net.bytes_per_weight();
    options.prune_zero_weights = true;
    let units_only = crate::entries::dense_network_with(&net.widths(), &|_, _, _| 0.0, &options)?;
    Ok(crate::coupling::CouplingGraph::with_blocks(units_only.fields().to_vec(), units_only.units().to_vec(), Vec::new(), blocks)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{Arithmetic, DenseLayer};
    use crate::error::ErrorCode;
    use std::vec;

    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                f64::from((((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32)
            })
            .collect()
    }

    fn network(widths: &[usize], seed: u64) -> Network {
        let layers = (1..widths.len())
            .map(|l| DenseLayer { n_in: widths[l - 1], n_out: widths[l], act: 0, w: numbers(seed + l as u64, widths[l - 1] * widths[l]), bias: numbers(seed + 50 + l as u64, widths[l]) })
            .collect();
        Network { layers, weights_f32: true, clip: None, arithmetic: Arithmetic::of(Format::F32) }
    }

    #[test]
    fn a_block_stands_for_every_coupling_between_its_ranges() {
        let mut net = network(&[3, 4, 2], 1);
        net.layers[0].w[5] = 0.0; // a zero weight is still an edge of the block
        let blocks = dense_blocks(&net).unwrap();
        assert_eq!(blocks.len(), 2);
        let b = &blocks[0];
        assert_eq!((b.src_first, b.src_count, b.dst_first, b.dst_count, b.bytes, b.edges()), (0, 3, 3, 4, 4, 12));
        assert_eq!((blocks[1].src_first, blocks[1].dst_first, blocks[1].weights.shape), (3, 7, [2, 4]));
        // the row sums are the exact sums of the magnitudes
        let ly = &net.layers[0];
        for r in 0..4 {
            let mut sum = Rational::ZERO;
            for c in 0..3 {
                sum = sum.checked_add(Rational::from_f64_abs(ly.w[r * 3 + c]).unwrap()).unwrap();
            }
            assert_eq!(b.row_abs_sum[r], sum);
        }
        // written out: 12 couplings in (src, dst) order with the weights' magnitudes, the same as the graph built edge by edge
        let weight = |r: u64, c: u64| ly.w[r as usize * 3 + c as usize];
        let edges = b.couplings(&weight).unwrap();
        assert_eq!(edges.len(), 12);
        assert!(edges.windows(2).all(|w| (w[0].src, w[0].dst) < (w[1].src, w[1].dst)));
        let zero = edges.iter().find(|e| (e.src, e.dst) == (2, 4)).unwrap();
        assert!(zero.strength().is_zero());
        assert_eq!(edges[0].strength(), Rational::from_f64_abs(ly.w[0]).unwrap());
        assert_eq!((edges[0].bytes, edges[0].kind), (4, Kind::Info));
        // other weights are refused: the block is tied to its weights by their hash
        assert_eq!(b.couplings(&|r, c| weight(r, c) + 1.0).unwrap_err().code, ErrorCode::BadInput);
    }

    #[test]
    fn the_canonical_text_follows_the_weights_and_not_their_location() {
        let net = network(&[3, 4, 2], 1);
        let b = dense_blocks(&net).unwrap().remove(0);
        let text = b.canonical();
        assert!(text.starts_with("{\"src\":[0,3],\"dst\":[3,4],\"kind\":\"info\",\"bytes\":4,\"timescale_s\":\"inf\",\"weights\":{\"shape\":[4,3],\"dtype\":\"f32\",\"sha256\":\""), "{text}");
        assert_eq!(b.weights.sha256.len(), 64);
        // the hash is that of the 32-bit values row by row
        let raw: Vec<u8> = net.layers[0].w.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        assert_eq!(b.weights.sha256, crate::sha256::sha256_hex(&raw));
        // where the weights are stored does not change the text
        let mut moved = b.clone();
        moved.weights.file = "model.onnx".to_string();
        moved.weights.offset = 4096;
        assert_eq!(moved.canonical(), text);
        // one weight changed: another hash, another text
        let mut other = net.clone();
        other.layers[0].w[0] = f64::from(0.5f32);
        assert_ne!(dense_blocks(&other).unwrap()[0].canonical(), text);
        // the same weights counted as 64-bit values hash differently
        let mut wide = net.clone();
        wide.weights_f32 = false;
        assert_ne!(dense_blocks(&wide).unwrap()[0].weights.sha256, b.weights.sha256);
    }

    #[test]
    fn a_cut_counts_distinct_sending_units() {
        let net = network(&[3, 4, 2], 1);
        let b = dense_blocks(&net).unwrap().remove(0);
        // inputs 0, 1 and rows 3, 4 on part 0; input 2 and rows 5, 6 on part 1
        let part = |u: UnitId| usize::from(u == 2 || u >= 5);
        assert_eq!(b.cut(&part), vec![((0, 1), 2), ((1, 0), 1)]);
        // the same from the block written out edge by edge: distinct sources per direction
        let ly = &net.layers[0];
        let edges = b.couplings(&|r, c| ly.w[r as usize * 3 + c as usize]).unwrap();
        let mut seen: std::collections::BTreeSet<(usize, usize, u64)> = Default::default();
        for e in &edges {
            if part(e.src) != part(e.dst) {
                seen.insert((part(e.src), part(e.dst), e.src));
            }
        }
        assert_eq!(seen.iter().filter(|x| (x.0, x.1) == (0, 1)).count(), 2);
        assert_eq!(seen.iter().filter(|x| (x.0, x.1) == (1, 0)).count(), 1);
        // everything on one part: nothing crosses
        assert!(b.cut(&|_| 0).is_empty());
    }

    /// The dense network's units and fields without any single coupling, for a graph that holds its edges as blocks.
    fn units_of(net: &Network) -> (Vec<crate::coupling::Field>, Vec<crate::coupling::Unit>) {
        let rate = Rational::new(10, 1).unwrap();
        let g = crate::entries::dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
        (g.fields().to_vec(), g.units().to_vec())
    }

    #[test]
    fn a_graph_holds_blocks_and_its_file_and_hash_carry_them() {
        use crate::coupling::CouplingGraph;
        let net = network(&[3, 4, 2], 1);
        let (fields, units) = units_of(&net);
        let mut blocks = dense_blocks(&net).unwrap();
        blocks[0].weights.file = "model.onnx".to_string();
        blocks[0].weights.offset = 128;
        // given in any order, kept sorted by the receiving range
        let g = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], vec![blocks[1].clone(), blocks[0].clone()]).unwrap();
        assert_eq!(g.blocks(), &blocks[..]);
        assert!(g.couplings().is_empty());
        // the file: writing what was read gives the same bytes, and the location is in it
        let text = crate::dcg::to_text(&g);
        assert!(text.contains("\"blocks\":[\n{\"src\":[0,3],\"dst\":[3,4]") && text.contains("\"file\":\"model.onnx\",\"offset\":128,"), "{text}");
        let back = crate::dcg::from_text(&text).unwrap();
        assert_eq!(back, g);
        assert_eq!(crate::dcg::to_text(&back), text);
        // the hash: not the location, but the weights
        let mut moved = blocks.clone();
        moved[0].weights.file = "elsewhere/weights.bin".to_string();
        moved[0].weights.offset = 0;
        let g_moved = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], moved).unwrap();
        assert_eq!(crate::dcg::sha256_hex(&g_moved), crate::dcg::sha256_hex(&g));
        let mut other = net.clone();
        other.layers[1].w[0] = f64::from(0.25f32);
        let g_other = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], dense_blocks(&other).unwrap()).unwrap();
        assert_ne!(crate::dcg::sha256_hex(&g_other), crate::dcg::sha256_hex(&g));
        // a graph without blocks is written as it always was: no "blocks" key
        let plain = crate::entries::dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), Rational::new(10, 1).unwrap()).unwrap();
        assert!(plain.blocks().is_empty() && !crate::dcg::to_text(&plain).contains("blocks"));
        assert_ne!(crate::dcg::sha256_hex(&plain), crate::dcg::sha256_hex(&g));
    }

    #[test]
    fn the_dense_graph_with_blocks_has_the_units_of_the_edge_graph() {
        let net = network(&[3, 4, 2], 1);
        let rate = Rational::new(10, 1).unwrap();
        let g = dense_graph(&net, rate).unwrap();
        let by_edge = crate::entries::dense_network_sized(&net.widths(), &|l, i, j| net.weight(l, i, j), rate, 4).unwrap();
        assert_eq!((g.units(), g.fields()), (by_edge.units(), by_edge.fields()));
        assert!(g.couplings().is_empty());
        assert_eq!(g.blocks().iter().map(|b| b.edges()).sum::<u128>(), by_edge.couplings().len() as u128);
        // the same pairs, written out
        let mut pairs: Vec<(u64, u64)> = Vec::new();
        for (k, b) in g.blocks().iter().enumerate() {
            pairs.extend(b.couplings(&|r, c| net.weight(k, r as usize, c as usize)).unwrap().iter().map(|c| (c.src, c.dst)));
        }
        pairs.sort_unstable();
        assert_eq!(pairs, by_edge.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>());
    }

    #[test]
    fn a_graph_refuses_blocks_that_do_not_fit_it() {
        use crate::coupling::{Coupling, CouplingGraph};
        let net = network(&[3, 4, 2], 1);
        let (fields, units) = units_of(&net);
        let blocks = dense_blocks(&net).unwrap();
        let make = |couplings: Vec<Coupling>, blocks: Vec<Block>| CouplingGraph::with_blocks(fields.clone(), units.clone(), couplings, blocks);
        // a single coupling that repeats a pair of a block
        let twice = Coupling::new(0, 3, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert!(make(vec![twice], blocks.clone()).is_err());
        // a single coupling elsewhere is fine
        let extra = Coupling::new(0, 8, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert_eq!(make(vec![extra], blocks.clone()).unwrap().couplings().len(), 1);
        // the same block twice, a range outside the units, a wrong number of row sums
        assert!(make(vec![], vec![blocks[0].clone(), blocks[0].clone()]).is_err());
        let mut outside = blocks[1].clone();
        outside.dst_first = 100;
        assert!(make(vec![], vec![outside]).is_err());
        let mut short = blocks[0].clone();
        short.row_abs_sum.pop();
        assert!(make(vec![], vec![short]).is_err());
        // a file with a malformed block is bad input with the place
        let g = make(vec![], blocks).unwrap();
        let text = crate::dcg::to_text(&g).replace("\"dtype\":\"f32\"", "\"dtype\":\"f16\"");
        let e = crate::dcg::from_text(&text).unwrap_err();
        assert!(e.place.starts_with("blocks[0]"), "{}", e.place);
    }

    #[test]
    fn what_is_not_a_block_stops() {
        let w = |_: u64, _: u64| 1.0;
        assert_eq!(Block::new(0, 0, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &w).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Block::new(0, 4, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &w).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Block::new(0, 3, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &|_, _| f64::NAN).unwrap_err().code, ErrorCode::BadInput);
    }

    /// A convolution of 2 channels of 4 x 5 to 4 channels of 4 x 2, in 2 groups: kernel 3 x 2, strides 1 and 2,
    /// one row of padding above.
    fn window() -> ConvWindow {
        ConvWindow { in_channels: 2, out_channels: 4, group: 2, in_spatial: vec![4, 5], out_spatial: vec![4, 2], kernel: vec![3, 2], strides: vec![1, 2], pads: vec![1, 0], dilations: vec![1, 1] }
    }

    /// The same convolution's couplings counted directly from its definition: (sending unit, receiving unit, row, column).
    fn by_definition(src_first: u64, dst_first: u64) -> Vec<(u64, u64, u64, u64)> {
        let mut out = Vec::new();
        for m in 0..4u64 {
            let c = m / 2; // group 0: input channel 0 and output channels 0, 1; group 1: 1 and 2, 3
            for oy in 0..4i64 {
                for ox in 0..2i64 {
                    for ky in 0..3i64 {
                        for kx in 0..2i64 {
                            let (iy, ix) = (oy - 1 + ky, ox * 2 + kx);
                            if (0..4).contains(&iy) && (0..5).contains(&ix) {
                                out.push((src_first + c * 20 + (iy * 5 + ix) as u64, dst_first + m * 8 + (oy * 2 + ox) as u64, m, (ky * 2 + kx) as u64));
                            }
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn a_convolutions_block_stands_for_the_couplings_of_its_windows() {
        let kernel = numbers(7, 4 * 6);
        let weight = |r: u64, c: u64| kernel[(r * 6 + c) as usize];
        let b = Block::conv(10, 50, Kind::Info, 4, Timescale::Inf, Format::F32, window(), &weight).unwrap();
        assert_eq!((b.src_first, b.src_count, b.dst_first, b.dst_count), (10, 40, 50, 32));
        assert_eq!(b.weights.shape, [4, 6]);
        b.check_shape().unwrap();
        let expected = by_definition(10, 50);
        // the top row of outputs loses one kernel row to the padding and the bottom row one to the edge:
        // 4 output channels * 2 columns * (2 + 3 + 3 + 2) kernel rows * 2 kernel columns
        assert_eq!(expected.len(), 4 * 2 * 10 * 2);
        assert_eq!(b.edges(), expected.len() as u128);
        // written out, the couplings are those of the definition, each with the magnitude of its one weight
        let written = b.couplings(&weight).unwrap();
        let got: Vec<(u64, u64, Rational)> = written.iter().map(|c| (c.src, c.dst, c.strength())).collect();
        let want: Vec<(u64, u64, Rational)> = expected.iter().map(|&(s, d, r, c)| (s, d, Rational::from_f64_abs(weight(r, c)).unwrap())).collect();
        assert_eq!(got, want);
        assert!(written.iter().all(|c| c.bytes == 4 && c.kind == Kind::Info));
        // covers says the same for every pair of the two ranges, and nothing outside them
        for src in 0..100 {
            for dst in 0..100 {
                assert_eq!(b.covers(src, dst), expected.iter().any(|&(s, d, _, _)| (s, d) == (src, dst)), "({src}, {dst})");
            }
        }
        // one sum per output channel: its whole kernel
        let sums: Vec<Rational> = (0..4).map(|m| (0..6).fold(Rational::ZERO, |a, c| a.checked_add(Rational::from_f64_abs(weight(m, c)).unwrap()).unwrap())).collect();
        assert_eq!(b.row_abs_sum, sums);
        // a cut: the distinct sending units of one part that a receiving unit of the other reads
        for part in [|u: u64| (u % 3) as usize, |u: u64| usize::from(u >= 30), |u: u64| usize::from(u % 5 >= 2)] {
            let mut pairs = alloc::collections::BTreeSet::new();
            for &(s, d, _, _) in &expected {
                if part(s) != part(d) {
                    pairs.insert((part(s), part(d), s));
                }
            }
            let mut want: alloc::collections::BTreeMap<(usize, usize), u64> = alloc::collections::BTreeMap::new();
            for (from, to, _) in pairs {
                *want.entry((from, to)).or_insert(0) += 1;
            }
            assert_eq!(b.cut(&part), want.into_iter().collect::<Vec<_>>());
        }
        // other weights are refused, and another kernel is another hash
        assert_eq!(b.couplings(&|r, c| weight(r, c) + 1.0).unwrap_err().code, ErrorCode::BadInput);
        let other = Block::conv(10, 50, Kind::Info, 4, Timescale::Inf, Format::F32, window(), &|r, c| weight(c % 4, r)).unwrap();
        assert_ne!(other.canonical(), b.canonical());
        // windows that are no windows, and ranges that overlap
        let mut odd = window();
        odd.group = 3;
        assert!(Block::conv(10, 50, Kind::Info, 4, Timescale::Inf, Format::F32, odd, &weight).is_err());
        let mut short = window();
        short.strides = vec![1];
        assert!(Block::conv(10, 50, Kind::Info, 4, Timescale::Inf, Format::F32, short, &weight).is_err());
        assert!(Block::conv(10, 40, Kind::Info, 4, Timescale::Inf, Format::F32, window(), &weight).is_err());
    }

    #[test]
    fn a_graph_with_a_convolutions_block_is_written_and_read_back() {
        use crate::coupling::{CouplingGraph, Field, Reach, Unit};
        let kernel = numbers(9, 4 * 6);
        let weight = |r: u64, c: u64| kernel[(r * 6 + c) as usize];
        let b = Block::conv(0, 40, Kind::Info, 4, Timescale::Inf, Format::F32, window(), &weight).unwrap();
        let fields = vec![Field::new(0, Reach::Finite { hops: 1 })];
        let units: Vec<Unit> = (0..72).map(|u| Unit::new(u, 0, 1, 4, Rational::ONE)).collect();
        let g = CouplingGraph::with_blocks(fields.clone(), units.clone(), Vec::new(), vec![b.clone()]).unwrap();
        let text = crate::dcg::to_text(&g);
        assert!(text.contains("\"conv\":{\"in_channels\":2,\"out_channels\":4,\"group\":2,\"in_spatial\":[4,5],\"out_spatial\":[4,2],\"kernel\":[3,2],\"strides\":[1,2],\"pads\":[1,0],\"dilations\":[1,1]}"), "{text}");
        let back = crate::dcg::from_text(&text).unwrap();
        assert_eq!(back, g);
        assert_eq!(crate::dcg::sha256_hex(&back), crate::dcg::sha256_hex(&g));
        // the window is part of the hash: the same kernel with another stride is another graph
        let mut wide = window();
        wide.strides = vec![1, 3];
        let b2 = Block::conv(0, 40, Kind::Info, 4, Timescale::Inf, Format::F32, wide, &weight).unwrap();
        let g2 = CouplingGraph::with_blocks(fields.clone(), units.clone(), Vec::new(), vec![b2]).unwrap();
        assert_ne!(crate::dcg::sha256_hex(&g2), crate::dcg::sha256_hex(&g));
        // written out edge by edge it is the graph of the definition
        let plain = expand(&g, &|_, r, c| weight(r, c)).unwrap();
        assert_eq!(plain.couplings().len(), by_definition(0, 40).len());
        // a block whose ranges do not hold channels times positions is refused by the graph
        let mut wrong = b.clone();
        wrong.dst_count = 31;
        assert!(CouplingGraph::with_blocks(fields.clone(), units.clone(), Vec::new(), vec![wrong]).is_err());
        // a single coupling may sit beside the block where the window does not reach, not where it does
        let beside = Coupling::new(19, 40, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert!(!b.covers(19, 40) && b.covers(0, 40));
        assert!(CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![beside], vec![b.clone()]).is_ok());
        let inside = Coupling::new(0, 40, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert!(CouplingGraph::with_blocks(fields, units, vec![inside], vec![b]).is_err());
    }
}

/// The graph with every block written out as single couplings, `weight(block, row, column)` being the weight
/// from the block's sending unit `column` to its receiving unit `row` (checked against the block's SHA-256).
/// A graph without blocks comes back as it is. The result has another hash than the graph with blocks: it is
/// for the matcher and the run, not for the record.
pub fn expand(graph: &crate::coupling::CouplingGraph, weight: &dyn Fn(usize, u64, u64) -> f64) -> SplitResult<crate::coupling::CouplingGraph> {
    if graph.blocks().is_empty() {
        return Ok(graph.clone());
    }
    let mut couplings = graph.couplings().to_vec();
    for (k, block) in graph.blocks().iter().enumerate() {
        couplings.extend(block.couplings(&|row, column| weight(k, row, column))?);
    }
    Ok(crate::coupling::CouplingGraph::new(graph.fields().to_vec(), graph.units().to_vec(), couplings)?.with_shared(graph.shared().to_vec())?.with_sends(graph.sends().to_vec())?.with_held(graph.held().to_vec())?.with_deliveries(graph.deliveries().to_vec())?.with_reduction(graph.reduction())?.with_weights(graph.weights().to_vec())?)
}
