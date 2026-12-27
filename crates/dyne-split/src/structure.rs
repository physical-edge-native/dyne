//! Problem graphs read from a model's own structure, and the splits that structure suggests (issue #472).
//!
//! Dyne splits a problem by the structure of the model the user brings (the maintainer's intent, #332): the
//! spatial neighbourhood of a field, the joint connectivity of a body, the computation graph of a neural network.
//! [`crate::build`] makes grids and dense networks from sizes; this module reads the structure from the model's file:
//!
//! - [`Body::from_mjcf`]: the joint tree of a body in MuJoCo's MJCF format (the `<body>` and `<joint>` elements
//!   under `<worldbody>`), with its limbs: the subtrees below the root body. [`Body::problem`] makes one vertex for
//!   the root (the trunk's state) and one per joint; a joint exchanges values with its parent joint and its child
//!   joints, and a limb's first joint with the root. [`Body::per_limb`] puts each limb on its own device.
//! - [`mlp_layers`]: a dense network's layers in consecutive groups, one group per device (a pipeline); with
//!   [`crate::build::mlp_rows`] (the rows of every layer in blocks) these are the two splits a network's computation
//!   graph suggests. The widths come from the network's file (`MlpVertices::widths_of` for `.dynm`).
//!
//! The general partitioners of [`crate::partition`] are the baseline to compare these with.
//!
//! The MJCF reader is deliberately small: it reads element names and the `name` attribute, nothing else (no
//! includes, defaults or attributes other than `name`); a body without a name gets one from its position.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::build::mlp_offsets;
use crate::{Problem, Split, Vertex};

/// A body's joint tree, read from MJCF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Body {
    /// The root body's name (the trunk).
    pub root: String,
    /// The limbs: the root's child bodies, in file order.
    pub limbs: Vec<String>,
    /// Joint names, in file order.
    pub joints: Vec<String>,
    /// `parent[j]`: the nearest joint above joint `j` in the tree, or `None` when it is the first of its limb.
    pub parent: Vec<Option<usize>>,
    /// `limb[j]`: the limb joint `j` belongs to (`None` for a joint on the root body itself).
    pub limb: Vec<Option<usize>>,
}

/// One XML tag: its name, whether it closes (`</x>`), whether it is empty (`<x/>`), and its `name` attribute.
pub(crate) struct Tag<'a> {
    pub(crate) name: &'a str,
    pub(crate) close: bool,
    pub(crate) empty: bool,
    pub(crate) attr_name: Option<&'a str>,
    /// The tag's text without the brackets, for reading other attributes with [`attr`].
    pub(crate) text: &'a str,
}

/// The tags of an XML text, skipping comments, declarations and processing instructions.
pub(crate) fn tags(xml: &str) -> Result<Vec<Tag<'_>>, String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find('<') {
        rest = &rest[i..];
        if rest.starts_with("<!--") {
            let end = rest.find("-->").ok_or("an unclosed comment")?;
            rest = &rest[end + 3..];
            continue;
        }
        let end = rest.find('>').ok_or("an unclosed tag")?;
        let body = &rest[1..end];
        rest = &rest[end + 1..];
        if body.starts_with('?') || body.starts_with('!') {
            continue;
        }
        let close = body.starts_with('/');
        let empty = body.ends_with('/');
        let inner = body.trim_start_matches('/').trim_end_matches('/').trim();
        let name = inner.split(|c: char| c.is_whitespace()).next().unwrap_or("");
        let attr_name = attr(inner, "name");
        out.push(Tag { name, close, empty, attr_name, text: inner });
    }
    Ok(out)
}

/// The value of attribute `key` in a tag's text (single or double quotes).
pub(crate) fn attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let mut s = tag;
    while let Some(i) = s.find(key) {
        let before_ok = i == 0 || s[..i].ends_with(|c: char| c.is_whitespace());
        let after = s[i + key.len()..].trim_start();
        if before_ok && after.starts_with('=') {
            let v = after[1..].trim_start();
            let q = v.chars().next()?;
            if q == '"' || q == '\'' {
                let end = v[1..].find(q)?;
                return Some(&v[1..1 + end]);
            }
        }
        s = &s[i + key.len()..];
    }
    None
}

impl Body {
    /// Reads the joint tree under `<worldbody>`: the first `<body>` there is the root; its child bodies are the
    /// limbs; every `<joint>` belongs to the body it is written in. `<freejoint>` (the root's free motion) is not a
    /// joint between parts and is skipped.
    pub fn from_mjcf(xml: &str) -> Result<Body, String> {
        let tags = tags(xml)?;
        let start = tags.iter().position(|t| t.name == "worldbody" && !t.close).ok_or("no <worldbody>")?;
        // the stack of open bodies: (name, limb index, the last joint written in it or above it)
        let mut stack: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
        let mut body = Body { root: String::new(), limbs: Vec::new(), joints: Vec::new(), parent: Vec::new(), limb: Vec::new() };
        let mut unnamed = 0usize;
        for t in &tags[start + 1..] {
            match (t.name, t.close) {
                ("worldbody", true) => break,
                ("body", false) => {
                    let name = match t.attr_name {
                        Some(n) => n.to_string(),
                        None => {
                            unnamed += 1;
                            format!("body{unnamed}")
                        }
                    };
                    let (limb, above) = match stack.len() {
                        0 => {
                            if !body.root.is_empty() {
                                return Err("more than one body directly under <worldbody>".into());
                            }
                            body.root = name.clone();
                            (None, None)
                        }
                        1 => {
                            body.limbs.push(name.clone());
                            (Some(body.limbs.len() - 1), None)
                        }
                        _ => {
                            let top = stack.last().unwrap();
                            (top.1, top.2)
                        }
                    };
                    if t.empty {
                        continue; // a body with nothing inside
                    }
                    stack.push((name, limb, above));
                }
                ("body", true) => {
                    stack.pop().ok_or("a </body> without its <body>")?;
                }
                ("joint", false) => {
                    let top = stack.last_mut().ok_or("a <joint> outside any body")?;
                    let j = body.joints.len();
                    body.joints.push(t.attr_name.map_or_else(|| format!("joint{j}"), |n| n.to_string()));
                    body.parent.push(top.2);
                    body.limb.push(top.1);
                    top.2 = Some(j);
                }
                _ => {}
            }
        }
        if body.root.is_empty() {
            return Err("no body under <worldbody>".into());
        }
        if !stack.is_empty() {
            return Err("a <body> is not closed".into());
        }
        Ok(body)
    }

    /// Vertex number of the root (the trunk's state).
    pub const ROOT: usize = 0;

    /// Vertex number of joint `j`.
    pub fn vertex(&self, j: usize) -> usize {
        1 + j
    }

    /// The problem graph: the root, then one vertex per joint. A joint needs its parent joint (or the root, for the
    /// first joint of a limb or a joint on the root body) and its child joints; the root needs the first joint of
    /// every limb. `root` and `joint` give the cost model's figures for each kind of vertex.
    pub fn problem(&self, root: Vertex, joint: Vertex) -> Problem {
        let mut p = Problem::default();
        p.add(root);
        for _ in &self.joints {
            p.add(joint);
        }
        for (j, &par) in self.parent.iter().enumerate() {
            let up = par.map_or(Self::ROOT, |q| self.vertex(q));
            p.need(self.vertex(j), up);
            p.need(up, self.vertex(j));
        }
        p
    }

    /// The split by limbs: limb `k` on device `limb_devices[k]`, the root and its own joints on `root_device`.
    pub fn per_limb(&self, limb_devices: &[usize], root_device: usize) -> Split {
        assert_eq!(limb_devices.len(), self.limbs.len(), "one device per limb");
        let mut device = Vec::with_capacity(1 + self.joints.len());
        device.push(root_device);
        for l in &self.limb {
            device.push(l.map_or(root_device, |k| limb_devices[k]));
        }
        Split { device }
    }
}

/// A dense network's layers in `parts` consecutive groups, as even as the layer count allows (the first
/// `layers % parts` groups get one layer more); the inputs go with the first group. A pipeline split: each device
/// holds whole layers and passes one layer's outputs to the next.
pub fn mlp_layers(widths: &[usize], parts: usize) -> Split {
    let layers = widths.len() - 1;
    assert!(parts >= 1 && parts <= layers, "between 1 and {layers} groups");
    let off = mlp_offsets(widths);
    let mut device = alloc::vec![0; off[widths.len()]];
    let (base, extra) = (layers / parts, layers % parts);
    let mut l = 1;
    for d in 0..parts {
        let n = base + usize::from(d < extra);
        for layer in l..l + n {
            device[off[layer]..off[layer + 1]].fill(d);
        }
        l += n;
    }
    Split { device }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::mlp;

    const QUAD: &str = r#"<mujoco model="q"><!-- a comment <body> -->
      <worldbody>
        <body name="trunk"><freejoint/>
          <body name="FL"><joint name="FL_hip"/><body><joint name="FL_knee"/></body></body>
          <body name="FR"><joint name="FR_hip"/><joint name="FR_abd"/></body>
          <body name='tail'/>
        </body>
      </worldbody></mujoco>"#;

    #[test]
    fn reads_the_joint_tree() {
        let b = Body::from_mjcf(QUAD).unwrap();
        assert_eq!(b.root, "trunk");
        assert_eq!(b.limbs, ["FL", "FR", "tail"]);
        assert_eq!(b.joints, ["FL_hip", "FL_knee", "FR_hip", "FR_abd"]);
        assert_eq!(b.parent, [None, Some(0), None, Some(2)]);
        assert_eq!(b.limb, [Some(0), Some(0), Some(1), Some(1)]);
    }

    #[test]
    fn graph_and_per_limb_split() {
        let b = Body::from_mjcf(QUAD).unwrap();
        let v = Vertex { ops: 1.0, memory: 8, out_bytes: 8, raw_owner: None };
        let p = b.problem(v, v);
        assert_eq!(p.len(), 5);
        let mut root_in = p.inputs[0].clone();
        root_in.sort();
        assert_eq!(root_in, [1, 3]); // the first joint of each limb with joints
        assert_eq!(p.inputs[2], [1]); // FL_knee needs FL_hip
        let s = b.per_limb(&[0, 1, 2], 3);
        assert_eq!(s.device, [3, 0, 0, 1, 1]);
    }

    #[test]
    fn errors_are_reported() {
        assert!(Body::from_mjcf("<mujoco/>").is_err());
        assert!(Body::from_mjcf("<worldbody><body name='a'><joint/></worldbody>").is_err());
        assert!(Body::from_mjcf("<worldbody><body name='a'/><body name='b'/></worldbody>").is_err());
    }

    #[test]
    fn layers_in_groups() {
        let w = [2, 3, 2, 1];
        let p = mlp(&w);
        let s = mlp_layers(&w, 2);
        assert_eq!(s.device.len(), p.len());
        // inputs and layers 1, 2 on device 0; layer 3 on device 1
        assert_eq!(s.device, [0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(mlp_layers(&w, 3).device, [0, 0, 0, 0, 0, 1, 1, 2]);
    }
}
