//! A reader for the part of YAML that `device.yaml` and `resource.yaml` use (issue #561), hand-written so that
//! the crate needs no dependency and stays `no_std`.
//!
//! Read: block mappings (`key: value`), block sequences (`- item`, also of mappings), flow sequences
//! (`[a, b]`) and flow mappings (`{a: 1}`) that may run over several lines, plain and quoted scalars, comments, and
//! one leading `---`. Not read, and reported as an error with the line: tabs in the indentation, anchors and
//! aliases, tags, block scalars (`|`, `>`), several documents, a key given twice.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// A parse error: the line (counted from 1) and the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct YamlError {
    pub line: usize,
    pub reason: String,
}

fn err<T>(line: usize, reason: impl Into<String>) -> Result<T, YamlError> {
    Err(YamlError { line, reason: reason.into() })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Value {
    /// A blank value, `~` or `null`.
    Null,
    /// A scalar's text; `quoted` if it was written in quotes (then it is a string whatever it looks like).
    Scalar { text: String, quoted: bool },
    Seq(Vec<Node>),
    /// Keys in the order written, without repeats.
    Map(Vec<(String, Node)>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Node {
    pub line: usize,
    pub value: Value,
}

struct Line {
    number: usize,
    indent: usize,
    text: String,
}

/// The text of a line without its comment and trailing blanks.
fn strip_comment(s: &str) -> &str {
    let b = s.as_bytes();
    let mut quote = 0u8;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if quote != 0 {
            if c == b'\\' && quote == b'"' {
                i += 1;
            } else if c == quote {
                quote = 0;
            }
        } else if (c == b'"' || c == b'\'') && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            quote = c;
        } else if c == b'#' && (i == 0 || b[i - 1] == b' ' || b[i - 1] == b'\t') {
            return s[..i].trim_end();
        }
        i += 1;
    }
    s.trim_end()
}

/// How many brackets are open at the end of `s` (outside quotes).
fn open_brackets(s: &str) -> i32 {
    let (mut depth, mut quote, mut skip) = (0, '\0', false);
    for c in s.chars() {
        if skip {
            skip = false;
        } else if quote != '\0' {
            if c == '\\' && quote == '"' {
                skip = true;
            } else if c == quote {
                quote = '\0';
            }
        } else {
            match c {
                '"' | '\'' => quote = c,
                '[' | '{' => depth += 1,
                ']' | '}' => depth -= 1,
                _ => {}
            }
        }
    }
    depth
}

/// Reads one YAML document.
pub(crate) fn parse(text: &str) -> Result<Node, YamlError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines: Vec<Line> = Vec::new();
    let mut seen_content = false;
    for (i, raw) in text.lines().enumerate() {
        let number = i + 1;
        let body = strip_comment(raw);
        if body.trim().is_empty() {
            continue;
        }
        let rest = body.trim_start_matches(' ');
        if rest.starts_with('\t') {
            return err(number, "a tab in the indentation (use spaces)");
        }
        if rest == "---" {
            if seen_content {
                return err(number, "a second document (only one is read)");
            }
            continue;
        }
        if rest == "..." {
            return err(number, "a document end marker (not read)");
        }
        seen_content = true;
        lines.push(Line { number, indent: body.len() - rest.len(), text: rest.to_string() });
    }
    if lines.is_empty() {
        return Ok(Node { line: 1, value: Value::Null });
    }
    let mut p = Parser { lines, pos: 0 };
    let indent = p.lines[0].indent;
    let node = p.block(indent)?;
    if p.pos < p.lines.len() {
        return err(p.lines[p.pos].number, "the indentation does not match any open block");
    }
    Ok(node)
}

struct Parser {
    lines: Vec<Line>,
    pos: usize,
}

/// Splits `key: rest` at the first `:` that ends the key (followed by a blank or the end, outside quotes).
fn split_key(s: &str) -> Option<(&str, &str)> {
    let b = s.as_bytes();
    let mut quote = 0u8;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if quote != 0 {
            if c == b'\\' && quote == b'"' {
                i += 1;
            } else if c == quote {
                quote = 0;
            }
        } else if (c == b'"' || c == b'\'') && i == 0 {
            quote = c;
        } else if c == b'[' || c == b'{' {
            if i == 0 {
                return None;
            }
        } else if c == b':' && (i + 1 == b.len() || b[i + 1] == b' ') {
            return Some((s[..i].trim_end(), s[i + 1..].trim_start()));
        }
        i += 1;
    }
    None
}

fn is_seq_item(s: &str) -> bool {
    s == "-" || s.starts_with("- ")
}

impl Parser {
    /// A block (mapping or sequence) whose lines are at exactly `indent`.
    fn block(&mut self, indent: usize) -> Result<Node, YamlError> {
        let line = self.lines[self.pos].number;
        if is_seq_item(&self.lines[self.pos].text) {
            let items = self.items(indent)?;
            self.check_dedent(indent)?;
            return Ok(Node { line, value: Value::Seq(items) });
        }
        if split_key(&self.lines[self.pos].text).is_none() {
            // a document or an item that is a single scalar or flow collection
            let text = self.lines[self.pos].text.clone();
            return self.inline(text, line);
        }
        let mut entries: Vec<(String, Node)> = Vec::new();
        while self.pos < self.lines.len() && self.lines[self.pos].indent == indent {
            let number = self.lines[self.pos].number;
            let text = self.lines[self.pos].text.clone();
            if is_seq_item(&text) {
                break;
            }
            let Some((key, rest)) = split_key(&text) else {
                return err(number, "expected `key: value`");
            };
            let key = match scalar(key, number)? {
                Value::Scalar { text, .. } => text,
                _ => return err(number, "a key must be a plain or quoted scalar"),
            };
            if entries.iter().any(|(k, _)| *k == key) {
                return err(number, format!("the key `{key}` is given twice"));
            }
            let node = if rest.is_empty() {
                self.pos += 1;
                self.child(indent, number, true)?
            } else {
                self.inline(rest.to_string(), number)?
            };
            entries.push((key, node));
        }
        self.check_dedent(indent)?;
        Ok(Node { line, value: Value::Map(entries) })
    }

    /// The items of a block sequence whose `-` are at exactly `indent`.
    fn items(&mut self, indent: usize) -> Result<Vec<Node>, YamlError> {
        let mut items = Vec::new();
        while self.pos < self.lines.len() && self.lines[self.pos].indent == indent && is_seq_item(&self.lines[self.pos].text) {
            let number = self.lines[self.pos].number;
            let rest = self.lines[self.pos].text[1..].trim_start().to_string();
            if rest.is_empty() {
                self.pos += 1;
                items.push(self.child(indent, number, false)?);
            } else if split_key(&rest).is_some() || is_seq_item(&rest) {
                // "- key: value" or "- - item": a block that starts on the item's line, at the column of its text
                let l = &mut self.lines[self.pos];
                let column = l.indent + (l.text.len() - rest.len());
                l.indent = column;
                l.text = rest;
                items.push(self.block(column)?);
            } else {
                items.push(self.inline(rest, number)?);
            }
        }
        Ok(items)
    }

    /// After a block at `indent` ends, the next line must be less indented.
    fn check_dedent(&self, indent: usize) -> Result<(), YamlError> {
        match self.lines.get(self.pos) {
            Some(l) if l.indent > indent => err(l.number, "the indentation does not match any open block"),
            Some(l) if l.indent == indent => err(l.number, "a mapping entry and a sequence item at the same level"),
            _ => Ok(()),
        }
    }

    /// The value of a key or item whose own line had none: the more indented block that follows, a sequence at the
    /// same indentation (under a key only), or null.
    fn child(&mut self, indent: usize, line: usize, under_key: bool) -> Result<Node, YamlError> {
        match self.lines.get(self.pos) {
            Some(l) if l.indent > indent => {
                let i = l.indent;
                self.block(i)
            }
            Some(l) if under_key && l.indent == indent && is_seq_item(&l.text) => {
                // the sequence ends where the parent mapping's next key begins, which `block` treats as its end
                let line = l.number;
                let items = self.items(indent)?;
                if let Some(l) = self.lines.get(self.pos) {
                    if l.indent > indent {
                        return err(l.number, "the indentation does not match any open block");
                    }
                }
                Ok(Node { line, value: Value::Seq(items) })
            }
            _ => Ok(Node { line, value: Value::Null }),
        }
    }

    /// A value written on the current line (and, for an open flow collection, the lines that close it). Advances
    /// past the lines it uses.
    fn inline(&mut self, mut text: String, line: usize) -> Result<Node, YamlError> {
        self.pos += 1;
        if text.starts_with('[') || text.starts_with('{') {
            while open_brackets(&text) > 0 {
                let Some(l) = self.lines.get(self.pos) else {
                    return err(line, "a `[` or `{` is not closed");
                };
                text.push(' ');
                text.push_str(&l.text);
                self.pos += 1;
            }
            let mut f = Flow { s: text.as_bytes(), text: &text, i: 0, line };
            let node = f.value()?;
            f.blanks();
            if f.i != f.s.len() {
                return err(line, "text after the end of a `[...]` or `{...}`");
            }
            return Ok(node);
        }
        Ok(Node { line, value: scalar(&text, line)? })
    }
}

/// A plain or quoted scalar.
fn scalar(s: &str, line: usize) -> Result<Value, YamlError> {
    let s = s.trim();
    let Some(first) = s.chars().next() else {
        return Ok(Value::Null);
    };
    match first {
        '"' => {
            let mut out = String::new();
            let mut chars = s[1..].chars();
            loop {
                match chars.next() {
                    None => return err(line, "a `\"` is not closed"),
                    Some('"') => break,
                    Some('\\') => match chars.next() {
                        Some('"') => out.push('"'),
                        Some('\\') => out.push('\\'),
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        _ => return err(line, "an escape other than \\\" \\\\ \\n \\t in a quoted string"),
                    },
                    Some(c) => out.push(c),
                }
            }
            if !chars.as_str().trim().is_empty() {
                return err(line, "text after a closing quote");
            }
            Ok(Value::Scalar { text: out, quoted: true })
        }
        '\'' => {
            let body = &s[1..];
            let mut out = String::new();
            let mut chars = body.chars().peekable();
            loop {
                match chars.next() {
                    None => return err(line, "a `'` is not closed"),
                    Some('\'') if chars.peek() == Some(&'\'') => {
                        chars.next();
                        out.push('\'');
                    }
                    Some('\'') => break,
                    Some(c) => out.push(c),
                }
            }
            if chars.any(|c| c != ' ') {
                return err(line, "text after a closing quote");
            }
            Ok(Value::Scalar { text: out, quoted: true })
        }
        '&' | '*' => err(line, "an anchor or alias (not read)"),
        '!' => err(line, "a tag (not read)"),
        '|' | '>' => err(line, "a block scalar (not read)"),
        '[' | ']' | '{' | '}' | ',' | '%' | '@' | '`' => err(line, format!("unexpected `{first}`")),
        _ => {
            if s == "~" || s == "null" {
                Ok(Value::Null)
            } else {
                Ok(Value::Scalar { text: s.to_string(), quoted: false })
            }
        }
    }
}

/// A flow collection on one (joined) line.
struct Flow<'a> {
    s: &'a [u8],
    text: &'a str,
    i: usize,
    line: usize,
}

impl Flow<'_> {
    fn blanks(&mut self) {
        while self.i < self.s.len() && self.s[self.i] == b' ' {
            self.i += 1;
        }
    }

    fn value(&mut self) -> Result<Node, YamlError> {
        self.blanks();
        let line = self.line;
        match self.s.get(self.i) {
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.blanks();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        break;
                    }
                    items.push(self.value()?);
                    self.separator(b']')?;
                }
                Ok(Node { line, value: Value::Seq(items) })
            }
            Some(b'{') => {
                self.i += 1;
                let mut entries: Vec<(String, Node)> = Vec::new();
                loop {
                    self.blanks();
                    if self.s.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        break;
                    }
                    let key = match self.token(true)? {
                        Value::Scalar { text, .. } => text,
                        _ => return err(line, "a key must be a plain or quoted scalar"),
                    };
                    self.blanks();
                    if self.s.get(self.i) != Some(&b':') {
                        return err(line, format!("expected `:` after the key `{key}`"));
                    }
                    self.i += 1;
                    if entries.iter().any(|(k, _)| *k == key) {
                        return err(line, format!("the key `{key}` is given twice"));
                    }
                    let v = self.value()?;
                    entries.push((key, v));
                    self.separator(b'}')?;
                }
                Ok(Node { line, value: Value::Map(entries) })
            }
            Some(_) => Ok(Node { line, value: self.token(false)? }),
            None => err(line, "a `[` or `{` is not closed"),
        }
    }

    /// After an item: a comma, or the closing bracket (left for the caller's loop).
    fn separator(&mut self, close: u8) -> Result<(), YamlError> {
        self.blanks();
        match self.s.get(self.i) {
            Some(b',') => {
                self.i += 1;
                Ok(())
            }
            Some(&c) if c == close => Ok(()),
            _ => err(self.line, format!("expected `,` or `{}`", close as char)),
        }
    }

    /// A scalar inside a flow collection: quoted, or plain up to `,`, a closing bracket, or (for a key) `:`.
    fn token(&mut self, key: bool) -> Result<Value, YamlError> {
        self.blanks();
        let start = self.i;
        if let Some(&q) = self.s.get(self.i).filter(|c| **c == b'"' || **c == b'\'') {
            self.i += 1;
            while self.i < self.s.len() {
                let c = self.s[self.i];
                if c == b'\\' && q == b'"' {
                    self.i += 1;
                } else if c == q {
                    if q == b'\'' && self.s.get(self.i + 1) == Some(&b'\'') {
                        self.i += 1;
                    } else {
                        break;
                    }
                }
                self.i += 1;
            }
            if self.i >= self.s.len() {
                return err(self.line, "a quote is not closed");
            }
            self.i += 1;
            return scalar(&self.text[start..self.i], self.line);
        }
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == b',' || c == b']' || c == b'}' || c == b'[' || c == b'{' {
                break;
            }
            if c == b':' && (key || self.s.get(self.i + 1).is_none_or(|n| *n == b' ')) {
                break;
            }
            self.i += 1;
        }
        scalar(&self.text[start..self.i], self.line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A compact text of a node, to compare structures in the tests.
    fn show(n: &Node) -> String {
        match &n.value {
            Value::Null => "~".into(),
            Value::Scalar { text, quoted: false } => text.clone(),
            Value::Scalar { text, quoted: true } => format!("{text:?}"),
            Value::Seq(v) => format!("[{}]", v.iter().map(show).collect::<Vec<_>>().join(",")),
            Value::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{k}:{}", show(v))).collect::<Vec<_>>().join(",")),
        }
    }

    fn ok(text: &str) -> String {
        show(&parse(text).unwrap())
    }

    #[test]
    fn blocks_flows_and_scalars() {
        let text = "\
# a comment
version: 1
networks:                       # the networks
  - id: room-wifi
    kind: wireless
    devices: [mcu-0, mcu-1,
              gateway]   # joined
  - id: uplink
    devices:
    - gateway
    - cloud-gpu
devices:
  - id: mcu-0
    pos: [0.0, -1.5, 1.2]
    name: \"a # b: c\"
    zone: 'it''s'
    extra: {a: 1, b: [x, y], c: {d: ~}}
    blank:
  -
    id: last
";
        assert_eq!(
            ok(text),
            "{version:1,networks:[{id:room-wifi,kind:wireless,devices:[mcu-0,mcu-1,gateway]},\
             {id:uplink,devices:[gateway,cloud-gpu]}],devices:[{id:mcu-0,pos:[0.0,-1.5,1.2],name:\"a # b: c\",\
             zone:\"it's\",extra:{a:1,b:[x,y],c:{d:~}},blank:~},{id:last}]}"
        );
        assert_eq!(ok(""), "~");
        assert_eq!(ok("---\n- a\n- - b\n  - c\n- {}\n- []\n"), "[a,[b,c],{},[]]");
        assert_eq!(ok("a: http://x/y\nb: 12:30\n"), "{a:http://x/y,b:12:30}");
        assert_eq!(ok("a: 1\nb:\n  c: 2\n"), ok("{a: 1, b: {c: 2}}"));
    }

    #[test]
    fn errors_name_the_line() {
        for (text, line) in [
            ("a: 1\n\tb: 2\n", 2),
            ("a: 1\na: 2\n", 2),
            ("a: [1, 2\n", 1),
            ("a: &x 1\n", 1),
            ("a: !!str 1\n", 1),
            ("a: |\n  text\n", 1),
            ("a: 1\n---\nb: 2\n", 2),
            ("a:\n  b: 1\n c: 2\n", 3),
            ("a: 1\n  b: 2\n", 2),
            ("a: \"open\n", 1),
            ("a: [1, 2] 3\n", 1),
            ("a: {b 1}\n", 1),
            ("- a\nb: 1\n", 2),
            ("a: 1\n- b\n", 2),
            ("a: 1\njust text\n", 2),
        ] {
            let e = parse(text).expect_err(text);
            assert_eq!(e.line, line, "{text:?}: {}", e.reason);
        }
    }
}
