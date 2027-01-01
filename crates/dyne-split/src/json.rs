//! A small JSON reader and the string escaping of the canonical writers (issue #561). `no_std`, no dependencies.
//!
//! The reader keeps a number as its text ([`Value::Num`]), so the caller reads it exactly (an integer, or a decimal
//! through [`crate::rational::Rational::parse`]) instead of through a float. An object keeps its members in file
//! order and refuses a key given twice.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// A JSON value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    /// The number's text as written.
    Num(String),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Num(s) => s.parse().ok(),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }
}

/// A syntax error: the line (from 1) and what is wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    pub line: usize,
    pub reason: String,
}

struct Reader<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Reader<'_> {
    fn err<T>(&self, reason: impl Into<String>) -> Result<T, JsonError> {
        let line = 1 + self.s[..self.i.min(self.s.len())].iter().filter(|&&c| c == b'\n').count();
        Err(JsonError { line, reason: reason.into() })
    }

    fn ws(&mut self) {
        while let Some(&c) = self.s.get(self.i) {
            if c == b' ' || c == b'\n' || c == b'\r' || c == b'\t' {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<Value, JsonError> {
        self.ws();
        let Some(&c) = self.s.get(self.i) else { return self.err("the text ends where a value should be") };
        match c {
            b'n' if self.eat("null") => Ok(Value::Null),
            b't' if self.eat("true") => Ok(Value::Bool(true)),
            b'f' if self.eat("false") => Ok(Value::Bool(false)),
            b'"' => Ok(Value::Str(self.string()?)),
            b'[' | b'{' => {
                self.depth += 1;
                if self.depth > 64 {
                    return self.err("nested too deeply");
                }
                let v = if c == b'[' { self.array() } else { self.object() };
                self.depth -= 1;
                v
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.err(format!("unexpected character '{}'", c as char)),
        }
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let start = self.i;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        let digits = |r: &mut Self| {
            let a = r.i;
            while r.s.get(r.i).is_some_and(|c| c.is_ascii_digit()) {
                r.i += 1;
            }
            r.i > a
        };
        if !digits(self) {
            return self.err("a number needs digits");
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if !digits(self) {
                return self.err("a number needs digits after the point");
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !digits(self) {
                return self.err("a number needs digits in its exponent");
            }
        }
        // the slice is ASCII
        Ok(Value::Num(String::from_utf8_lossy(&self.s[start..self.i]).into_owned()))
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let Some(h) = self.s.get(self.i..self.i + 4) else { return self.err("a \\u escape needs 4 hex digits") };
        let mut v = 0u32;
        for &c in h {
            let Some(d) = (c as char).to_digit(16) else { return self.err("a \\u escape needs 4 hex digits") };
            v = v * 16 + d;
        }
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1; // the opening quote
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.s.get(self.i) else { return self.err("a string is not closed") };
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else { return self.err("a string is not closed") };
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut v = self.hex4()?;
                            if (0xd800..0xdc00).contains(&v) {
                                if !self.eat("\\u") {
                                    return self.err("half of a surrogate pair");
                                }
                                let lo = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&lo) {
                                    return self.err("half of a surrogate pair");
                                }
                                v = 0x10000 + ((v - 0xd800) << 10) + (lo - 0xdc00);
                            }
                            match char::from_u32(v) {
                                Some(ch) => ch,
                                None => return self.err("half of a surrogate pair"),
                            }
                        }
                        _ => return self.err("an unknown escape in a string"),
                    };
                    let mut b = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut b).as_bytes());
                }
                0..=0x1f => return self.err("a control character in a string"),
                _ => out.push(c),
            }
        }
        // the input was a &str and escapes were encoded as UTF-8, so this cannot fail
        String::from_utf8(out).or_else(|_| self.err("a string is not UTF-8"))
    }

    fn array(&mut self) -> Result<Value, JsonError> {
        self.i += 1;
        let mut out = Vec::new();
        self.ws();
        if self.eat("]") {
            return Ok(Value::Arr(out));
        }
        loop {
            out.push(self.value()?);
            self.ws();
            if self.eat("]") {
                return Ok(Value::Arr(out));
            }
            if !self.eat(",") {
                return self.err("expected ',' or ']' in an array");
            }
        }
    }

    fn object(&mut self) -> Result<Value, JsonError> {
        self.i += 1;
        let mut out: Vec<(String, Value)> = Vec::new();
        self.ws();
        if self.eat("}") {
            return Ok(Value::Obj(out));
        }
        loop {
            self.ws();
            if self.s.get(self.i) != Some(&b'"') {
                return self.err("expected a key in an object");
            }
            let key = self.string()?;
            if out.iter().any(|(k, _)| *k == key) {
                return self.err(format!("the key \"{key}\" is given twice"));
            }
            self.ws();
            if !self.eat(":") {
                return self.err("expected ':' after a key");
            }
            let v = self.value()?;
            out.push((key, v));
            self.ws();
            if self.eat("}") {
                return Ok(Value::Obj(out));
            }
            if !self.eat(",") {
                return self.err("expected ',' or '}' in an object");
            }
        }
    }
}

/// Reads one JSON value; anything but white space after it is an error.
pub fn parse(text: &str) -> Result<Value, JsonError> {
    let mut r = Reader { s: text.as_bytes(), i: 0, depth: 0 };
    let v = r.value()?;
    r.ws();
    if r.i != r.s.len() {
        return r.err("text after the value");
    }
    Ok(v)
}

/// Appends `s` as a JSON string, in one fixed way: `"` and `\` escaped, control characters as `\u00XX`, everything
/// else as it is (UTF-8).
pub fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_values() {
        let v = parse(r#" {"a": [1, -2.5e3, "x\n\u00e9\ud83d\ude00"], "b": null, "c": true} "#).unwrap();
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[0].as_u64(), Some(1));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[1], Value::Num("-2.5e3".into()));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[2].as_str(), Some("x\né😀"));
        assert!(v.get("b").unwrap().is_null());
        assert_eq!(v.get("c").unwrap().as_bool(), Some(true));
        assert!(v.get("d").is_none());
    }

    #[test]
    fn refuses_bad_text() {
        assert!(parse("").is_err());
        assert!(parse("{\"a\":1,\"a\":2}").is_err());
        assert!(parse("[1,]").is_err());
        assert!(parse("[1] x").is_err());
        assert!(parse("\"abc").is_err());
        assert!(parse("01x").is_err());
        assert_eq!(parse("[1,\n2,\n}").unwrap_err().line, 3);
    }

    #[test]
    fn writes_strings_one_way() {
        let mut s = String::new();
        write_str(&mut s, "a\"b\\c\n é");
        assert_eq!(s, "\"a\\\"b\\\\c\\u000a é\"");
        assert_eq!(parse(&s).unwrap().as_str(), Some("a\"b\\c\n é"));
    }
}
