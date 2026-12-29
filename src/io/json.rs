use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::{AppError, Result};

const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|map| map.get(key))
    }
}

pub fn parse_json(s: &str) -> Result<JsonValue> {
    let mut parser = Parser {
        src: s,
        bytes: s.as_bytes(),
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    if parser.pos >= parser.bytes.len() {
        return Err(AppError::Format("JSON input is empty".to_string()));
    }
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(AppError::Format(format!(
            "unexpected trailing token in JSON at byte offset {}",
            parser.pos
        )));
    }
    Ok(value)
}

pub fn to_json_string(v: &JsonValue) -> String {
    let mut out = String::new();
    write_value(v, &mut out);
    out
}

fn write_value(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if n.is_finite() {
                if *n == 0.0 {
                    out.push('0');
                } else {
                    let _ = write!(out, "{n}");
                }
            } else {
                out.push_str("null");
            }
        }
        JsonValue::String(s) => write_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (idx, (k, val)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_escaped_string(k, out);
                out.push(':');
                write_value(val, out);
            }
            out.push('}');
        }
    }
}

pub(crate) fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn enter(&mut self) -> Result<()> {
        if self.depth >= MAX_DEPTH {
            return Err(AppError::Format(format!(
                "JSON nesting depth exceeds limit ({MAX_DEPTH})"
            )));
        }
        self.depth += 1;
        Ok(())
    }

    fn exit(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            AppError::Format(format!(
                "unexpected end of JSON input at byte offset {}",
                self.pos
            ))
        })?;
        match b {
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(AppError::Format(format!(
                "unexpected byte 0x{other:02x} in JSON at byte offset {}",
                self.pos
            ))),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(AppError::Format(format!(
                "invalid JSON literal at byte offset {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| AppError::Format("unicode escape overflow".to_string()))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            AppError::Format(format!(
                "truncated \\u escape in JSON at byte offset {}",
                self.pos
            ))
        })?;
        let hex = std::str::from_utf8(slice).map_err(|_| {
            AppError::Format(format!(
                "non-ASCII \\u escape in JSON at byte offset {}",
                self.pos
            ))
        })?;
        let code = u16::from_str_radix(hex, 16).map_err(|_| {
            AppError::Format(format!(
                "invalid \\u escape '\\u{hex}' in JSON at byte offset {}",
                self.pos
            ))
        })?;
        self.pos = end;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(AppError::Format(format!(
                "expected '\"' at byte offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| {
                    AppError::Format("unterminated escape sequence in JSON string".to_string())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let first = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&first) {
                            if self.bytes.get(self.pos) != Some(&b'\\')
                                || self.bytes.get(self.pos + 1) != Some(&b'u')
                            {
                                return Err(AppError::Format(format!(
                                    "lone high surrogate 0x{first:04x} in JSON string"
                                )));
                            }
                            self.pos += 2;
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err(AppError::Format(format!(
                                    "invalid low surrogate 0x{second:04x} in JSON string"
                                )));
                            }
                            let scalar = 0x10000
                                + (((first - 0xD800) as u32) << 10)
                                + ((second - 0xDC00) as u32);
                            let ch = char::from_u32(scalar).ok_or_else(|| {
                                AppError::Format(format!(
                                    "invalid unicode scalar 0x{scalar:x} in JSON string"
                                ))
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err(AppError::Format(format!(
                                "unexpected low surrogate 0x{first:04x} in JSON string"
                            )));
                        } else {
                            let ch = char::from_u32(first as u32).ok_or_else(|| {
                                AppError::Format(format!(
                                    "invalid unicode escape 0x{first:04x} in JSON string"
                                ))
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(AppError::Format(format!(
                            "invalid escape '\\{}' in JSON string at byte offset {}",
                            other as char, self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(AppError::Format(format!(
                    "unescaped control character 0x{b:02x} in JSON string at byte offset {}",
                    self.pos
                )));
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let tail = &self.src[self.pos..];
                let ch = tail.chars().next().ok_or_else(|| {
                    AppError::Format(format!(
                        "invalid UTF-8 boundary in JSON string at byte offset {}",
                        self.pos
                    ))
                })?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(AppError::Format("unterminated JSON string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(AppError::Format(format!(
                    "invalid JSON number at byte offset {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(AppError::Format(format!(
                    "expected digit after decimal point in JSON number at byte offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(AppError::Format(format!(
                    "expected digit in JSON exponent at byte offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.src[start..self.pos];
        let val = slice.parse::<f64>().map_err(|_| {
            AppError::Format(format!(
                "invalid JSON number '{slice}' at byte offset {start}"
            ))
        })?;
        if !val.is_finite() {
            return Err(AppError::Format(format!(
                "JSON number '{slice}' is not finite"
            )));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.enter()?;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.exit();
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.exit();
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(AppError::Format(format!(
                        "expected ',' or ']' in JSON array at byte offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.enter()?;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.exit();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(AppError::Format(format!(
                    "expected ':' after JSON object key '{key}' at byte offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            if map.insert(key.clone(), value).is_some() {
                return Err(AppError::Format(format!(
                    "duplicate key '{key}' in JSON object"
                )));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.exit();
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(AppError::Format(format!(
                        "expected ',' or '}}' in JSON object at byte offset {}",
                        self.pos
                    )));
                }
            }
        }
    }
}
