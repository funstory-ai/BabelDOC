use std::{
    fmt, fs,
    path::{Path, PathBuf},
};

/// Zero-cost compile-time marker for tracked compatibility quirks.
///
/// Collected statically by `collect_from_source` / `collect_from_dir`.
#[macro_export]
macro_rules! known_wrong {
    (
        id = $id:literal,
        stage = $stage:literal,
        summary = $summary:literal,
        stage2_note = $stage2_note:literal $(,)?
    ) => {
        const _: () = {
            let _ = ($id, $stage, $summary, $stage2_note);
        };
    };
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct KnownWrongEntry {
    pub id: String,
    pub stage: String,
    pub summary: String,
    pub stage2_note: String,
    pub file: PathBuf,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectError {
    pub file: PathBuf,
    pub line: usize,
    pub message: String,
}

impl fmt::Display for CollectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.file.display(), self.line, self.message)
    }
}

impl std::error::Error for CollectError {}

/// Recursively collects all `known_wrong!(...)` invocations under `root` (`.rs` files only).
pub fn collect_from_dir(root: &Path) -> Result<Vec<KnownWrongEntry>, CollectError> {
    let mut files = Vec::new();
    collect_rs_files(root, &mut files)?;
    files.sort();
    let mut out = Vec::new();
    for file in files {
        let source = fs::read_to_string(&file).map_err(|err| CollectError {
            file: file.clone(),
            line: 0,
            message: format!("failed to read file: {err}"),
        })?;
        out.extend(collect_from_source(&file, &source)?);
    }
    Ok(out)
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CollectError> {
    let entries = fs::read_dir(dir).map_err(|err| CollectError {
        file: dir.to_path_buf(),
        line: 0,
        message: format!("failed to read dir: {err}"),
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| CollectError {
            file: dir.to_path_buf(),
            line: 0,
            message: format!("failed to read dir entry: {err}"),
        })?;
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            collect_rs_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Scans a single Rust source string for `known_wrong!(...)` invocations.
pub fn collect_from_source(file: &Path, source: &str) -> Result<Vec<KnownWrongEntry>, CollectError> {
    let mut scanner = Scanner::new(file, source);
    scanner.scan()
}

struct Scanner<'a> {
    file: &'a Path,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> Scanner<'a> {
    fn new(file: &'a Path, source: &'a str) -> Self {
        Self {
            file,
            bytes: source.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    fn scan(&mut self) -> Result<Vec<KnownWrongEntry>, CollectError> {
        let mut entries = Vec::new();
        while self.pos < self.bytes.len() {
            self.skip_trivia_and_strings();
            if self.pos >= self.bytes.len() {
                break;
            }
            if is_ident_start(self.bytes[self.pos]) {
                let start = self.pos;
                let start_line = self.line;
                let ident = self.read_ident();
                if ident == "macro_rules" {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b'!') {
                        self.advance();
                        self.skip_ws_and_comments();
                        if self.peek().is_some_and(is_ident_start) {
                            let macro_name = self.read_ident();
                            if macro_name == "known_wrong" {
                                self.skip_ws_and_comments();
                                if let Some(close) = self.peek().and_then(matching_delim) {
                                    self.advance();
                                    self.skip_balanced(close)?;
                                }
                            }
                        }
                    }
                    continue;
                }
                if ident == "known_wrong" && !is_preceded_by_field_or_non_path(self.bytes, start) {
                    let saved_pos = self.pos;
                    let saved_line = self.line;
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b'!') {
                        self.advance();
                        self.skip_ws_and_comments();
                        let Some(close) = self.peek().and_then(matching_delim) else {
                            return Err(self.err(start_line, "expected `(`, `{`, or `[` after `known_wrong!`"));
                        };
                        self.advance();
                        let body = self.read_balanced(close, start_line)?;
                        entries.push(parse_entry(self.file, start_line, &body)?);
                        continue;
                    }
                    self.pos = saved_pos;
                    self.line = saved_line;
                }
            } else {
                self.advance();
            }
        }
        Ok(entries)
    }

    fn err(&self, line: usize, message: impl Into<String>) -> CollectError {
        CollectError {
            file: self.file.to_path_buf(),
            line,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_trivia_and_strings(&mut self) {
        loop {
            let before = self.pos;
            self.skip_ws_and_comments();
            if self.try_skip_string_or_char() {
                continue;
            }
            if self.pos == before {
                break;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.advance();
            } else if b == b'/' && self.bytes.get(self.pos + 1) == Some(&b'/') {
                while let Some(c) = self.advance() {
                    if c == b'\n' {
                        break;
                    }
                }
            } else if b == b'/' && self.bytes.get(self.pos + 1) == Some(&b'*') {
                self.advance();
                self.advance();
                let mut depth = 1usize;
                while depth > 0 {
                    let Some(c) = self.advance() else { break };
                    if c == b'/' && self.peek() == Some(b'*') {
                        self.advance();
                        depth += 1;
                    } else if c == b'*' && self.peek() == Some(b'/') {
                        self.advance();
                        depth -= 1;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn try_skip_string_or_char(&mut self) -> bool {
        let b = match self.peek() {
            Some(b) => b,
            None => return false,
        };
        if b == b'"' {
            self.skip_quoted(b'"');
            return true;
        }
        if (b == b'r' || b == b'b') && self.try_skip_prefixed_string() {
            return true;
        }
        if b == b'\'' {
            // Distinguish char literal `'a'` / `'\n'` from lifetime `'a`.
            if let Some(after) = self.bytes.get(self.pos + 1).copied() {
                if after == b'\\' {
                    self.skip_quoted(b'\'');
                    return true;
                } else if after != b'\n' && self.bytes.get(self.pos + 2) == Some(&b'\'') {
                    self.advance();
                    self.advance();
                    self.advance();
                    return true;
                }
            }
        }
        false
    }

    fn try_skip_prefixed_string(&mut self) -> bool {
        let mut p = self.pos;
        if self.bytes.get(p) == Some(&b'b') {
            p += 1;
        }
        if self.bytes.get(p) == Some(&b'r') {
            p += 1;
            let mut hashes = 0usize;
            while self.bytes.get(p) == Some(&b'#') {
                hashes += 1;
                p += 1;
            }
            if self.bytes.get(p) == Some(&b'"') {
                while self.pos <= p {
                    self.advance();
                }
                while let Some(c) = self.advance() {
                    if c == b'"' {
                        let mut matched = true;
                        for offset in 0..hashes {
                            if self.bytes.get(self.pos + offset) != Some(&b'#') {
                                matched = false;
                                break;
                            }
                        }
                        if matched {
                            for _ in 0..hashes {
                                self.advance();
                            }
                            break;
                        }
                    }
                }
                return true;
            }
        } else if self.bytes.get(self.pos) == Some(&b'b') && self.bytes.get(p) == Some(&b'"') {
            self.advance();
            self.skip_quoted(b'"');
            return true;
        }
        false
    }

    fn skip_quoted(&mut self, quote: u8) {
        self.advance();
        while let Some(c) = self.advance() {
            if c == b'\\' {
                self.advance();
            } else if c == quote {
                break;
            }
        }
    }

    fn read_ident(&mut self) -> String {
        let start = self.pos;
        self.advance();
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance();
            } else {
                break;
            }
        }
        String::from_utf8_lossy(&self.bytes[start..self.pos]).into_owned()
    }

    fn skip_balanced(&mut self, close: u8) -> Result<(), CollectError> {
        let line = self.line;
        let _ = self.read_balanced(close, line)?;
        Ok(())
    }

    fn read_balanced(&mut self, close: u8, start_line: usize) -> Result<String, CollectError> {
        let start = self.pos;
        let mut stack = vec![close];
        while !stack.is_empty() {
            if self.pos >= self.bytes.len() {
                return Err(self.err(start_line, "unterminated `known_wrong!` invocation"));
            }
            self.skip_ws_and_comments();
            if self.try_skip_string_or_char() {
                continue;
            }
            let Some(b) = self.advance() else {
                return Err(self.err(start_line, "unterminated `known_wrong!` invocation"));
            };
            if let Some(expected_close) = matching_delim(b) {
                stack.push(expected_close);
            } else if b == b')' || b == b'}' || b == b']' {
                if stack.last().copied() != Some(b) {
                    return Err(self.err(start_line, "mismatched delimiter inside `known_wrong!`"));
                }
                stack.pop();
            }
        }
        Ok(String::from_utf8_lossy(&self.bytes[start..self.pos - 1]).into_owned())
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_preceded_by_field_or_non_path(bytes: &[u8], start: usize) -> bool {
    let mut i = start;
    while i > 0 && bytes[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    i > 0 && bytes[i - 1] == b'.'
}

fn matching_delim(open: u8) -> Option<u8> {
    match open {
        b'(' => Some(b')'),
        b'{' => Some(b'}'),
        b'[' => Some(b']'),
        _ => None,
    }
}

fn parse_entry(file: &Path, line: usize, body: &str) -> Result<KnownWrongEntry, CollectError> {
    let mut scanner = Scanner::new(file, body);
    scanner.line = line;
    let mut id = None;
    let mut stage = None;
    let mut summary = None;
    let mut stage2_note = None;

    loop {
        scanner.skip_ws_and_comments();
        if scanner.pos >= scanner.bytes.len() {
            break;
        }
        if !scanner.peek().is_some_and(is_ident_start) {
            return Err(scanner.err(scanner.line, "expected field name (`id`, `stage`, `summary`, `stage2_note`)"));
        }
        let key = scanner.read_ident();
        scanner.skip_ws_and_comments();
        if scanner.advance() != Some(b'=') {
            return Err(scanner.err(scanner.line, format!("expected `=` after `{key}`")));
        }
        scanner.skip_ws_and_comments();
        let value = read_string_literal(&mut scanner)?;
        match key.as_str() {
            "id" => {
                if id.replace(value).is_some() {
                    return Err(scanner.err(scanner.line, "duplicate `id` field"));
                }
            }
            "stage" => {
                if stage.replace(value).is_some() {
                    return Err(scanner.err(scanner.line, "duplicate `stage` field"));
                }
            }
            "summary" => {
                if summary.replace(value).is_some() {
                    return Err(scanner.err(scanner.line, "duplicate `summary` field"));
                }
            }
            "stage2_note" => {
                if stage2_note.replace(value).is_some() {
                    return Err(scanner.err(scanner.line, "duplicate `stage2_note` field"));
                }
            }
            other => {
                return Err(scanner.err(scanner.line, format!("unknown `known_wrong!` field `{other}`")));
            }
        }
        scanner.skip_ws_and_comments();
        if scanner.pos < scanner.bytes.len() {
            if scanner.advance() != Some(b',') {
                return Err(scanner.err(scanner.line, "expected `,` between `known_wrong!` fields"));
            }
        }
    }

    Ok(KnownWrongEntry {
        id: id.ok_or_else(|| scanner.err(line, "missing `id` field in `known_wrong!`"))?,
        stage: stage.ok_or_else(|| scanner.err(line, "missing `stage` field in `known_wrong!`"))?,
        summary: summary
            .ok_or_else(|| scanner.err(line, "missing `summary` field in `known_wrong!`"))?,
        stage2_note: stage2_note
            .ok_or_else(|| scanner.err(line, "missing `stage2_note` field in `known_wrong!`"))?,
        file: file.to_path_buf(),
        line,
    })
}

fn read_string_literal(scanner: &mut Scanner<'_>) -> Result<String, CollectError> {
    let start_line = scanner.line;
    match scanner.peek() {
        Some(b'"') => {
            scanner.advance();
            let mut out = String::new();
            while let Some(b) = scanner.advance() {
                if b == b'"' {
                    return Ok(out);
                } else if b == b'\\' {
                    let Some(esc) = scanner.advance() else {
                        return Err(scanner.err(start_line, "unterminated escape in string literal"));
                    };
                    match esc {
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        b'\'' => out.push('\''),
                        b'0' => out.push('\0'),
                        other => {
                            out.push('\\');
                            out.push(other as char);
                        }
                    }
                } else {
                    // Read UTF-8 character safely from slice.
                    let rest = &scanner.bytes[scanner.pos - 1..];
                    let ch = std::str::from_utf8(rest)
                        .ok()
                        .and_then(|s| s.chars().next())
                        .ok_or_else(|| scanner.err(start_line, "invalid UTF-8 in string literal"))?;
                    for _ in 1..ch.len_utf8() {
                        scanner.advance();
                    }
                    out.push(ch);
                }
            }
            Err(scanner.err(start_line, "unterminated string literal"))
        }
        Some(b'r') => {
            scanner.advance();
            let mut hashes = 0usize;
            while scanner.peek() == Some(b'#') {
                scanner.advance();
                hashes += 1;
            }
            if scanner.advance() != Some(b'"') {
                return Err(scanner.err(start_line, "expected raw string literal"));
            }
            let content_start = scanner.pos;
            while let Some(b) = scanner.advance() {
                if b == b'"' {
                    let end = scanner.pos - 1;
                    let mut matched = true;
                    for offset in 0..hashes {
                        if scanner.bytes.get(scanner.pos + offset) != Some(&b'#') {
                            matched = false;
                            break;
                        }
                    }
                    if matched {
                        for _ in 0..hashes {
                            scanner.advance();
                        }
                        return Ok(String::from_utf8_lossy(&scanner.bytes[content_start..end]).into_owned());
                    }
                }
            }
            Err(scanner.err(start_line, "unterminated raw string literal"))
        }
        _ => Err(scanner.err(start_line, "expected string literal")),
    }
}
