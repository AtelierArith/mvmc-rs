//! Minimal emulation of Fortran list-directed input (`READ(unit,*) a, b, ...`)
//! as `greenr2k.F90` uses it.
//!
//! Items are separated by blanks or commas. Blank records are skipped while
//! items are still needed, a read continues on the following records when a
//! record holds too few items, and the remainder of the last record read is
//! discarded. Quoted character items may contain separators.
//!
//! Path values have their own single-record grammar in mVMC 1.5.0.

use std::fs;
use std::path::Path;

use crate::Error;

pub struct Records {
    name: String,
    lines: Vec<String>,
    pos: usize,
}

fn tokenize(line: &str) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == ',' {
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let mut token = String::new();
            while i < chars.len() {
                if chars[i] == quote {
                    if i + 1 < chars.len() && chars[i + 1] == quote {
                        token.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                token.push(chars[i]);
                i += 1;
            }
            tokens.push(token);
            continue;
        }
        let mut token = String::new();
        while i < chars.len() && !matches!(chars[i], ' ' | '\t' | ',') {
            token.push(chars[i]);
            i += 1;
        }
        tokens.push(token);
    }
    tokens
}

impl Records {
    pub(crate) fn open(cwd: &Path, name: &str, description: &str) -> Result<Self, Error> {
        if name.is_empty() {
            return Err(Error::Io(format!(
                "The name of the {description} is empty."
            )));
        }
        let path = cwd.join(name);
        let text = fs::read_to_string(&path)
            .map_err(|e| Error::Io(format!("Cannot open the {description} : {name} ({e})")))?;
        Ok(Self::from_text(&path.display().to_string(), &text))
    }

    pub fn from_text(name: &str, text: &str) -> Self {
        let lines = text
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .collect();
        Self {
            name: name.to_string(),
            lines,
            pos: 0,
        }
    }

    /// First token of the next non-blank record (the Fortran
    /// `READ(fi,*,END=..) keyname; BACKSPACE(fi)` idiom). `None` at end of file.
    pub fn peek_key(&mut self) -> Option<String> {
        while self.pos < self.lines.len() {
            if let Some(first) = tokenize(&self.lines[self.pos]).into_iter().next() {
                return Some(first);
            }
            self.pos += 1;
        }
        None
    }

    /// `READ(fi,*) item_1, ..., item_n` returning the raw items.
    pub fn read(&mut self, n: usize) -> Result<Vec<String>, Error> {
        let mut items = Vec::with_capacity(n);
        while items.len() < n {
            if self.pos >= self.lines.len() {
                return Err(Error::Io(format!("end of file in '{}'", self.name)));
            }
            let tokens = tokenize(&self.lines[self.pos]);
            self.pos += 1;
            for token in tokens {
                if items.len() < n {
                    items.push(token);
                }
            }
        }
        Ok(items)
    }

    /// The 1.5.0 tool reads the entire physical record and decodes doubled
    /// quotes before checking the length of the CHARACTER(256) field.
    pub(crate) fn read_path(&mut self) -> Result<String, Error> {
        let line = self
            .lines
            .get(self.pos)
            .ok_or_else(|| Error::Io(format!("end of file in '{}'", self.name)))?;
        self.pos += 1;
        let space = [' ', '\t'];
        let (_, value) = line
            .trim_start_matches(space)
            .split_once(space)
            .ok_or_else(|| Error::Parse("Missing value for file name.".into()))?;
        let value = value.trim_start_matches(space);
        let mut chars = value.chars().peekable();
        let mut name = match chars.next() {
            None => return Err(Error::Parse("Missing value for file name.".into())),
            Some(quote @ ('\'' | '"')) => {
                let mut name = String::new();
                loop {
                    let c = chars
                        .next()
                        .ok_or_else(|| Error::Parse("Invalid quoted file name.".into()))?;
                    if c == quote && chars.next_if_eq(&quote).is_none() {
                        if !matches!(chars.peek(), None | Some(' ' | '\t' | ',' | '/')) {
                            return Err(Error::Parse("Invalid quoted file name.".into()));
                        }
                        break;
                    }
                    name.push(c);
                }
                name
            }
            Some(_) => value.split(space).next().unwrap().to_owned(),
        };
        name.truncate(name.trim_end_matches(' ').len());
        if name.len() > 256 {
            return Err(Error::Parse("File name too long.".into()));
        }
        Ok(name)
    }

    /// HPhi FullDiag, first physical record only. A list-directed read would
    /// accept null fields, trailing text and slash termination.
    pub(crate) fn fulldiag_dimension(&self) -> Result<i64, Error> {
        let invalid = || Error::Parse(format!("Cannot read idim_max from {}", self.name));
        let (label, number) = self
            .lines
            .first()
            .and_then(|line| line.split_once('='))
            .ok_or_else(invalid)?;
        if !label
            .split([' ', '\t'])
            .filter(|w| !w.is_empty())
            .eq(["MAX", "DIMENSION", "idim_max"])
        {
            return Err(invalid());
        }
        let n = number
            .trim_matches([' ', '\t'])
            .parse::<i32>()
            .map_err(|_| invalid())?;
        if n <= 0 {
            return Err(invalid());
        }
        Ok(i64::from(n))
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

pub fn parse_int(token: &str, file: &str) -> Result<i64, Error> {
    let t = token.trim_start_matches('+');
    t.parse::<i64>()
        .map_err(|_| Error::Parse(format!("bad integer '{token}' in '{file}'")))
}

/// Fortran real item: `d`/`D`/`q` exponent letters and exponents without a letter.
pub fn parse_real(token: &str, file: &str) -> Result<f64, Error> {
    let mut s = token.replace(['d', 'D', 'q', 'Q'], "e");
    if !s.contains(['e', 'E']) {
        // "1.5+3" means 1.5e+3.
        if let Some(p) = s.rfind(['+', '-']) {
            if p > 0 && s.as_bytes()[p - 1].is_ascii_digit() || p > 0 && s.as_bytes()[p - 1] == b'.'
            {
                s.insert(p, 'e');
            }
        }
    }
    s.parse::<f64>()
        .map_err(|_| Error::Parse(format!("bad real '{token}' in '{file}'")))
}
