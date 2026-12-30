#![allow(dead_code)]

use crate::overlaps::Strand;

#[derive(Debug, PartialEq, Copy, Clone, Eq)]
pub enum CigarOp {
    Match(u32),
    Mismatch(u32),
    Insertion(u32),
    Deletion(u32),
}

impl CigarOp {
    pub fn reverse(&self) -> Self {
        match self {
            Self::Insertion(l) => Self::Deletion(*l),
            Self::Deletion(l) => Self::Insertion(*l),
            _ => *self,
        }
    }

    pub fn get_length(&self) -> u32 {
        match self {
            Self::Match(l) => *l,
            Self::Mismatch(l) => *l,
            Self::Insertion(l) => *l,
            Self::Deletion(l) => *l,
        }
    }

    pub fn with_length(&self, length: u32) -> Self {
        match self {
            Self::Match(_) => CigarOp::Match(length),
            Self::Mismatch(_) => CigarOp::Mismatch(length),
            Self::Insertion(_) => CigarOp::Insertion(length),
            Self::Deletion(_) => CigarOp::Deletion(length),
        }
    }

    pub fn op_char(&self) -> u8 {
        match self {
            CigarOp::Match(_) => b'M',
            CigarOp::Mismatch(_) => b'X',
            CigarOp::Insertion(_) => b'I',
            CigarOp::Deletion(_) => b'D',
        }
    }
}

pub fn encode_cigar(ops: &[CigarOp]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ops.len() * 4);
    for op in ops {
        let s = op.get_length().to_string();
        out.extend_from_slice(s.as_bytes());
        out.push(op.op_char());
    }
    out
}

pub(crate) fn get_proper_cigar(cigar: &[CigarOp], is_target: bool, strand: Strand) -> Vec<CigarOp> {
    let mapped: Vec<CigarOp> = cigar
        .iter()
        .map(|op| match op {
            CigarOp::Mismatch(l) => CigarOp::Match(*l),
            _ => *op,
        })
        .collect();

    let oriented: Vec<CigarOp> = if !is_target {
        let rev_ops = mapped.into_iter().map(|c| c.reverse());
        if let Strand::Reverse = strand {
            rev_ops.rev().collect()
        } else {
            rev_ops.collect()
        }
    } else {
        mapped
    };

    let mut merged: Vec<CigarOp> = Vec::with_capacity(oriented.len());
    for op in oriented {
        if let Some(last) = merged.last_mut() {
            if std::mem::discriminant(last) == std::mem::discriminant(&op) {
                *last = last.with_length(last.get_length() + op.get_length());
                continue;
            }
        }
        merged.push(op);
    }
    merged
}

pub(crate) fn fix_cigar(cigar: &mut Vec<CigarOp>, target: &[u8], query: &[u8]) -> (u32, u32) {
    // Left-alignment of indels across homopolymers and repeats
    let (mut tpos, mut qpos) = (0usize, 0usize);
    for i in 0..cigar.len() {
        if let CigarOp::Match(l) | CigarOp::Mismatch(l) = &cigar[i] {
            tpos += *l as usize;
            qpos += *l as usize;
        } else {
            if i > 0
                && i < cigar.len() - 1
                && matches!(cigar[i - 1], CigarOp::Match(_) | CigarOp::Mismatch(_))
                && matches!(cigar[i + 1], CigarOp::Match(_) | CigarOp::Mismatch(_))
            {
                let prev_len = cigar[i - 1].get_length() as usize;
                let mut l = 0usize;

                if let CigarOp::Insertion(len) = &cigar[i] {
                    while l < prev_len {
                        if query[qpos - 1 - l] != query[qpos + *len as usize - 1 - l] {
                            break;
                        }
                        l += 1;
                    }
                } else {
                    let len = cigar[i].get_length() as usize;
                    while l < prev_len {
                        if target[tpos - 1 - l] != target[tpos + len - 1 - l] {
                            break;
                        }
                        l += 1;
                    }
                }

                if l > 0 {
                    cigar[i - 1] = cigar[i - 1].with_length(cigar[i - 1].get_length() - l as u32);
                    cigar[i + 1] = cigar[i + 1].with_length(cigar[i + 1].get_length() + l as u32);
                    tpos -= l;
                    qpos -= l;
                }
            }

            match &cigar[i] {
                CigarOp::Insertion(len) => qpos += *len as usize,
                CigarOp::Deletion(len) => tpos += *len as usize,
                _ => unreachable!(),
            }
        }
    }

    let mut is_start = true;
    let (mut tshift, mut qshift) = (0u32, 0u32);
    cigar.retain(|op| {
        if is_start {
            match op {
                CigarOp::Match(l) | CigarOp::Mismatch(l) if *l > 0 => {
                    is_start = false;
                    return true;
                }
                CigarOp::Match(_) | CigarOp::Mismatch(_) => return false,
                CigarOp::Insertion(ref l) => {
                    is_start = false;
                    qshift = *l;
                    return false;
                }
                CigarOp::Deletion(ref l) => {
                    is_start = false;
                    tshift = *l;
                    return false;
                }
            }
        }
        op.get_length() > 0
    });

    let mut l = 0;
    for i in 0..cigar.len() {
        if i == cigar.len() - 1
            || std::mem::discriminant(&cigar[i]) != std::mem::discriminant(&cigar[i + 1])
        {
            cigar[l] = cigar[i];
            l += 1;
        } else {
            cigar[i + 1] = cigar[i].with_length(cigar[i].get_length() + cigar[i + 1].get_length());
        }
    }
    cigar.drain(l..);

    (tshift, qshift)
}

pub(crate) struct CigarIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CigarIter<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        CigarIter { data, pos: 0 }
    }
}

impl<'a> Iterator for CigarIter<'a> {
    type Item = (CigarOp, std::ops::Range<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.data.len() {
            return None;
        }

        let start = self.pos;
        let mut len = 0u32;

        while self.pos < self.data.len() && self.data[self.pos].is_ascii_digit() {
            len = len * 10 + (self.data[self.pos] - b'0') as u32;
            self.pos += 1;
        }

        assert!(len > 0, "CIGAR operation length must be > 0");

        let op = match self.data[self.pos] {
            b'M' => CigarOp::Match(len),
            b'I' => CigarOp::Insertion(len),
            b'D' => CigarOp::Deletion(len),
            op => panic!("Unexpected cigar operation {}", op as char),
        };

        self.pos += 1;
        let end = self.pos;

        Some((op, start..end))
    }
}
