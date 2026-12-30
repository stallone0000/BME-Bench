#!/usr/bin/env bash
set -euo pipefail

# Clean reference solution for haplotype-aware long-read error correction:
# 1. Upgrades Rust engine (`aligners.rs`, `overlaps.rs`, `features.rs`, `consensus.rs`)
#    to support extended CIGAR (=/X), asymmetric PAF, canonical indel left-alignment
#    (`fix_cigar`), exact sliced >30bp indel filtering, full-depth un-truncated pileups,
#    non-padded supported-position detection, and haplotype/quality/strand-calibrated
#    unsupported-position consensus.
# 2. Rebuilds `/workspace/engine/target/release/longread_ec` offline.
# 3. Upgrades `/workspace/gpu_infer/infer.py` with a deterministic PyTorch-CUDA
#    multi-window, multi-ploidy (K=1..4) Window-HMM + strand-deconfounded variational EM
#    inference engine.

cat <<'EOF' > /workspace/engine/src/aligners.rs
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

pub fn parse_cigar_ops(cigar: &[u8]) -> Vec<CigarOp> {
    CigarIter::new(cigar).map(|(op, _)| op).collect()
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
    // Iterative canonical left-alignment of indels across homopolymers and repeats
    for _pass in 0..2 {
        let mut changed = false;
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
                        let ilen = *len as usize;
                        while l < prev_len && qpos >= 1 + l && qpos + ilen >= 1 + l {
                            if query[qpos - 1 - l] != query[qpos + ilen - 1 - l] {
                                break;
                            }
                            l += 1;
                        }
                    } else {
                        let dlen = cigar[i].get_length() as usize;
                        while l < prev_len && tpos >= 1 + l && tpos + dlen >= 1 + l {
                            if target[tpos - 1 - l] != target[tpos + dlen - 1 - l] {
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
                        changed = true;
                    }
                }

                match &cigar[i] {
                    CigarOp::Insertion(len) => qpos += *len as usize,
                    CigarOp::Deletion(len) => tpos += *len as usize,
                    _ => unreachable!(),
                }
            }
        }
        if !changed {
            break;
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
                    qshift += *l;
                    return false;
                }
                CigarOp::Deletion(ref l) => {
                    tshift += *l;
                    return false;
                }
            }
        }
        op.get_length() > 0
    });

    // Also trim any trailing zero-length or terminal I/D introduced by shifting
    while matches!(cigar.last(), Some(CigarOp::Insertion(_) | CigarOp::Deletion(_))) {
        cigar.pop();
    }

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
            b'M' | b'=' => CigarOp::Match(len),
            b'X' => CigarOp::Mismatch(len),
            b'I' => CigarOp::Insertion(len),
            b'D' => CigarOp::Deletion(len),
            op => panic!("Unexpected cigar operation {}", op as char),
        };

        self.pos += 1;
        let end = self.pos;

        Some((op, start..end))
    }
}
EOF

cat <<'EOF' > /workspace/engine/src/overlaps.rs
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::seq_io::bytes_to_u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Forward,
    Reverse,
}

impl fmt::Display for Strand {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let s = match self {
            Self::Forward => '+',
            Self::Reverse => '-',
        };
        write!(f, "{}", s)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Overlap {
    pub qid: u32,
    pub qlen: u32,
    pub qstart: u32,
    pub qend: u32,
    pub strand: Strand,
    pub tid: u32,
    pub tlen: u32,
    pub tstart: u32,
    pub tend: u32,
}

impl Overlap {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        qid: u32,
        qlen: u32,
        qstart: u32,
        qend: u32,
        strand: Strand,
        tid: u32,
        tlen: u32,
        tstart: u32,
        tend: u32,
    ) -> Self {
        Overlap {
            qid,
            qlen,
            qstart,
            qend,
            strand,
            tid,
            tlen,
            tstart,
            tend,
        }
    }

    pub fn return_other_id(&self, id: u32) -> u32 {
        if self.qid == id {
            self.tid
        } else {
            self.qid
        }
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    pub overlap: Overlap,
    pub cigar: Vec<u8>,
}

impl Alignment {
    pub fn new(overlap: Overlap, cigar: Vec<u8>) -> Self {
        Alignment { overlap, cigar }
    }
}

pub fn parse_paf_file<P: AsRef<Path>>(
    paf_path: P,
    name_to_id: &HashMap<&[u8], u32>,
    core: &Option<HashSet<String>>,
) -> BTreeMap<u32, Vec<Alignment>> {
    let file = File::open(paf_path).expect("Cannot open PAF file.");
    let reader = BufReader::with_capacity(256 * 1024, file);
    parse_paf(reader, name_to_id, core)
}

pub fn parse_paf(
    mut reader: impl BufRead,
    name_to_id: &HashMap<&[u8], u32>,
    core: &Option<HashSet<String>>,
) -> BTreeMap<u32, Vec<Alignment>> {
    let mut buffer = Vec::new();
    // Each core endpoint gets its own directed key, regardless of PAF orientation.
    let mut processed: HashSet<(u32, u32)> = HashSet::new();
    let mut tid_to_alns: BTreeMap<u32, Vec<Alignment>> = BTreeMap::new();

    while let Ok(len) = reader.read_until(b'\n', &mut buffer) {
        if len == 0 {
            break;
        }
        let mut end = len;
        while end > 0 && (buffer[end - 1] == b'\n' || buffer[end - 1] == b'\r') {
            end -= 1;
        }
        if end == 0 {
            buffer.clear();
            continue;
        }

        let line = &buffer[..end];
        let fields: Vec<&[u8]> = line.split(|&c| c == b'\t').collect();
        if fields.len() < 12 {
            buffer.clear();
            continue;
        }

        let qname = fields[0];
        let tname = fields[5];
        let qid = match name_to_id.get(qname) {
            Some(&id) => id,
            None => {
                buffer.clear();
                continue;
            }
        };
        let tid = match name_to_id.get(tname) {
            Some(&id) => id,
            None => {
                buffer.clear();
                continue;
            }
        };
        if tid == qid {
            buffer.clear();
            continue;
        }

        let t_is_core = match core {
            Some(cset) => cset.contains(std::str::from_utf8(tname).unwrap()),
            None => true,
        };
        let q_is_core = match core {
            Some(cset) => cset.contains(std::str::from_utf8(qname).unwrap()),
            None => true,
        };
        if !t_is_core && !q_is_core {
            buffer.clear();
            continue;
        }

        let qlen = bytes_to_u32(fields[1]);
        let qstart = bytes_to_u32(fields[2]);
        let qend = bytes_to_u32(fields[3]);
        let strand = match fields[4][0] {
            b'+' => Strand::Forward,
            b'-' => Strand::Reverse,
            _ => panic!("Invalid strand character."),
        };
        let tlen = bytes_to_u32(fields[6]);
        let tstart = bytes_to_u32(fields[7]);
        let tend = bytes_to_u32(fields[8]);

        let mut cigar_opt = None;
        for tag in fields[12..].iter().rev() {
            if tag.starts_with(b"cg:Z:") {
                cigar_opt = Some(&tag[5..]);
                break;
            }
        }
        let Some(cigar) = cigar_opt else {
            buffer.clear();
            continue;
        };

        let overlap = Overlap::new(qid, qlen, qstart, qend, strand, tid, tlen, tstart, tend);
        if t_is_core && processed.insert((tid, qid)) {
            tid_to_alns
                .entry(tid)
                .or_default()
                .push(Alignment::new(overlap.clone(), cigar.to_owned()));
        }
        if q_is_core && processed.insert((qid, tid)) {
            tid_to_alns
                .entry(qid)
                .or_default()
                .push(Alignment::new(overlap, cigar.to_owned()));
        }

        buffer.clear();
    }

    tid_to_alns
}
EOF

cat <<'EOF' > /workspace/engine/src/features.rs
use std::collections::HashMap;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::aligners::{encode_cigar, fix_cigar, get_proper_cigar, parse_cigar_ops, CigarIter, CigarOp};
use crate::npy_io::{write_npy_u16_2d, write_npy_u8_2d};
use crate::overlaps::{Alignment, Strand};
use crate::seq_io::SeqRecord;
use crate::windowing::{extract_windows, OverlapWindow};

const MAX_INDEL_IN_WINDOW: usize = 30;

const BASE_LOWER: [u8; 128] = {
    let mut t = [255u8; 128];
    t[b'A' as usize] = b'a';
    t[b'C' as usize] = b'c';
    t[b'G' as usize] = b'g';
    t[b'T' as usize] = b't';
    t
};

pub(crate) const BASE_FORWARD: [u8; 128] = {
    let mut t = [255u8; 128];
    t[b'A' as usize] = b'A';
    t[b'C' as usize] = b'C';
    t[b'G' as usize] = b'G';
    t[b'T' as usize] = b'T';
    t[b'a' as usize] = b'A';
    t[b'c' as usize] = b'C';
    t[b'g' as usize] = b'G';
    t[b't' as usize] = b'T';
    t[b'*' as usize] = b'*';
    t[b'#' as usize] = b'*';
    t
};

#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub struct SupportedPos {
    pub pos: u16,
    pub ins: u8,
}

impl SupportedPos {
    pub fn new(pos: u16, ins: u8) -> Self {
        SupportedPos { pos, ins }
    }
}

#[derive(Clone)]
pub struct Matrix2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
}

impl Matrix2D {
    pub fn from_elem(rows: usize, cols: usize, val: u8) -> Self {
        Matrix2D {
            rows,
            cols,
            data: vec![val; rows * cols],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> u8 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: u8) {
        self.data[r * self.cols + c] = v;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn fill_col(&mut self, col: usize, val: u8) {
        for r in 0..self.rows {
            self.data[r * self.cols + col] = val;
        }
    }

    pub fn fill_col_range(&mut self, col: usize, start: usize, end: usize, val: u8) {
        for r in start..end {
            self.data[r * self.cols + col] = val;
        }
    }
}

fn get_max_ins_for_window(
    overlaps: &[OverlapWindow],
    ovlps_cigar_map: &HashMap<u32, Vec<u8>>,
    tid: u32,
    tstart: usize,
    window_length: usize,
) -> Vec<u16> {
    let mut max_ins = vec![0u16; window_length];
    for ow in overlaps.iter() {
        let mut tpos = ow.tstart as usize - tstart;
        let qid = ow.overlap.return_other_id(tid);
        let cigar = ovlps_cigar_map.get(&qid).unwrap();
        let cigar_iter = CigarIter::new(&cigar[ow.cigar_start_idx..ow.cigar_end_idx]);

        for (op, range) in cigar_iter {
            let l = match op {
                CigarOp::Match(l) | CigarOp::Mismatch(l) | CigarOp::Deletion(l) => l as usize,
                CigarOp::Insertion(l) => {
                    let sl = if (0..ow.cigar_end_idx - ow.cigar_start_idx) == range {
                        (ow.cigar_end_offset - ow.cigar_start_offset) as usize
                    } else if range.start == 0 {
                        (l - ow.cigar_start_offset) as usize
                    } else if range.end == ow.cigar_end_idx - ow.cigar_start_idx {
                        ow.cigar_end_offset as usize
                    } else {
                        l as usize
                    };
                    if tpos >= 1 && tpos <= max_ins.len() {
                        max_ins[tpos - 1] = max_ins[tpos - 1].max(sl as u16);
                    }
                    continue;
                }
            };

            if range == (0..ow.cigar_end_idx - ow.cigar_start_idx) {
                tpos += (ow.cigar_end_offset - ow.cigar_start_offset) as usize;
            } else if range.start == 0 {
                tpos += l - ow.cigar_start_offset as usize;
            } else if range.end == ow.cigar_end_idx - ow.cigar_start_idx {
                tpos += ow.cigar_end_offset as usize;
            } else {
                tpos += l;
            }
        }
    }
    max_ins
}

fn get_query_region(window: &OverlapWindow, tid: u32) -> (u32, u32) {
    let (qstart, qend) = if window.overlap.tid == tid {
        (window.overlap.qstart, window.overlap.qend)
    } else {
        (window.overlap.tstart, window.overlap.tend)
    };

    match window.overlap.strand {
        Strand::Forward => (qstart + window.qstart, qstart + window.qend),
        Strand::Reverse => (qend - window.qend, qend - window.qstart),
    }
}

#[allow(clippy::too_many_arguments)]
fn get_features_for_ol_window(
    bases: &mut Matrix2D,
    quals: &mut Matrix2D,
    col: usize,
    window: &OverlapWindow,
    cigar: &[u8],
    query: &SeqRecord,
    offset: usize,
    tid: u32,
    max_ins: &[u16],
    qbuffer: &mut [u8],
) {
    let (qstart, qend) = if window.overlap.tid == tid {
        (window.overlap.qstart, window.overlap.qend)
    } else {
        (window.overlap.tstart, window.overlap.tend)
    };

    match window.overlap.strand {
        Strand::Forward => {
            let range = (qstart + window.qstart) as usize..(qstart + window.qend) as usize;
            let qlen = (window.qend - window.qstart) as usize;
            query.seq.get_subseq(range.clone(), qbuffer);
            let qquals = &query.qual[range];
            write_ol_window_features(
                qbuffer[..qlen].iter().zip(qquals.iter()),
                bases,
                quals,
                col,
                window,
                cigar,
                offset,
                max_ins,
            );
        }
        Strand::Reverse => {
            let range = (qend - window.qend) as usize..(qend - window.qstart) as usize;
            let qlen = (window.qend - window.qstart) as usize;
            query.seq.get_rc_subseq(range.clone(), qbuffer);
            let qquals = &query.qual[range];
            write_ol_window_features(
                qbuffer[..qlen]
                    .iter()
                    .zip(qquals.iter().rev())
                    .map(|(b, q)| (&BASE_LOWER[*b as usize], q)),
                bases,
                quals,
                col,
                window,
                cigar,
                offset,
                max_ins,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ol_window_features<'a>(
    mut query_iter: impl Iterator<Item = (&'a u8, &'a u8)>,
    bases: &mut Matrix2D,
    quals: &mut Matrix2D,
    col: usize,
    window: &OverlapWindow,
    cigar: &[u8],
    offset: usize,
    max_ins: &[u16],
) {
    let cigar_iter = CigarIter::new(&cigar[window.cigar_start_idx..window.cigar_end_idx]);

    let gap = match window.overlap.strand {
        Strand::Forward => b'*',
        Strand::Reverse => b'#',
    };
    bases.fill_col(col, gap);

    let mut tpos = offset;
    let mut idx = offset + max_ins[..offset].iter().map(|v| *v as usize).sum::<usize>();

    if idx > 0 {
        bases.fill_col_range(col, 0, idx, b'.');
    }

    for (op, range) in cigar_iter {
        let mut l = op.get_length() as usize;
        if (0..window.cigar_end_idx - window.cigar_start_idx) == range {
            l = (window.cigar_end_offset - window.cigar_start_offset) as usize;
        } else if range.start == 0 {
            l -= window.cigar_start_offset as usize;
        } else if range.end == window.cigar_end_idx - window.cigar_start_idx {
            l = window.cigar_end_offset as usize;
        }

        match op {
            CigarOp::Match(_) | CigarOp::Mismatch(_) => {
                for i in 0..l {
                    let (base, qual) = query_iter
                        .next()
                        .expect("Base and quality should be present.");
                    bases.set(idx, col, *base);
                    quals.set(idx, col, *qual);
                    idx += 1 + max_ins[tpos + i] as usize;
                }
                tpos += l;
            }
            CigarOp::Deletion(_) => {
                for i in 0..l {
                    idx += 1 + max_ins[tpos + i] as usize;
                }
                tpos += l;
            }
            CigarOp::Insertion(_) => {
                idx -= max_ins[tpos - 1] as usize;
                for i in 0..l {
                    let (base, qual) = query_iter
                        .next()
                        .expect("Base and quality should be present.");
                    bases.set(idx + i, col, *base);
                    quals.set(idx + i, col, *qual);
                }
                idx += max_ins[tpos - 1] as usize;
            }
        }
    }

    if idx < bases.rows {
        bases.fill_col_range(col, idx, bases.rows, b'.');
    }
}

fn write_target_for_window(
    tstart: usize,
    target: &SeqRecord,
    max_ins: &[u16],
    bases: &mut Matrix2D,
    quals: &mut Matrix2D,
    window_length: usize,
    tbuffer: &[u8],
) {
    bases.fill_col(0, b'*');
    let mut tpos = 0usize;
    for (i, (&b, &q)) in tbuffer[tstart..tstart + window_length]
        .iter()
        .zip(target.qual[tstart..tstart + window_length].iter())
        .enumerate()
    {
        bases.set(tpos, 0, b);
        quals.set(tpos, 0, q);
        tpos += 1 + max_ins[i] as usize;
    }
}

#[allow(clippy::too_many_arguments)]
fn get_features_for_window(
    overlaps: &[OverlapWindow],
    ovlps_cigar_map: &HashMap<u32, Vec<u8>>,
    tid: u32,
    reads: &[SeqRecord],
    max_ins: &[u16],
    tstart: usize,
    window_length: usize,
    tbuffer: &[u8],
    qbuffer: &mut [u8],
) -> (Matrix2D, Matrix2D) {
    let length = max_ins.iter().map(|v| *v as usize).sum::<usize>() + max_ins.len();
    let n_cols = 1 + overlaps.len();
    let mut bases = Matrix2D::from_elem(length, n_cols, b'.');
    let mut quals = Matrix2D::from_elem(length, n_cols, b'!');

    write_target_for_window(
        tstart,
        &reads[tid as usize],
        max_ins,
        &mut bases,
        &mut quals,
        window_length,
        tbuffer,
    );

    for (i, ow) in overlaps.iter().enumerate() {
        let qid = ow.overlap.return_other_id(tid);
        get_features_for_ol_window(
            &mut bases,
            &mut quals,
            i + 1,
            ow,
            ovlps_cigar_map.get(&qid).unwrap(),
            &reads[qid as usize],
            ow.tstart as usize - tstart,
            tid,
            max_ins,
            qbuffer,
        );
    }

    (bases, quals)
}

fn overlap_window_filter(window: &OverlapWindow, cigar: &[u8]) -> bool {
    let slice = &cigar[window.cigar_start_idx..window.cigar_end_idx];
    let slice_len = slice.len();
    for (op, range) in CigarIter::new(slice) {
        let len = if (0..slice_len) == range {
            (window.cigar_end_offset - window.cigar_start_offset) as usize
        } else if range.start == 0 {
            (op.get_length() - window.cigar_start_offset) as usize
        } else if range.end == slice_len {
            window.cigar_end_offset as usize
        } else {
            op.get_length() as usize
        };
        if matches!(op, CigarOp::Insertion(_) | CigarOp::Deletion(_)) && len > MAX_INDEL_IN_WINDOW {
            return false;
        }
    }
    true
}

fn calculate_accuracy(window: &OverlapWindow, cigar: &[u8], tseq: &[u8], qseq: &[u8]) -> f32 {
    let (mut tpos, mut qpos) = (0usize, 0usize);
    let (mut m, mut s, mut ins, mut del) = (0u32, 0u32, 0u32, 0u32);

    let cigar_iter = CigarIter::new(&cigar[window.cigar_start_idx..window.cigar_end_idx]);
    for (op, range) in cigar_iter {
        let len = if (0..window.cigar_end_idx - window.cigar_start_idx) == range {
            (window.cigar_end_offset - window.cigar_start_offset) as usize
        } else if range.start == 0 {
            (op.get_length() - window.cigar_start_offset) as usize
        } else if range.end == window.cigar_end_idx - window.cigar_start_idx {
            window.cigar_end_offset as usize
        } else {
            op.get_length() as usize
        };

        match op {
            CigarOp::Match(_) => {
                for j in 0..len {
                    if tseq[tpos + j] == qseq[qpos + j] {
                        m += 1;
                    } else {
                        s += 1;
                    }
                }
                tpos += len;
                qpos += len;
            }
            CigarOp::Mismatch(_) => unreachable!(),
            CigarOp::Insertion(_) => {
                ins += len as u32;
                qpos += len;
            }
            CigarOp::Deletion(_) => {
                del += len as u32;
                tpos += len;
            }
        }
    }

    (m as f32) / ((m + s + ins + del).max(1) as f32)
}

fn get_supported(bases: &Matrix2D) -> Vec<SupportedPos> {
    const BASE_CLASS: [u8; 128] = {
        let mut t = [255u8; 128];
        let mut i = 0;
        while i < 128 {
            t[i] = match BASE_FORWARD[i] {
                b'A' => 0,
                b'C' => 1,
                b'G' => 2,
                b'T' => 3,
                b'*' => 4,
                _ => 255,
            };
            i += 1;
        }
        t
    };

    let mut supported = Vec::new();
    let (mut tpos, mut ins) = (-1i32, 0u8);

    for r in 0..bases.rows {
        let row = bases.row(r);
        if row[0] == b'*' {
            ins = ins.saturating_add(1);
        } else {
            tpos += 1;
            ins = 0;
        }

        let mut counter = [0usize; 5];
        let mut depth = 0usize;
        for &b in row {
            if b == b'.' {
                continue;
            }
            let cls = BASE_CLASS[b as usize] as usize;
            if cls < 5 {
                counter[cls] += 1;
                depth += 1;
            }
        }

        if depth < 3 {
            continue;
        }
        // Sensitive depth-relative threshold capturing minority paralogs (>=8%, min 2)
        let thresh = ((depth as f64 * 0.08).floor() as usize).max(2);
        let n_supported = counter.iter().filter(|&&c| c >= thresh).count();
        if n_supported >= 2 {
            supported.push(SupportedPos::new(tpos as u16, ins));
        }
    }

    supported
}

pub struct WindowMeta {
    pub wid: u16,
    pub n_alns: usize,
    pub win_len: usize,
    pub pileup_len: usize,
    pub n_supported: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn extract_features_for_read<P: AsRef<Path>>(
    rid: u32,
    reads: &[SeqRecord],
    overlaps: &[Alignment],
    window_size: u32,
    max_overlaps: usize,
    (tbuf, qbuf): (&mut [u8], &mut [u8]),
    read_out_dir: P,
) -> Vec<WindowMeta> {
    let read = &reads[rid as usize];
    read.seq.get_sequence(tbuf);

    let n_windows = (read.seq.len() + window_size as usize - 1) / window_size as usize;
    let mut windows = vec![Vec::new(); n_windows];
    let mut ovlps_cigar_map: HashMap<u32, Vec<u8>> = HashMap::new();

    for alignment in overlaps.iter() {
        let qid = alignment.overlap.return_other_id(rid);
        let is_target = alignment.overlap.tid == rid;

        let raw_ops = parse_cigar_ops(&alignment.cigar);
        let mut proper = get_proper_cigar(&raw_ops, is_target, alignment.overlap.strand);

        let (t_s, t_e, q_s, q_e) = if is_target {
            (
                alignment.overlap.tstart as usize,
                alignment.overlap.tend as usize,
                alignment.overlap.qstart as usize,
                alignment.overlap.qend as usize,
            )
        } else {
            (
                alignment.overlap.qstart as usize,
                alignment.overlap.qend as usize,
                alignment.overlap.tstart as usize,
                alignment.overlap.tend as usize,
            )
        };
        let q_len = q_e - q_s;
        match alignment.overlap.strand {
            Strand::Forward => reads[qid as usize].seq.get_subseq(q_s..q_e, qbuf),
            Strand::Reverse => reads[qid as usize].seq.get_rc_subseq(q_s..q_e, qbuf),
        }

        let (tshift, qshift) = fix_cigar(&mut proper, &tbuf[t_s..t_e], &qbuf[..q_len]);
        if proper.is_empty() {
            continue;
        }
        let fixed_bytes = encode_cigar(&proper);
        ovlps_cigar_map.insert(qid, fixed_bytes);
        let cigar_ref = ovlps_cigar_map.get(&qid).unwrap();

        extract_windows(
            &mut windows,
            &alignment.overlap,
            cigar_ref,
            tshift,
            qshift,
            is_target,
            window_size,
        );
    }

    create_dir_all(&read_out_dir).expect("Cannot create read output directory.");
    let mut metas = Vec::with_capacity(n_windows);

    for i in 0..n_windows {
        let win_len = if i == n_windows - 1 {
            read.seq.len() - i * window_size as usize
        } else {
            window_size as usize
        };

        windows[i].retain(|ow| {
            let qid = ow.overlap.return_other_id(rid);
            let cigar = ovlps_cigar_map.get(&qid).unwrap();
            overlap_window_filter(ow, cigar)
        });

        let scores: Vec<f32> = windows[i]
            .iter()
            .map(|ow| {
                let qid = ow.overlap.return_other_id(rid);
                let cigar = ovlps_cigar_map.get(&qid).unwrap();
                let tstart = ow.tstart as usize;
                let tend = i * window_size as usize + win_len;
                let (qstart, qend) = get_query_region(ow, rid);
                let qlen = (qend - qstart) as usize;
                match ow.overlap.strand {
                    Strand::Forward => reads[qid as usize]
                        .seq
                        .get_subseq(qstart as usize..qend as usize, qbuf),
                    Strand::Reverse => reads[qid as usize]
                        .seq
                        .get_rc_subseq(qstart as usize..qend as usize, qbuf),
                }
                calculate_accuracy(ow, cigar, &tbuf[tstart..tend], &qbuf[..qlen])
            })
            .collect();
        let mut order: Vec<usize> = (0..windows[i].len()).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .total_cmp(&scores[a])
                .then_with(|| {
                    windows[i][a]
                        .overlap
                        .return_other_id(rid)
                        .cmp(&windows[i][b].overlap.return_other_id(rid))
                })
        });
        let keep_n = order.len().min(max_overlaps);
        let kept_windows: Vec<OverlapWindow> = order
            .into_iter()
            .take(keep_n)
            .map(|idx| windows[i][idx].clone())
            .collect();

        if keep_n < 2 {
            metas.push(WindowMeta {
                wid: i as u16,
                n_alns: keep_n,
                win_len,
                pileup_len: 0,
                n_supported: 0,
            });
            continue;
        }

        let max_ins = get_max_ins_for_window(
            &kept_windows,
            &ovlps_cigar_map,
            rid,
            i * window_size as usize,
            win_len,
        );

        let (bases, quals) = get_features_for_window(
            &kept_windows,
            &ovlps_cigar_map,
            rid,
            reads,
            &max_ins,
            i * window_size as usize,
            win_len,
            tbuf,
            qbuf,
        );

        let supported = get_supported(&bases);
        let qids: Vec<&str> = kept_windows
            .iter()
            .map(|ow| {
                std::str::from_utf8(&reads[ow.overlap.return_other_id(rid) as usize].id).unwrap()
            })
            .collect();

        let dir = read_out_dir.as_ref();
        write_npy_u8_2d(
            dir.join(format!("{}.bases.npy", i)),
            bases.rows,
            bases.cols,
            &bases.data,
        )
        .unwrap();
        write_npy_u8_2d(
            dir.join(format!("{}.quals.npy", i)),
            quals.rows,
            quals.cols,
            &quals.data,
        )
        .unwrap();

        let mut supp_flat = Vec::with_capacity(supported.len() * 2);
        for sp in &supported {
            supp_flat.push(sp.pos);
            supp_flat.push(sp.ins as u16);
        }
        write_npy_u16_2d(
            dir.join(format!("{}.supported.npy", i)),
            supported.len(),
            2,
            &supp_flat,
        )
        .unwrap();

        let mut qw = BufWriter::new(File::create(dir.join(format!("{}.qids.txt", i))).unwrap());
        for qid in &qids {
            writeln!(qw, "{}", qid).unwrap();
        }

        metas.push(WindowMeta {
            wid: i as u16,
            n_alns: keep_n,
            win_len,
            pileup_len: bases.rows,
            n_supported: supported.len(),
        });
    }

    let mut mw = BufWriter::new(File::create(read_out_dir.as_ref().join("windows.tsv")).unwrap());
    writeln!(mw, "wid\tn_alns\twin_len\tpileup_len\tn_supported").unwrap();
    for m in &metas {
        writeln!(
            mw,
            "{}\t{}\t{}\t{}\t{}",
            m.wid, m.n_alns, m.win_len, m.pileup_len, m.n_supported
        )
        .unwrap();
    }

    metas
}
EOF

cat <<'EOF' > /workspace/engine/src/consensus.rs
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::features::SupportedPos;
use crate::npy_io::{read_npy_f32_1d, read_npy_f32_2d, read_npy_u16_2d, read_npy_u8_2d};
use crate::seq_io::SeqRecord;

pub(crate) const BASES_MAP: [u8; 128] = {
    let mut t = [255u8; 128];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b'*' as usize] = 4;
    t[b'a' as usize] = 5;
    t[b'c' as usize] = 6;
    t[b'g' as usize] = 7;
    t[b't' as usize] = 8;
    t[b'#' as usize] = 9;
    t[b'.' as usize] = 10;
    t
};

const BASES_UPPER: [u8; 10] = [b'A', b'C', b'G', b'T', b'*', b'A', b'C', b'G', b'T', b'*'];
const BASES_UPPER_COUNTER: [usize; 10] = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4];

pub struct ConsensusWindow {
    pub wid: u16,
    pub n_alns: usize,
    pub rows: usize,
    pub cols: usize,
    pub bases: Vec<u8>,
    pub quals: Vec<u8>,
    pub supported: Vec<SupportedPos>,
    pub info_probs: Vec<f32>,
    pub base_logits: Vec<[f32; 5]>,
    pub read_weights: Vec<f32>,
}

pub struct InfoCall {
    pub wid: u16,
    pub pos: u16,
    pub ins: u8,
    pub info_prob: f32,
    pub pred_base: u8,
}

fn flank_phred(window: &ConsensusWindow, r: usize, col: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    let lo = r.saturating_sub(3);
    let hi = (r + 4).min(window.rows);
    for rr in lo..hi {
        if rr == r {
            continue;
        }
        let tok = BASES_MAP[window.bases[rr * window.cols + col] as usize];
        if tok < 10 && tok != 4 && tok != 9 {
            let q = window.quals[rr * window.cols + col].saturating_sub(33) as f64;
            if q > 0.0 {
                sum += q;
                cnt += 1;
            }
        }
    }
    if cnt > 0 {
        (sum / cnt as f64).clamp(6.0, 20.0)
    } else {
        12.0
    }
}

fn consensus_for_read(windows: &[ConsensusWindow]) -> (Option<Vec<Vec<u8>>>, Vec<InfoCall>) {
    let mut corrected_seqs: Vec<Vec<u8>> = Vec::new();
    let mut corrected: Vec<u8> = Vec::new();
    let mut info_calls: Vec<InfoCall> = Vec::new();

    let valid_indices: Vec<usize> = windows
        .iter()
        .enumerate()
        .filter_map(|(idx, w)| if w.n_alns >= 2 { Some(idx) } else { None })
        .collect();

    if valid_indices.is_empty() {
        return (None, info_calls);
    }

    let wid_st = *valid_indices.first().unwrap();
    let wid_en = *valid_indices.last().unwrap() + 1;

    for window in &windows[wid_st..wid_en] {
        if window.n_alns < 2 {
            if !corrected.is_empty() {
                corrected_seqs.push(corrected);
                corrected = Vec::new();
            }
            continue;
        }

        let n_cols_active = (window.n_alns + 1).min(window.cols);
        let mut maybe_info: HashMap<SupportedPos, (f32, [f32; 5])> = HashMap::new();
        for ((&sp, &ip), &bl) in window
            .supported
            .iter()
            .zip(window.info_probs.iter())
            .zip(window.base_logits.iter())
        {
            maybe_info.insert(sp, (ip, bl));
        }

        let mut col_weights = vec![1.0f64; n_cols_active];
        let mut wsum_q = 0.0f64;
        for c in 1..n_cols_active {
            let w = window.read_weights.get(c - 1).copied().unwrap_or(1.0) as f64;
            let wc = w.clamp(0.0, 1.0);
            col_weights[c] = wc;
            wsum_q += wc;
        }
        // Fallback floor only if effective same-haplotype query weight is extremely sparse
        if wsum_q < 2.0 {
            for c in 1..n_cols_active {
                col_weights[c] = col_weights[c].max(0.25);
            }
        }

        let (mut pos, mut ins) = (-1i32, 0u8);
        for r in 0..window.rows {
            let row_off = r * window.cols;
            let t_tok = BASES_MAP[window.bases[row_off] as usize];
            if t_tok == 4 {
                ins = ins.saturating_add(1);
            } else {
                pos += 1;
                ins = 0;
            }

            let sp = SupportedPos::new(pos as u16, ins);
            if let Some(&(ip, bl)) = maybe_info.get(&sp) {
                let mut best_idx = 0usize;
                let mut best_val = bl[0];
                for (i, &v) in bl.iter().enumerate().skip(1) {
                    if v.total_cmp(&best_val).is_gt() {
                        best_val = v;
                        best_idx = i;
                    }
                }
                let base = BASES_UPPER[best_idx];
                info_calls.push(InfoCall {
                    wid: window.wid,
                    pos: sp.pos,
                    ins: sp.ins,
                    info_prob: ip,
                    pred_base: base,
                });
                if base != b'*' {
                    corrected.push(base);
                }
            } else {
                // Haplotype-weighted, Phred-quality-calibrated, strand-balanced consensus
                let mut ll_strand = [[0.0f64; 5]; 2];
                let mut w_strand = [0.0f64; 2];
                let mut raw_counts = [0.0f64; 5];

                for c in 0..n_cols_active {
                    let tok = BASES_MAP[window.bases[row_off + c] as usize];
                    if tok >= 10 {
                        continue;
                    }
                    let cls = BASES_UPPER_COUNTER[tok as usize];
                    let strand = if tok < 5 { 0usize } else { 1usize };
                    let w = if c == 0 { 1.0 } else { col_weights[c] };
                    if w <= 1e-4 {
                        continue;
                    }
                    let phred = if cls == 4 {
                        flank_phred(window, r, c)
                    } else {
                        (window.quals[row_off + c].saturating_sub(33) as f64).clamp(5.0, 35.0)
                    };
                    let p_err = (10.0f64).powf(-phred / 10.0).clamp(0.001, 0.35);
                    let ll_match = (1.0 - p_err).ln();
                    let ll_miss = (p_err / 4.0).ln();

                    w_strand[strand] += w;
                    raw_counts[cls] += w;
                    for b in 0..5 {
                        ll_strand[strand][b] += w * if b == cls { ll_match } else { ll_miss };
                    }
                }

                // Equal-strand balancing when both strands are covered so directional
                // coverage skew cannot let a low-Q biased strand drown a clean opposite strand
                let mut total_ll = [0.0f64; 5];
                let both_str = w_strand[0] >= 2.5 && w_strand[1] >= 2.5;
                let eff_w = w_strand[0].min(w_strand[1]);
                for s in 0..2 {
                    if w_strand[s] > 0.0 {
                        let scale = if both_str { eff_w / w_strand[s] } else { 1.0 };
                        for b in 0..5 {
                            total_ll[b] += ll_strand[s][b] * scale;
                        }
                    }
                }

                let tbase = BASES_UPPER[t_tok as usize];
                let total_w = w_strand[0] + w_strand[1];
                let base = if total_w < 1.5 {
                    tbase
                } else {
                    let mut best_b = 0usize;
                    let mut best_v = total_ll[0];
                    for b in 1..5 {
                        if total_ll[b] > best_v + 1e-9 {
                            best_v = total_ll[b];
                            best_b = b;
                        }
                    }
                    // Tie-break toward target base when near-identical
                    let t_cls = BASES_UPPER_COUNTER[t_tok as usize];
                    if (best_v - total_ll[t_cls]).abs() < 1e-6 {
                        tbase
                    } else {
                        BASES_UPPER[best_b]
                    }
                };

                if base != b'*' {
                    corrected.push(base);
                }
            }
        }
    }

    if !corrected.is_empty() {
        corrected_seqs.push(corrected);
    }

    (Some(corrected_seqs), info_calls)
}

pub fn run_consensus_pipeline<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>, P4: AsRef<Path>>(
    reads: &[SeqRecord],
    feat_dir: P1,
    pred_dir: P2,
    out_fasta: P3,
    out_info: P4,
) {
    let manifest_path = feat_dir.as_ref().join("manifest.tsv");
    let manifest_file = File::open(&manifest_path).expect("Cannot open manifest.tsv.");
    let manifest_reader = BufReader::new(manifest_file);

    let mut name_to_read: HashMap<&str, &SeqRecord> = HashMap::new();
    for r in reads {
        let name = std::str::from_utf8(&r.id).unwrap();
        name_to_read.insert(name, r);
    }

    let mut fasta_writer = BufWriter::new(File::create(out_fasta).expect("Cannot create output FASTA."));
    let mut info_writer = BufWriter::new(File::create(out_info).expect("Cannot create output info TSV."));
    writeln!(info_writer, "read_id\twindow_id\ttpos\tins\tinfo_prob\tpred_base").unwrap();

    for (line_idx, line) in manifest_reader.lines().enumerate() {
        let line = line.unwrap();
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let read_id = cols[0];
        let read_rec = name_to_read.get(read_id).expect("Manifest read not found in FASTQ.");

        let r_feat_dir = feat_dir.as_ref().join("reads").join(read_id);
        let r_pred_dir = pred_dir.as_ref().join("reads").join(read_id);

        let win_file = File::open(r_feat_dir.join("windows.tsv")).expect("Missing windows.tsv.");
        let win_reader = BufReader::new(win_file);
        let mut windows = Vec::new();

        for (wline_idx, wline) in win_reader.lines().enumerate() {
            let wline = wline.unwrap();
            if wline_idx == 0 || wline.trim().is_empty() {
                continue;
            }
            let wcols: Vec<&str> = wline.split('\t').collect();
            let wid: u16 = wcols[0].parse().unwrap();
            let n_alns: usize = wcols[1].parse().unwrap();

            if n_alns < 2 {
                windows.push(ConsensusWindow {
                    wid,
                    n_alns,
                    rows: 0,
                    cols: 0,
                    bases: Vec::new(),
                    quals: Vec::new(),
                    supported: Vec::new(),
                    info_probs: Vec::new(),
                    base_logits: Vec::new(),
                    read_weights: Vec::new(),
                });
                continue;
            }

            let (rows, bcols, bases) = read_npy_u8_2d(r_feat_dir.join(format!("{}.bases.npy", wid))).unwrap();
            let (qrows, qcols, quals) = read_npy_u8_2d(r_feat_dir.join(format!("{}.quals.npy", wid))).unwrap();
            assert_eq!((rows, bcols), (qrows, qcols));

            let (n_supp, scols, supp_raw) =
                read_npy_u16_2d(r_feat_dir.join(format!("{}.supported.npy", wid))).unwrap();
            assert_eq!(scols, 2);
            let mut supported = Vec::with_capacity(n_supp);
            for i in 0..n_supp {
                supported.push(SupportedPos::new(supp_raw[2 * i], supp_raw[2 * i + 1] as u8));
            }

            let (bl_rows, bl_cols, bl_flat) =
                read_npy_f32_2d(r_pred_dir.join(format!("{}.base_logits.npy", wid))).unwrap();
            assert_eq!(bl_rows, n_supp);
            assert_eq!(bl_cols, 5);
            let mut base_logits = Vec::with_capacity(n_supp);
            for i in 0..n_supp {
                base_logits.push([
                    bl_flat[5 * i],
                    bl_flat[5 * i + 1],
                    bl_flat[5 * i + 2],
                    bl_flat[5 * i + 3],
                    bl_flat[5 * i + 4],
                ]);
            }

            let info_probs = read_npy_f32_1d(r_pred_dir.join(format!("{}.info_probs.npy", wid))).unwrap();
            assert_eq!(info_probs.len(), n_supp);

            let rw_path = r_pred_dir.join(format!("{}.read_weights.npy", wid));
            let read_weights = if rw_path.exists() {
                read_npy_f32_1d(rw_path).unwrap()
            } else {
                vec![1.0f32; n_alns]
            };

            windows.push(ConsensusWindow {
                wid,
                n_alns,
                rows,
                cols: bcols,
                bases,
                quals,
                supported,
                info_probs,
                base_logits,
                read_weights,
            });
        }

        windows.sort_by_key(|w| w.wid);
        let (maybe_seqs, calls) = consensus_for_read(&windows);

        if let Some(seqs) = maybe_seqs {
            if seqs.len() == 1 {
                write_sequence(&seqs[0], None, read_rec, &mut fasta_writer).unwrap();
            } else {
                for (i, seq) in seqs.iter().enumerate() {
                    write_sequence(seq, Some(i), read_rec, &mut fasta_writer).unwrap();
                }
            }
        }

        for call in calls {
            writeln!(
                info_writer,
                "{}\t{}\t{}\t{}\t{:.6}\t{}",
                read_id, call.wid, call.pos, call.ins, call.info_prob, call.pred_base as char
            )
            .unwrap();
        }
    }

    fasta_writer.flush().unwrap();
    info_writer.flush().unwrap();
}

fn write_sequence<W: Write>(
    seq: &[u8],
    idx: Option<usize>,
    read: &SeqRecord,
    writer: &mut W,
) -> std::io::Result<()> {
    writer.write_all(b">")?;
    writer.write_all(&read.id)?;
    if let Some(i) = idx {
        write!(writer, ":{}", i)?;
    }
    if let Some(desc) = read.description.as_ref() {
        writer.write_all(b" ")?;
        writer.write_all(desc)?;
    }
    writer.write_all(b"\n")?;
    writer.write_all(seq)?;
    writer.write_all(b"\n")?;
    Ok(())
}
EOF

cargo build --manifest-path /workspace/engine/Cargo.toml --release --offline

cat <<'EOF' > /workspace/gpu_infer/infer.py
#!/usr/bin/env python3
"""Deterministic PyTorch-CUDA Multi-Window, Multi-Ploidy Window-HMM &
Strand-Deconfounded Variational EM Inference Engine.

Jointly resolves:
  1. True informative variant sites (SNPs, short indels, heterozygous homopolymer
     length polymorphisms) vs strand-biased systematic pore errors & homopolymer jitter,
     even under strong haplotype-strand skew.
  2. Adaptive ploidy / paralog copy-number model selection (K in {1, 2, 3, 4}).
  3. Cross-window read linkage via Forward-Backward Window-HMM, bridging sparse-SNP
     windows while dynamically switching chimeric query alignments at breakpoints.
  4. Haplotype-weighted, strand-balanced, Phred-calibrated base calling correcting
     target-read sequencing errors without collapsing minority haplotypes/paralogs.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

BASE_LUT = np.full(256, 11, dtype=np.int64)
for ch, code in [
    ("A", 0), ("C", 1), ("G", 2), ("T", 3), ("*", 4),
    ("a", 5), ("c", 6), ("g", 7), ("t", 8), ("#", 9),
    (".", 10),
]:
    BASE_LUT[ord(ch)] = code


def load_manifest(feat_dir: Path) -> List[dict]:
    rows = []
    with open(feat_dir / "manifest.tsv", "r", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            rows.append({
                "read_id": p[0],
                "rid": int(p[1]),
                "read_len": int(p[2]),
                "n_windows": int(p[3]),
                "window_size": int(p[4]),
            })
    return rows


def load_windows_tsv(read_feat_dir: Path) -> List[dict]:
    wins = []
    with open(read_feat_dir / "windows.tsv", "r", encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            line = line.strip()
            if not line:
                continue
            p = line.split("\t")
            wins.append({
                "wid": int(p[0]),
                "n_alns": int(p[1]),
                "win_len": int(p[2]),
                "pileup_len": int(p[3]),
                "n_supported": int(p[4]),
            })
    return wins


def compute_flank_phred_gpu(toks: torch.Tensor, phred: torch.Tensor, row_idx: torch.Tensor) -> torch.Tensor:
    """Estimate effective Phred quality at supported rows on GPU, imputing gap cells
    ('*'/'#') from neighboring non-gap base qualities within +-3 rows.
    toks: [L, R], phred: [L, R], row_idx: [S] -> returns [S, R] float32.
    """
    L, R = toks.shape
    non_gap_mask = ((toks < 4) | ((toks >= 5) & (toks <= 8))).float()  # [L, R]
    valid_q = phred * non_gap_mask  # [L, R]

    # 1D convolution along L (kernel size 7, excluding center or including neighbors)
    # Transpose to [R, 1, L] for fast batched conv1d on GPU
    kernel = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0], device=toks.device, dtype=torch.float32).view(1, 1, 7)
    q_sum = F.conv1d(valid_q.t().unsqueeze(1), kernel, padding=3).squeeze(1).t()  # [L, R]
    q_cnt = F.conv1d(non_gap_mask.t().unsqueeze(1), kernel, padding=3).squeeze(1).t()  # [L, R]
    flank_q = torch.where(q_cnt > 0.5, q_sum / q_cnt.clamp_min(1.0), torch.full_like(q_sum, 12.0))
    flank_q = flank_q.clamp(6.0, 20.0)

    s_toks = toks[row_idx]
    s_phred = phred[row_idx]
    s_flank = flank_q[row_idx]
    is_gap = (s_toks == 4) | (s_toks == 9)
    return torch.where(is_gap, s_flank, s_phred.clamp(5.0, 35.0))


def compute_null_multinomial_ll_gpu(
    oh_w: torch.Tensor,     # [S, U, 5] quality-weighted one-hot
    oh_w_st: torch.Tensor,  # [2, S, U, 5] strand-split quality-weighted one-hot
    alpha: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apples-to-apples Dirichlet-multinomial null log-likelihoods:
      - LL0_hom: single distribution across all reads
      - LL0_str: separate distributions on '+' and '-' strands (captures strand-biased pore errors)
      - LL0 = max(LL0_hom, LL0_str - 2.0)
    """
    c_hom = oh_w.sum(dim=1)  # [S, 5]
    n_hom = c_hom.sum(dim=-1, keepdim=True)
    ll_hom = (c_hom * torch.log(((c_hom + alpha) / (n_hom + 5.0 * alpha)).clamp_min(1e-6))).sum(dim=-1)

    c_str = oh_w_st.sum(dim=2)  # [2, S, 5]
    n_str = c_str.sum(dim=-1, keepdim=True)
    ll_str = (c_str * torch.log(((c_str + alpha) / (n_str + 5.0 * alpha)).clamp_min(1e-6))).sum(dim=(0, 2))

    ll0 = torch.maximum(ll_hom, ll_str - 2.0)
    return ll0, ll_hom, ll_str


def compute_same_strand_linkage_weights_gpu(
    X: torch.Tensor,          # [S, U] int64
    ST_s: torch.Tensor,       # [S, U] int64
    Q_ph: torch.Tensor,       # [S, U] float32 effective Phred quality
    win_of_s: torch.Tensor,   # [S] int64
    n_wins: int,
) -> torch.Tensor:
    """Estimate per-column strand-deconfounded linkage weight omega_s in [0, 1].
    Computes sample-size-calibrated Pearson z-scores (|r| * sqrt(n_shared - 2))
    separately within '+' and '-' strands across ALL windows of the read (masking
    |i - j| <= 4 so multi-bp indels do not self-correlate).
    - Random sequencing errors have z ~ |N(0,1)| (and depressed minor-allele Q).
    - Strand-biased pore errors fail within-strand cross-column linkage (z ~ 0).
    - True informative variants exhibit strong z-scores across BOTH strands and
      multiple distant partner sites!
    """
    S, U = X.shape
    device = X.device
    if S <= 1:
        return torch.ones(S, device=device, dtype=torch.float32)

    valid = (X >= 0)
    valid_q = valid.clone()
    valid_q[:, 0] = False

    X_safe = X.clamp_min(0)
    w_q = (Q_ph / 25.0).clamp(0.2, 1.5) * valid_q.float()
    oh_q = F.one_hot(X_safe, num_classes=5).float() * w_q.unsqueeze(-1)
    cnt_all = oh_q.sum(dim=1)  # [S, 5]
    top2_idx = torch.topk(cnt_all, k=2, dim=-1).indices
    maj_cls = top2_idx[:, 0]
    min_cls = top2_idx[:, 1]

    is_min = (X == min_cls.unsqueeze(1)) & valid_q
    is_maj = (X == maj_cls.unsqueeze(1)) & valid_q
    in_top2 = is_min | is_maj

    min_f_all = is_min.float()
    min_tot = min_f_all.sum(dim=1)
    min_q_mean = (Q_ph * min_f_all).sum(dim=1) / min_tot.clamp_min(1.0)
    q_factor = ((min_q_mean - 11.5) / 6.0).clamp(0.15, 1.0)

    # Restrict S x S linkage matrix to top candidate polymorphic columns (<= 512)
    # to guarantee tiny O(MB) GPU VRAM even under high-error R9.4.1 regimes!
    cand_score = min_tot * q_factor
    if S > 512:
        cand_idx = torch.topk(cand_score, k=512).indices
        cand_idx, _ = torch.sort(cand_idx)
    else:
        cand_idx = torch.arange(S, device=device)

    Sc = int(cand_idx.numel())
    in_top2_c = in_top2[cand_idx]
    is_min_c = is_min[cand_idx]
    ST_c = ST_s[cand_idx]
    q_fac_c = q_factor[cand_idx]

    z2_sum = torch.zeros((Sc, Sc), device=device, dtype=torch.float32)
    n_act = torch.zeros((Sc, Sc), device=device, dtype=torch.float32)

    for st in (0, 1):
        m_st = in_top2_c & (ST_c == st)
        m_f = m_st.float()
        n_st = m_f.sum(dim=1, keepdim=True)
        min_f = (is_min_c & m_st).float()
        min_cnt = min_f.sum(dim=1, keepdim=True)
        maj_cnt = n_st - min_cnt
        col_ok = ((min_cnt >= 2.0) & (maj_cnt >= 2.0)).squeeze(-1)

        mu = min_cnt / n_st.clamp_min(1.0)
        centered = (min_f - mu) * m_f
        num = centered @ centered.t()
        c2 = centered * centered
        var_i = c2 @ m_f.t()
        var_j = m_f @ c2.t()
        n_shared = m_f @ m_f.t()
        denom = torch.sqrt((var_i * var_j).clamp_min(1e-6))
        r2 = (num / denom).pow(2).clamp(0.0, 0.999)
        z2_st = n_shared * r2
        min_sh = 4.0 if U <= 30 else 5.0
        pair_ok = (n_shared >= min_sh) & col_ok.unsqueeze(1) & col_ok.unsqueeze(0)
        z2_sum = z2_sum + torch.where(pair_ok, z2_st, torch.zeros_like(z2_st))
        n_act = n_act + pair_ok.float()

    # Mask self & nearby columns in original S index space (|i - j| <= 4)
    near_mask = (cand_idx.unsqueeze(1) - cand_idx.unsqueeze(0)).abs() <= 4
    z2_sum = z2_sum.masked_fill(near_mask, 0.0)
    n_act = n_act.masked_fill(near_mask, 0.0)

    z_stat = torch.sqrt((z2_sum / n_act.clamp_min(1.0)).clamp_min(0.0)) * torch.where(
        n_act >= 1.5, torch.full_like(n_act, 1.35), torch.where(n_act >= 0.5, torch.ones_like(n_act), torch.zeros_like(n_act))
    )
    k_top = min(8, max(1, Sc - 9))
    top_z = torch.topk(z_stat, k=k_top, dim=1).values.mean(dim=1)
    eff_z = top_z * q_fac_c

    thresh = max(2.6, float(torch.quantile(eff_z, 0.78).item()) if Sc > 80 else 2.4)
    omega_c = ((eff_z - thresh) / 1.8).clamp(0.0, 1.0)
    if float((omega_c > 0.25).sum().item()) < 4:
        k_keep = min(max(6, Sc // 8), Sc)
        top_idx = torch.topk(eff_z, k=k_keep).indices
        omega_c = torch.zeros(Sc, device=device, dtype=torch.float32)
        omega_c[top_idx] = (eff_z[top_idx] / eff_z[top_idx].max().clamp_min(1e-6)).clamp(0.2, 1.0)

    omega = torch.zeros(S, device=device, dtype=torch.float32)
    omega[cand_idx] = omega_c
    return omega


def medoid_views_gpu(X, win_of_s, omega, M, max_k):
    """Rank query medoids once per view. Smaller models reuse the same prefixes."""
    S, U = X.shape
    device = X.device
    valid = (X >= 0).float()
    bases = F.one_hot(X.clamp_min(0), num_classes=5).float() * valid[..., None]
    bases = bases.permute(0, 2, 1).reshape(S * 5, U)
    w = torch.where(omega.sum() >= 1.0, omega, torch.ones_like(omega))
    # Linkage can select many redundant sites separating the same copies.
    # Preserve an all-site view for independent, less frequent variants.
    views = torch.stack((w, torch.ones_like(w)))
    if M > 1:
        # Half-read and individual-window starts let unbroken segments seed
        # clusters even when many queries change copy along the alignment.
        halves = F.one_hot((win_of_s >= M // 2).long(), 2).T * w
        local = F.one_hot(win_of_s, M).T * w
        if M > 2:
            strongest = local.sum(1).argsort(descending=True, stable=True)[:2]
            halves = torch.cat((halves, local[strongest]))
        views = torch.cat((views, halves[halves.sum(1) >= 1.5]))

    shared = (views[:, :, None] * valid).transpose(1, 2) @ valid
    matches = (views.repeat_interleave(5, dim=1)[:, :, None] * bases).transpose(1, 2) @ bases
    sim = (matches / shared.clamp_min(1e-6)).clamp(0, 1)
    # One spectral filtering step on the all-site query graph. Centering
    # removes the common consensus. Comparing the resulting rows emphasizes
    # repeatable copy differences over isolated base errors.
    graph = sim[1]
    common = graph[:, 1:].mean(1, keepdim=True)
    centered = graph - common - common.T + common[1:].mean()
    centered.fill_diagonal_(0)
    embedding = F.normalize(centered[:, 1:], dim=1)
    spectral = ((embedding @ embedding.T) + 1) * 0.5
    sim = torch.cat((sim, spectral[None]))
    shared = torch.cat((shared, shared[1:2]))
    views = torch.cat((views, views[1:2]))
    coverage = shared.diagonal(dim1=1, dim2=2)
    eligible = coverage >= 0.5 * coverage[:, 1:].amax(1, keepdim=True).clamp_min(1e-5)
    eligible[:, 0] = False
    enough = shared >= 0.4 * torch.maximum(coverage[:, :, None], coverage[:, None, :])
    enough &= shared > 0
    # A medoid needs independent nearby queries. Saturating support lets a
    # small, coherent minority compete with a much larger majority.
    neighbors = enough & eligible[:, None, :] & ~torch.eye(U, device=device, dtype=torch.bool)
    kernel = torch.exp(-12.0 * (1.0 - sim)) * neighbors
    support = kernel.sum(2)
    density = (support / (support + 2.0)) * (coverage / views.sum(1, keepdim=True)).sqrt()
    batch = torch.arange(len(views), device=device)
    separation = torch.ones_like(density)
    similarities = []
    for _ in range(max_k):
        score = (density * separation).masked_fill(~eligible, -1.0)
        idx = score.argmax(1)
        chosen = torch.where(enough[batch, idx], sim[batch, idx], -1.0)
        similarities.append(chosen)
        separation = torch.minimum(separation, (1.0 - chosen).clamp_max(1.0))
        eligible[batch, idx] = False
    return torch.stack(similarities, dim=-1)


def deterministic_init_batch_gpu(medoid_sim, M, K):
    sim = medoid_sim[:, :, :K]
    best, nearest = sim.max(dim=2)
    q = torch.full_like(sim, 0.05 / (K - 1))
    q.scatter_(2, nearest[..., None], 0.95)
    # No arbitrary assignment to the first copy for queries outside this view.
    q = torch.where(best[..., None] < 0, 1.0 / K, q)
    q[:, 0] = 1.0 / K
    return q[:, None].expand(-1, M, -1, -1)


def forward_backward_hmm_batched_gpu(
    emit: torch.Tensor,         # [B, M, U, K]
    PRES: torch.Tensor,         # [M, U] bool
    log_prior_q: torch.Tensor,  # [B, K]
    gamma_qry: float = 0.05,
    gamma_tgt: float = 0.0005,
) -> torch.Tensor:
    """Exact batched log-space Forward-Backward HMM over [B, M, U, K] on GPU."""
    B, M, U, K = emit.shape
    device = emit.device
    if K == 1:
        return torch.ones((B, M, U, 1), device=device, dtype=torch.float32)

    log_stay_q = math.log(1.0 - gamma_qry)
    log_sw_q = math.log(gamma_qry / max(1, K - 1))
    log_stay_t = math.log(1.0 - gamma_tgt)
    log_sw_t = math.log(gamma_tgt / max(1, K - 1))

    Tq = torch.full((K, K), log_sw_q, device=device, dtype=torch.float32)
    Tq.fill_diagonal_(log_stay_q)
    Tt = torch.full((K, K), log_sw_t, device=device, dtype=torch.float32)
    Tt.fill_diagonal_(log_stay_t)

    em = torch.where(PRES[None, :, :, None], emit, torch.zeros_like(emit))

    log_pi = log_prior_q[:, None, :].expand(B, U, K).clone()
    log_pi[:, 0, :] = -math.log(K)

    alpha = torch.zeros((B, M, U, K), device=device, dtype=torch.float32)
    a0 = log_pi + em[:, 0]
    alpha[:, 0] = a0 - torch.logsumexp(a0, dim=-1, keepdim=True)

    for m in range(1, M):
        prev = alpha[:, m - 1]  # [B, U, K]
        trans = torch.logsumexp(prev.unsqueeze(3) + Tq[None, None, :, :], dim=2)  # [B, U, K]
        trans[:, 0, :] = torch.logsumexp(prev[:, 0, :].unsqueeze(2) + Tt[None, :, :], dim=1)
        am = trans + em[:, m]
        alpha[:, m] = am - torch.logsumexp(am, dim=-1, keepdim=True)

    beta = torch.zeros((B, M, U, K), device=device, dtype=torch.float32)
    for m in range(M - 2, -1, -1):
        nxt = em[:, m + 1] + beta[:, m + 1]  # [B, U, K]
        bm = torch.logsumexp(Tq[None, None, :, :] + nxt.unsqueeze(2), dim=3)  # [B, U, K]
        bm[:, 0, :] = torch.logsumexp(Tt[None, :, :] + nxt[:, 0, :].unsqueeze(1), dim=2)
        beta[:, m] = bm - torch.logsumexp(bm, dim=-1, keepdim=True)

    return F.softmax(alpha + beta, dim=-1)


def fit_k_model_gpu(
    X: torch.Tensor,          # [S, U]
    oh_w: torch.Tensor,       # [S, U, 5] quality-weighted one-hot
    oh_w_st: torch.Tensor,    # [2, S, U, 5]
    oh_v: torch.Tensor,       # [S, U, 5] unweighted valid one-hot
    PRES: torch.Tensor,       # [M, U]
    win_of_s: torch.Tensor,   # [S]
    LL0: torch.Tensor,        # [S]
    LL0_str: torch.Tensor,    # [S]
    medoid_sim: torch.Tensor,  # [B, U, max_k]
    K: int,
    n_iters: int = 8,
):
    """Run batched multi-start deterministic Window-HMM Variational EM on GPU."""
    S, U = X.shape
    M = PRES.shape[0]
    device = X.device
    valid_f = (X >= 0).float()
    alpha_dir = 0.25

    if K == 1 or S == 0:
        Q = torch.ones((M, U, 1), device=device, dtype=torch.float32)
        pi_s = torch.zeros(S, device=device, dtype=torch.float32)
        return {
            "K": 1,
            "score": float(LL0.sum().item()),
            "Q": Q,
            "pi_s": pi_s,
            "valid_model": True,
        }

    # Depth-aware BIC penalty per column and within-strand threshold (adapts smoothly
    # from low-coverage 8x windows up to high-depth 80x multi-copy SD loci!)
    depth_s = valid_f[:, 1:].sum(dim=1).clamp_min(4.0)  # [S]
    log_n_s = torch.log(depth_s)  # [S] (ln(8)=2.08, ln(60)=4.09)
    col_pen_s = (0.75 + 0.35 * (K - 1)) * log_n_s + 0.8 * K  # [S] (~3.1 at 8x K=2, ~6.1 at 60x K=2)
    within_pen_s = (0.55 + 0.25 * (K - 1)) * log_n_s + 0.5  # [S] (~2.2 at 8x K=2, ~3.8 at 60x K=2)
    # Small fragments have fewer observations to offset the prior. Scale
    # the evidence cost continuously with effective coverage.
    depth_scale = (depth_s / 24.0).clamp(0.60, 1.0)
    col_pen_s *= depth_scale
    within_pen_s *= depth_scale
    occ_req_s = torch.minimum(torch.full_like(depth_s, 2.0), (0.14 * depth_s).clamp_min(1.05))  # [S]

    Q = deterministic_init_batch_gpu(medoid_sim, M, K)  # [B, M, U, K]
    B = Q.shape[0]
    chunk_s = 512
    membership = F.one_hot(win_of_s, M).T.float()

    for it in range(n_iters):
        emit = torch.zeros((B, M, U, K), device=device, dtype=torch.float32)
        for s0 in range(0, S, chunk_s):
            s1 = min(S, s0 + chunk_s)
            w_ch = win_of_s[s0:s1]
            Q_s = Q[:, w_ch, :, :]  # [B, cs, U, K]
            Q_sT = Q_s.transpose(2, 3)

            C_k = torch.matmul(Q_sT, oh_w[s0:s1].unsqueeze(0))
            N_k = C_k.sum(dim=-1, keepdim=True)
            theta_k = (C_k + alpha_dir) / (N_k + 5.0 * alpha_dir)
            L1 = (C_k * torch.log(theta_k.clamp_min(1e-6))).sum(dim=(2, 3))

            C_st0 = torch.matmul(Q_sT, oh_w_st[0, s0:s1].unsqueeze(0))
            C_st1 = torch.matmul(Q_sT, oh_w_st[1, s0:s1].unsqueeze(0))
            N_st0 = C_st0.sum(dim=-1, keepdim=True)
            N_st1 = C_st1.sum(dim=-1, keepdim=True)
            L1_str = (
                (C_st0 * torch.log(((C_st0 + alpha_dir) / (N_st0 + 5.0 * alpha_dir)).clamp_min(1e-6))).sum(dim=(2, 3))
                + (C_st1 * torch.log(((C_st1 + alpha_dir) / (N_st1 + 5.0 * alpha_dir)).clamp_min(1e-6))).sum(dim=(2, 3))
            )
            within_gain = L1_str - LL0_str[s0:s1].unsqueeze(0)

            occ_k = (Q_s[:, :, 1:, :] * valid_f[None, s0:s1, 1:, None]).sum(dim=2) >= occ_req_s[None, s0:s1, None]
            C_bal = C_st0 / N_st0.clamp_min(1.0) + C_st1 / N_st1.clamp_min(1.0)
            b_star = C_bal.argmax(dim=-1)
            b_oh = F.one_hot(b_star, num_classes=5).float() * occ_k.unsqueeze(-1).float()
            has_split = (b_oh.sum(dim=2) > 0.5).sum(dim=-1) >= 2

            # Warm up on weaker sites while responsibilities are still soft.
            cp = col_pen_s[s0:s1].unsqueeze(0) * (0.75 if it < 2 else 1.0)
            gain_vs_h0 = torch.maximum(
                L1 - LL0[s0:s1].unsqueeze(0) - cp,
                within_gain - (cp + 1.2 * (K - 1)),
            )
            within_ok = within_gain >= within_pen_s[s0:s1].unsqueeze(0)
            delta_eff = torch.where(has_split & within_ok, gain_vs_h0, torch.full_like(gain_vs_h0, -15.0))
            pi_c = torch.sigmoid(delta_eff / 1.5)

            emit_theta = (theta_k * 0.94 + 0.012).clamp_min(0.012)
            emit_log_p = torch.log(emit_theta)
            ll_suk = torch.matmul(oh_v[s0:s1].unsqueeze(0), emit_log_p.transpose(2, 3))
            w_ll_suk = ll_suk * pi_c[:, :, None, None]
            # Fixed-order reduction avoids atomic scatter races on CUDA.
            by_window = membership[:, s0:s1] @ w_ll_suk.flatten(2)
            emit += by_window.view(B, M, U, K)

        if it < 3:
            emit = emit * 0.6

        q_mass = (Q[:, :, 1:, :] * PRES[None, :, 1:, None].float()).sum(dim=(1, 2))
        prior_q = (q_mass + 1.0) / (q_mass.sum(dim=-1, keepdim=True) + K)
        log_prior_q = torch.log(prior_q.clamp_min(1e-4))
        Q = forward_backward_hmm_batched_gpu(emit, PRES, log_prior_q)

    # Final chunked evaluation of all B seeds (strictly bounded GPU VRAM!)
    pi_s = torch.zeros((B, S), device=device, dtype=torch.float32)
    info_mask = torch.zeros((B, S), device=device, dtype=torch.bool)
    b_star_all = torch.zeros((B, S, K), device=device, dtype=torch.long)
    col_best_sum = torch.zeros(B, device=device, dtype=torch.float32)

    for s0 in range(0, S, chunk_s):
        s1 = min(S, s0 + chunk_s)
        w_ch = win_of_s[s0:s1]
        Q_s = Q[:, w_ch, :, :]
        Q_sT = Q_s.transpose(2, 3)

        C_k = torch.matmul(Q_sT, oh_w[s0:s1].unsqueeze(0))
        N_k = C_k.sum(dim=-1, keepdim=True)
        L1 = (C_k * torch.log(((C_k + alpha_dir) / (N_k + 5.0 * alpha_dir)).clamp_min(1e-6))).sum(dim=(2, 3))

        C_st0 = torch.matmul(Q_sT, oh_w_st[0, s0:s1].unsqueeze(0))
        C_st1 = torch.matmul(Q_sT, oh_w_st[1, s0:s1].unsqueeze(0))
        N_st0 = C_st0.sum(dim=-1, keepdim=True)
        N_st1 = C_st1.sum(dim=-1, keepdim=True)
        L1_str = (
            (C_st0 * torch.log(((C_st0 + alpha_dir) / (N_st0 + 5.0 * alpha_dir)).clamp_min(1e-6))).sum(dim=(2, 3))
            + (C_st1 * torch.log(((C_st1 + alpha_dir) / (N_st1 + 5.0 * alpha_dir)).clamp_min(1e-6))).sum(dim=(2, 3))
        )
        within_gain = L1_str - LL0_str[s0:s1].unsqueeze(0)

        occ_k = (Q_s[:, :, 1:, :] * valid_f[None, s0:s1, 1:, None]).sum(dim=2) >= occ_req_s[None, s0:s1, None]
        C_bal = C_st0 / N_st0.clamp_min(1.0) + C_st1 / N_st1.clamp_min(1.0)
        bs_c = C_bal.argmax(dim=-1)
        b_star_all[:, s0:s1, :] = bs_c
        b_oh = F.one_hot(bs_c, num_classes=5).float() * occ_k.unsqueeze(-1).float()
        has_split = (b_oh.sum(dim=2) > 0.5).sum(dim=-1) >= 2

        cp = col_pen_s[s0:s1].unsqueeze(0)
        gain_vs_h0 = torch.maximum(
            L1 - LL0[s0:s1].unsqueeze(0) - cp,
            within_gain - (cp + 1.2 * (K - 1)),
        )
        within_ok = within_gain >= within_pen_s[s0:s1].unsqueeze(0)
        im_c = has_split & within_ok & (gain_vs_h0 > 0.0)
        info_mask[:, s0:s1] = im_c
        pi_s[:, s0:s1] = torch.where(has_split & within_ok, torch.sigmoid(gain_vs_h0 / 1.5), torch.zeros_like(gain_vs_h0))
        cb = torch.where(im_c, LL0[s0:s1].unsqueeze(0) + gain_vs_h0, LL0[s0:s1].unsqueeze(0))
        col_best_sum = col_best_sum + cb.sum(dim=1)

    b_star = b_star_all
    cluster_pen = 16.0 * (K - 1)
    scores = col_best_sum - cluster_pen  # [B]

    mean_occ_bk = (Q[:, :, 1:, :] * PRES[None, :, 1:, None].float()).sum(dim=2).mean(dim=1)  # [B, K]
    mean_tot_cov = float(PRES[:, 1:].float().sum(dim=1).mean().item())
    min_occ_req = min(2.8, max(1.8, 0.11 * mean_tot_cov))

    # Each retained pair must disagree at enough informative sites.
    pairs = torch.triu_indices(K, K, offset=1, device=device)
    diffs = b_star[:, :, pairs[0]] != b_star[:, :, pairs[1]]
    min_diff = (diffs & info_mask[..., None]).sum(1).amin(1)
    valid = (mean_occ_bk.amin(1) >= min_occ_req) & (min_diff >= (2 if K >= 3 else 1))
    best_b = int(scores.masked_fill(~valid, -torch.inf).argmax().item())
    best_valid = bool(valid[best_b].item())
    best_score = float(scores[best_b].item())

    return {
        "K": K,
        "score": best_score,
        "Q": Q[best_b],
        "pi_s": pi_s[best_b],
        "valid_model": best_valid,
    }


def infer_single_read_gpu(
    r_feat_dir: Path,
    r_pred_dir: Path,
    wins: List[dict],
    lut_t: torch.Tensor,
    device: torch.device,
) -> Tuple[int, int]:
    """Run coupled multi-window GPU inference for one target read."""
    r_pred_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for w in wins:
        if w["n_alns"] < 2:
            continue
        if not runs or w["wid"] != runs[-1][-1]["wid"] + 1:
            runs.append([])
        runs[-1].append(w)

    n_windows = n_sites = 0
    for run in runs:
        nw, ns = infer_run_gpu(r_feat_dir, r_pred_dir, run, lut_t, device)
        n_windows += nw
        n_sites += ns
    return n_windows, n_sites


def infer_run_gpu(r_feat_dir, r_pred_dir, valid_wins, lut_t, device):
    """Fit one connected fragment, with its own query index and copy labels."""
    win_data = []
    qid_set = set()
    for w in valid_wins:
        wid = w["wid"]
        n_alns = w["n_alns"]
        bases_np = np.load(r_feat_dir / f"{wid}.bases.npy")
        quals_np = np.load(r_feat_dir / f"{wid}.quals.npy")
        supp_np = np.load(r_feat_dir / f"{wid}.supported.npy")
        qids = [ln.strip() for ln in (r_feat_dir / f"{wid}.qids.txt").read_text().splitlines() if ln.strip()]
        qids = qids[:n_alns]
        qid_set.update(qids)
        win_data.append((wid, n_alns, bases_np, quals_np, supp_np, qids))

    all_qids = sorted(qid_set)
    qid_to_u = {q: idx + 1 for idx, q in enumerate(all_qids)}
    U = 1 + len(all_qids)
    M = len(win_data)

    X_chunks = []
    Q_chunks = []
    ST_chunks = []
    W_chunks = []
    win_local_cols = []
    PRES = torch.zeros((M, U), device=device, dtype=torch.bool)
    PRES[:, 0] = True
    n_supp_total = 0

    for m, (wid, n_alns, bases_np, quals_np, supp_np, qids) in enumerate(win_data):
        active_cols = min(n_alns + 1, bases_np.shape[1])
        u_cols = [0] + [qid_to_u[q] for q in qids[:active_cols - 1]]
        win_local_cols.append(u_cols[1:])
        u_idx_t = torch.tensor(u_cols, device=device, dtype=torch.long)
        PRES[m, u_idx_t] = True

        n_s = int(supp_np.shape[0])
        n_supp_total += n_s
        if n_s == 0:
            continue

        bases_t = torch.from_numpy(bases_np[:, :active_cols].astype(np.int64)).to(device)
        quals_t = torch.from_numpy(quals_np[:, :active_cols].astype(np.float32)).to(device)
        toks = lut_t[bases_t]
        phred = (quals_t - 33.0).clamp_min(0.0)

        tgt_non_gap = (toks[:, 0] != 4).nonzero(as_tuple=False).squeeze(-1)
        supp_t = torch.from_numpy(supp_np.astype(np.int64)).to(device)
        row_idx = tgt_non_gap[supp_t[:, 0]] + supp_t[:, 1]

        s_toks = toks[row_idx]
        s_phred_eff = compute_flank_phred_gpu(toks, phred, row_idx)

        s_valid = s_toks < 10
        s_cls = torch.where(s_valid, s_toks % 5, torch.full_like(s_toks, -1))
        s_str = torch.where(s_valid, (s_toks >= 5).long(), torch.full_like(s_toks, -1))

        X_m = torch.full((n_s, U), -1, device=device, dtype=torch.long)
        Q_m = torch.full((n_s, U), 12.0, device=device, dtype=torch.float32)
        ST_m = torch.full((n_s, U), -1, device=device, dtype=torch.long)
        X_m[:, u_idx_t] = s_cls
        Q_m[:, u_idx_t] = s_phred_eff
        ST_m[:, u_idx_t] = s_str

        X_chunks.append(X_m)
        Q_chunks.append(Q_m)
        ST_chunks.append(ST_m)
        W_chunks.append(torch.full((n_s,), m, device=device, dtype=torch.long))

    if n_supp_total == 0:
        for m, (wid, n_alns, _, _, _, _) in enumerate(win_data):
            np.save(r_pred_dir / f"{wid}.base_logits.npy", np.zeros((0, 5), dtype=np.float32))
            np.save(r_pred_dir / f"{wid}.info_probs.npy", np.zeros((0,), dtype=np.float32))
            np.save(r_pred_dir / f"{wid}.read_weights.npy", np.ones((n_alns,), dtype=np.float32))
        return M, 0

    X = torch.cat(X_chunks, dim=0)            # [S, U]
    Q_ph = torch.cat(Q_chunks, dim=0)         # [S, U]
    ST_s = torch.cat(ST_chunks, dim=0)        # [S, U]
    win_of_s = torch.cat(W_chunks, dim=0)     # [S]

    # Calibrated per-cell base error probability
    p_err = torch.pow(10.0, -Q_ph / 10.0).clamp(0.002, 0.35)
    is_gap_s = (X == 4)
    p_err = torch.where(is_gap_s, p_err.clamp_min(0.05), p_err)

    valid_m = (X >= 0)
    valid_f = valid_m.float()
    X_safe = X.clamp_min(0)
    oh_v = F.one_hot(X_safe, num_classes=5).float() * valid_f.unsqueeze(-1)  # [S, U, 5]
    # Quality-weighted one-hot for apples-to-apples Dirichlet-multinomial EM
    oh_w = oh_v * (1.0 - p_err).unsqueeze(-1)  # [S, U, 5]
    oh_w_st = torch.stack([
        oh_w * (ST_s == 0).float().unsqueeze(-1),
        oh_w * (ST_s == 1).float().unsqueeze(-1),
    ], dim=0)  # [2, S, U, 5]

    LL0, _, LL0_str = compute_null_multinomial_ll_gpu(oh_w, oh_w_st)
    omega = compute_same_strand_linkage_weights_gpu(X, ST_s, Q_ph, win_of_s, M)

    # Adaptive multi-ploidy model selection across K in {1, 2, 3, 4}
    max_k = min(4, (U - 1) // 3)
    medoid_sim = medoid_views_gpu(X, win_of_s, omega, M, max_k) if max_k >= 2 else None
    best = fit_k_model_gpu(X, oh_w, oh_w_st, oh_v, PRES, win_of_s, LL0, LL0_str, medoid_sim, K=1)
    for K in (2, 3, 4):
        if U - 1 < K * 3:
            break
        cand = fit_k_model_gpu(X, oh_w, oh_w_st, oh_v, PRES, win_of_s, LL0, LL0_str, medoid_sim, K=K)
        if cand["valid_model"] and cand["score"] > best["score"]:
            best = cand

    Q_post = best["Q"]      # [M, U, K*]
    pi_s = best["pi_s"]     # [S]

    # Per-window same-haplotype read weights: w[m, u] = sum_k Q[m, 0, k] * Q[m, u, k]
    tgt_post = Q_post[:, 0, :]  # [M, K*]
    same_hap_w = (Q_post * tgt_post.unsqueeze(1)).sum(dim=-1)  # [M, U]
    same_hap_w[:, 0] = 1.0

    # Calibrated Phred log-emission tensor LL_base [S, U, 5] for final base calling
    ll_match = torch.log(1.0 - p_err)
    ll_miss = torch.log(p_err / 4.0)
    LL_base = (oh_v * ll_match.unsqueeze(-1) + (valid_f.unsqueeze(-1) - oh_v) * ll_miss.unsqueeze(-1))

    w_s_hap = same_hap_w[win_of_s].clone()

    # Chimeric reads may switch inside a window. On either side of a
    # transition, check whether stable queries carry a clean allele split.
    if best["K"] >= 2 and M >= 2:
        adjacent = torch.minimum(Q_post[:-1], Q_post[1:])
        stable = torch.cat((Q_post[:1], adjacent))
        stable = torch.minimum(stable, torch.cat((adjacent, Q_post[-1:])))
        stable[:, 0] = 0
        stable = stable * PRES[..., None]
        support = stable[win_of_s].transpose(1, 2)
        c0 = support @ oh_w_st[0]
        c1 = support @ oh_w_st[1]
        counts = c0 + c1
        n_match, label = counts.max(2)
        purity = n_match / counts.sum(2).clamp_min(1)
        trusted = (n_match >= 4.5) & (purity >= 0.85)
        strand_ok = torch.minimum(c0, c1).gather(2, label[..., None]).squeeze(2) >= 0.8
        trusted &= strand_ok
        alleles = (F.one_hot(label, 5) * trusted[..., None]).sum(1) > 0
        # Require substantial local changes of copy and an anchored target.
        changed = ((Q_post - stable)[:, 1:] * PRES[:, 1:, None]).sum((1, 2))
        anchor = (trusted * tgt_post[win_of_s]).sum(1) > 0.5
        rescue = (changed[win_of_s] >= 3) & (alleles.sum(1) >= 2) & anchor & (pi_s < 0.5)
        pi_s = torch.where(rescue, 0.5 + 0.4 * purity.mean(1), pi_s)
        anchor_w = (stable * tgt_post[:, None, :]).sum(-1)
        w_s_hap = torch.where(rescue[:, None], anchor_w[win_of_s], w_s_hap)

    w_q_sum = (w_s_hap[:, 1:] * (X[:, 1:] >= 0).float()).sum(dim=1)
    w_s_hap[:, 0] = torch.where(w_q_sum >= 4.0, torch.full_like(w_q_sum, 0.5), torch.ones_like(w_q_sum))

    is_info = (pi_s >= 0.5).unsqueeze(1)
    w_use = torch.where(is_info, w_s_hap, torch.ones_like(w_s_hap)) * valid_f  # [S, U]

    ll_st = []
    w_st_list = []
    for st in (0, 1):
        m_st = (ST_s == st).float() * w_use
        w_st_list.append(m_st.sum(dim=1))
        ll_st.append((LL_base * m_st.unsqueeze(-1)).sum(dim=1))

    both_str = (w_st_list[0] >= 2.5) & (w_st_list[1] >= 2.5)
    eff_w = torch.minimum(w_st_list[0], w_st_list[1])
    s0 = torch.where(both_str, eff_w / w_st_list[0].clamp_min(1e-6), torch.ones_like(w_st_list[0]))
    s1 = torch.where(both_str, eff_w / w_st_list[1].clamp_min(1e-6), torch.ones_like(w_st_list[1]))
    # A gap has no measured quality. If strands disagree on its frequency
    # at a non-variant site, discount the strand with excess deletions.
    gap_frac = [((ST_s == st) & is_gap_s).sum(1) / w_st_list[st].clamp_min(1.0)
                for st in (0, 1)]
    skew = torch.where(both_str & ~is_info[:, 0], gap_frac[0] - gap_frac[1], 0.0)
    s0 *= 1.0 - 0.35 * skew.clamp_min(0)
    s1 *= 1.0 - 0.35 * (-skew).clamp_min(0)
    final_logits = ll_st[0] * s0.unsqueeze(-1) + ll_st[1] * s1.unsqueeze(-1)

    final_logits_np = final_logits.cpu().numpy().astype(np.float32)
    pi_np = pi_s.cpu().numpy().astype(np.float32)
    same_hap_np = same_hap_w.cpu().numpy().astype(np.float32)

    offset = 0
    for m, (wid, n_alns, _, _, supp_np, _) in enumerate(win_data):
        n_s = int(supp_np.shape[0])
        bl_m = final_logits_np[offset:offset + n_s]
        ip_m = pi_np[offset:offset + n_s]
        offset += n_s

        u_q = win_local_cols[m]
        rw_m = np.array([same_hap_np[m, u] for u in u_q], dtype=np.float32)
        if rw_m.shape[0] < n_alns:
            rw_m = np.pad(rw_m, (0, n_alns - rw_m.shape[0]), constant_values=0.0)

        np.save(r_pred_dir / f"{wid}.base_logits.npy", bl_m)
        np.save(r_pred_dir / f"{wid}.info_probs.npy", ip_m)
        np.save(r_pred_dir / f"{wid}.read_weights.npy", rw_m)

    return M, n_supp_total


def run_inference(feat_dir: Path, pred_dir: Path, device_str: str = "cuda:0") -> dict:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_str}', but CUDA is not available.")
    device = torch.device(device_str)

    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    manifest = load_manifest(feat_dir)
    pred_reads_dir = pred_dir / "reads"
    pred_reads_dir.mkdir(parents=True, exist_ok=True)
    lut_t = torch.from_numpy(BASE_LUT).to(device=device, dtype=torch.long)

    n_valid_windows = 0
    n_supported_total = 0

    with torch.no_grad():
        for rec in manifest:
            read_id = rec["read_id"]
            r_feat_dir = feat_dir / "reads" / read_id
            r_pred_dir = pred_reads_dir / read_id
            wins = load_windows_tsv(r_feat_dir)
            mw, ns = infer_single_read_gpu(r_feat_dir, r_pred_dir, wins, lut_t, device)
            n_valid_windows += mw
            n_supported_total += ns

    peak_vram_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    stats = {
        "device_used": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_vram_mb": round(peak_vram_mb, 3),
        "n_reads": len(manifest),
        "n_valid_windows": n_valid_windows,
        "n_supported_total": n_supported_total,
    }
    with open(pred_dir / "gpu_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def main():
    parser = argparse.ArgumentParser(description="GPU inference stage for long-read error correction.")
    parser.add_argument("--feat-dir", required=True, type=Path)
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0", type=str)
    args = parser.parse_args()
    run_inference(args.feat_dir, args.pred_dir, args.device)


if __name__ == "__main__":
    main()
EOF
chmod +x /workspace/gpu_infer/infer.py
