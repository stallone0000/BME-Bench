#!/usr/bin/env python3
"""Applies clean Section 3 Rust Stage 1 fixes (extended CIGAR, middle cg:Z:,
asymmetric PAF, first-wins dedup, fix_cigar left-align, sliced >30bp filter,
max_overlaps retention) and rebuilds /workspace/engine/target/release/longread_ec.
"""
import subprocess
from pathlib import Path

SRC = Path("/workspace/engine/src")


def apply_stage1_fixes():
    # 1. aligners.rs: support '=' and 'X' in CigarIter
    aligners_p = SRC / "aligners.rs"
    txt = aligners_p.read_text(encoding="utf-8")
    txt = txt.replace(
        "            b'M' => CigarOp::Match(len),\n            b'I' => CigarOp::Insertion(len),\n            b'D' => CigarOp::Deletion(len),",
        "            b'M' | b'=' => CigarOp::Match(len),\n            b'X' => CigarOp::Mismatch(len),\n            b'I' => CigarOp::Insertion(len),\n            b'D' => CigarOp::Deletion(len),",
    )
    aligners_p.write_text(txt, encoding="utf-8")

    # 2. windowing.rs: support '=' and 'X' in get_last_cigar_op
    win_p = SRC / "windowing.rs"
    txt = win_p.read_text(encoding="utf-8")
    txt = txt.replace(
        "        b'M' => CigarOp::Match(len),\n        b'I' => CigarOp::Insertion(len),\n        b'D' => CigarOp::Deletion(len),",
        "        b'M' | b'=' => CigarOp::Match(len),\n        b'X' => CigarOp::Mismatch(len),\n        b'I' => CigarOp::Insertion(len),\n        b'D' => CigarOp::Deletion(len),",
    )
    win_p.write_text(txt, encoding="utf-8")

    # 3. overlaps.rs: search all optional tags for cg:Z:, support asymmetric PAF, first-wins dedup
    overlaps_code = r'''use std::collections::{BTreeMap, HashMap, HashSet};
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
        Overlap { qid, qlen, qstart, qend, strand, tid, tlen, tstart, tend }
    }

    pub fn return_other_id(&self, id: u32) -> u32 {
        if self.qid == id { self.tid } else { self.qid }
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
    // Deduplicate by (target_id, query_id) first-wins!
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
        let cols: Vec<&[u8]> = line.split(|&c| c == b'\t').collect();
        if cols.len() < 13 {
            buffer.clear();
            continue;
        }

        let qname = cols[0];
        let tname = cols[5];
        if qname == tname {
            buffer.clear();
            continue;
        }
        let (Some(&qid), Some(&tid)) = (name_to_id.get(qname), name_to_id.get(tname)) else {
            buffer.clear();
            continue;
        };

        let mut cigar_opt: Option<&[u8]> = None;
        for &tag in &cols[12..] {
            if tag.starts_with(b"cg:Z:") {
                cigar_opt = Some(&tag[5..]);
                break;
            }
        }
        let Some(cigar) = cigar_opt else {
            buffer.clear();
            continue;
        };
        if cigar.is_empty() {
            buffer.clear();
            continue;
        }

        let qlen = bytes_to_u32(cols[1]);
        let qstart = bytes_to_u32(cols[2]);
        let qend = bytes_to_u32(cols[3]);
        let strand = match cols[4][0] {
            b'+' => Strand::Forward,
            b'-' => Strand::Reverse,
            _ => panic!("Invalid strand character."),
        };
        let tlen = bytes_to_u32(cols[6]);
        let tstart = bytes_to_u32(cols[7]);
        let tend = bytes_to_u32(cols[8]);

        let t_is_core = match core {
            Some(cset) => cset.contains(std::str::from_utf8(tname).unwrap()),
            None => true,
        };
        let q_is_core = match core {
            Some(cset) => cset.contains(std::str::from_utf8(qname).unwrap()),
            None => true,
        };

        let overlap = Overlap::new(qid, qlen, qstart, qend, strand, tid, tlen, tstart, tend);
        if t_is_core && processed.insert((tid, qid)) {
            tid_to_alns.entry(tid).or_default().push(Alignment::new(overlap.clone(), cigar.to_owned()));
        }
        if q_is_core && processed.insert((qid, tid)) {
            tid_to_alns.entry(qid).or_default().push(Alignment::new(overlap, cigar.to_owned()));
        }

        buffer.clear();
    }

    tid_to_alns
}
'''
    (SRC / "overlaps.rs").write_text(overlaps_code, encoding="utf-8")

    # 4. features.rs: call get_proper_cigar + fix_cigar, sliced >30bp filter, honor max_overlaps
    features_code = r'''use std::collections::HashMap;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::aligners::{encode_cigar, fix_cigar, get_proper_cigar, CigarIter, CigarOp};
use crate::npy_io::{write_npy_u16_2d, write_npy_u8_2d};
use crate::overlaps::{Alignment, Strand};
use crate::seq_io::SeqRecord;
use crate::windowing::{extract_windows, OverlapWindow};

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
        Matrix2D { rows, cols, data: vec![val; rows * cols] }
    }
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> u8 { self.data[r * self.cols + c] }
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: u8) { self.data[r * self.cols + c] = v; }
    #[inline]
    pub fn row(&self, r: usize) -> &[u8] { &self.data[r * self.cols..(r + 1) * self.cols] }
    pub fn fill_col(&mut self, col: usize, val: u8) {
        for r in 0..self.rows { self.data[r * self.cols + col] = val; }
    }
    pub fn fill_col_range(&mut self, col: usize, start: usize, end: usize, val: u8) {
        for r in start..end { self.data[r * self.cols + col] = val; }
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
                    assert!(tpos >= 1 && tpos <= max_ins.len());
                    max_ins[tpos - 1] = max_ins[tpos - 1].max(l as u16);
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
                bases, quals, col, window, cigar, offset, max_ins,
            );
        }
        Strand::Reverse => {
            let range = (qend - window.qend) as usize..(qend - window.qstart) as usize;
            let qlen = (window.qend - window.qstart) as usize;
            query.seq.get_rc_subseq(range.clone(), qbuffer);
            let qquals = &query.qual[range];
            write_ol_window_features(
                qbuffer[..qlen].iter().zip(qquals.iter().rev()).map(|(b, q)| (&BASE_LOWER[*b as usize], q)),
                bases, quals, col, window, cigar, offset, max_ins,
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
                    let (base, qual) = query_iter.next().expect("Base and quality should be present.");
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
                    let (base, qual) = query_iter.next().expect("Base and quality should be present.");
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

fn overlap_window_filter(window: &OverlapWindow, cigar: &[u8]) -> bool {
    let slice = &cigar[window.cigar_start_idx..window.cigar_end_idx];
    let slice_len = slice.len();
    for (op, range) in CigarIter::new(slice) {
        let clipped = if range == (0..slice_len) {
            window.cigar_end_offset - window.cigar_start_offset
        } else if range.start == 0 {
            op.get_length() - window.cigar_start_offset
        } else if range.end == slice_len {
            window.cigar_end_offset
        } else {
            op.get_length()
        };
        if matches!(op, CigarOp::Insertion(_) | CigarOp::Deletion(_)) && clipped > 30 {
            return false;
        }
    }
    true
}

fn get_supported(bases: &Matrix2D) -> Vec<SupportedPos> {
    const BASE_CLASS: [u8; 128] = {
        let mut t = [255u8; 128];
        let mut i = 0;
        while i < 128 {
            t[i] = match BASE_FORWARD[i] {
                b'A' => 0, b'C' => 1, b'G' => 2, b'T' => 3, b'*' => 4, _ => 255,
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
        let mut cov = 0usize;
        for &b in row {
            if b == b'.' { continue; }
            let cls = BASE_CLASS[b as usize] as usize;
            if cls < 5 {
                counter[cls] += 1;
                cov += 1;
            }
        }
        let thresh = ((cov as f64) * 0.08).floor().max(2.0) as usize;
        let n_supp = counter.iter().filter(|&&c| c >= thresh).count();
        if n_supp >= 2 {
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

        let raw_ops: Vec<CigarOp> = CigarIter::new(&alignment.cigar).map(|(op, _)| op).collect();
        let mut norm_ops = get_proper_cigar(&raw_ops, is_target, alignment.overlap.strand);

        let (ts, te, qs, qe) = if is_target {
            (alignment.overlap.tstart as usize, alignment.overlap.tend as usize,
             alignment.overlap.qstart as usize, alignment.overlap.qend as usize)
        } else {
            (alignment.overlap.qstart as usize, alignment.overlap.qend as usize,
             alignment.overlap.tstart as usize, alignment.overlap.tend as usize)
        };
        let qlen = qe - qs;
        match alignment.overlap.strand {
            Strand::Forward => reads[qid as usize].seq.get_subseq(qs..qe, qbuf),
            Strand::Reverse => reads[qid as usize].seq.get_rc_subseq(qs..qe, qbuf),
        }
        let (tshift, qshift) = fix_cigar(&mut norm_ops, &tbuf[ts..te], &qbuf[..qlen]);
        let fixed_cigar = encode_cigar(&norm_ops);

        extract_windows(
            &mut windows,
            &alignment.overlap,
            &fixed_cigar,
            tshift,
            qshift,
            is_target,
            window_size,
        );
        ovlps_cigar_map.insert(qid, fixed_cigar);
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

        if windows[i].len() > max_overlaps {
            windows[i].truncate(max_overlaps);
        }

        let n_kept = windows[i].len();
        if n_kept < 2 {
            metas.push(WindowMeta { wid: i as u16, n_alns: n_kept, win_len, pileup_len: 0, n_supported: 0 });
            continue;
        }

        let max_ins = get_max_ins_for_window(&windows[i], &ovlps_cigar_map, rid, i * window_size as usize, win_len);
        let length = max_ins.iter().map(|v| *v as usize).sum::<usize>() + max_ins.len();
        let n_cols = 1 + n_kept;
        let mut bases = Matrix2D::from_elem(length, n_cols, b'.');
        let mut quals = Matrix2D::from_elem(length, n_cols, b'!');

        write_target_for_window(i * window_size as usize, read, &max_ins, &mut bases, &mut quals, win_len, tbuf);
        for (j, ow) in windows[i].iter().enumerate() {
            let qid = ow.overlap.return_other_id(rid);
            get_features_for_ol_window(
                &mut bases, &mut quals, j + 1, ow,
                ovlps_cigar_map.get(&qid).unwrap(),
                &reads[qid as usize],
                ow.tstart as usize - i * window_size as usize,
                rid, &max_ins, qbuf,
            );
        }

        // Drop all-gap insertion rows
        let retain_idx: Vec<usize> = (0..bases.rows)
            .filter(|&r| {
                let row = bases.row(r);
                !row.iter().filter(|&&b| b != b'.').all(|&b| b == b'*' || b == b'#')
            })
            .collect();
        let mut nb = Vec::with_capacity(retain_idx.len() * n_cols);
        let mut nq = Vec::with_capacity(retain_idx.len() * n_cols);
        for &r in &retain_idx {
            nb.extend_from_slice(bases.row(r));
            nq.extend_from_slice(quals.row(r));
        }
        let final_bases = Matrix2D { rows: retain_idx.len(), cols: n_cols, data: nb };
        let final_quals = Matrix2D { rows: retain_idx.len(), cols: n_cols, data: nq };
        let supported = get_supported(&final_bases);

        let dir = read_out_dir.as_ref();
        write_npy_u8_2d(dir.join(format!("{}.bases.npy", i)), final_bases.rows, final_bases.cols, &final_bases.data).unwrap();
        write_npy_u8_2d(dir.join(format!("{}.quals.npy", i)), final_quals.rows, final_quals.cols, &final_quals.data).unwrap();

        let mut supp_flat = Vec::with_capacity(supported.len() * 2);
        for sp in &supported {
            supp_flat.push(sp.pos);
            supp_flat.push(sp.ins as u16);
        }
        write_npy_u16_2d(dir.join(format!("{}.supported.npy", i)), supported.len(), 2, &supp_flat).unwrap();

        let mut qw = BufWriter::new(File::create(dir.join(format!("{}.qids.txt", i))).unwrap());
        for ow in &windows[i] {
            let qid = ow.overlap.return_other_id(rid);
            writeln!(qw, "{}", std::str::from_utf8(&reads[qid as usize].id).unwrap()).unwrap();
        }

        metas.push(WindowMeta {
            wid: i as u16,
            n_alns: n_kept,
            win_len,
            pileup_len: final_bases.rows,
            n_supported: supported.len(),
        });
    }

    let mut mw = BufWriter::new(File::create(read_out_dir.as_ref().join("windows.tsv")).unwrap());
    writeln!(mw, "wid\tn_alns\twin_len\tpileup_len\tn_supported").unwrap();
    for m in &metas {
        writeln!(mw, "{}\t{}\t{}\t{}\t{}", m.wid, m.n_alns, m.win_len, m.pileup_len, m.n_supported).unwrap();
    }
    metas
}
'''
    (SRC / "features.rs").write_text(features_code, encoding="utf-8")

    subprocess.run(
        ["cargo", "build", "--manifest-path", "/workspace/engine/Cargo.toml", "--release", "--offline"],
        check=True,
    )
    print("Stage 1 Rust engine patched and rebuilt.")


if __name__ == "__main__":
    apply_stage1_fixes()
