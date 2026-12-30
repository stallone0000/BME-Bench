use std::collections::HashMap;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::aligners::{CigarIter, CigarOp};
use crate::npy_io::{write_npy_u16_2d, write_npy_u8_2d};
use crate::overlaps::{Alignment, Strand};
use crate::seq_io::SeqRecord;
use crate::windowing::{extract_windows, OverlapWindow};

pub(crate) const TOP_K_SORT: usize = 30;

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
    ovlps_cigar_map: &HashMap<u32, &Vec<u8>>,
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
    ovlps_cigar_map: &HashMap<u32, &Vec<u8>>,
    tid: u32,
    reads: &[SeqRecord],
    max_ins: &[u16],
    tstart: usize,
    window_length: usize,
    tbuffer: &[u8],
    qbuffer: &mut [u8],
) -> (Matrix2D, Matrix2D) {
    let length = max_ins.iter().map(|v| *v as usize).sum::<usize>() + max_ins.len();
    let n_cols = 1 + overlaps.len().max(TOP_K_SORT);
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

fn overlap_window_filter(cigar: &[u8]) -> bool {
    // Starter filter: checks unsliced cigar ops against threshold 50.
    let long_indel = CigarIter::new(cigar).any(|(op, _)| match op {
        CigarOp::Insertion(l) | CigarOp::Deletion(l) if l > 50 => true,
        _ => false,
    });
    !long_indel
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
    let thresh = (bases.cols as f64 * 0.1) as usize;

    for r in 0..bases.rows {
        let row = bases.row(r);
        if row[0] == b'*' {
            ins = ins.saturating_add(1);
        } else {
            tpos += 1;
            ins = 0;
        }

        let mut counter = [0usize; 5];
        for &b in row {
            if b == b'.' {
                continue;
            }
            let cls = BASE_CLASS[b as usize] as usize;
            if cls < 5 {
                counter[cls] += 1;
            }
        }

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
    _max_overlaps: usize,
    (tbuf, qbuf): (&mut [u8], &mut [u8]),
    read_out_dir: P,
) -> Vec<WindowMeta> {
    let read = &reads[rid as usize];
    read.seq.get_sequence(tbuf);

    let n_windows = (read.seq.len() + window_size as usize - 1) / window_size as usize;
    let mut windows = vec![Vec::new(); n_windows];
    let mut ovlps_cigar_map: HashMap<u32, &Vec<u8>> = HashMap::new();

    for alignment in overlaps.iter() {
        let qid = alignment.overlap.return_other_id(rid);
        let (tshift, qshift) = (0u32, 0u32);
        let is_target = alignment.overlap.tid == rid;
        extract_windows(
            &mut windows,
            &alignment.overlap,
            &alignment.cigar,
            tshift,
            qshift,
            is_target,
            window_size,
        );
        ovlps_cigar_map.insert(qid, &alignment.cigar);
    }

    let mut all_features = Vec::with_capacity(n_windows);

    for i in 0..n_windows {
        let win_len = if i == n_windows - 1 {
            read.seq.len() - i * window_size as usize
        } else {
            window_size as usize
        };

        windows[i].retain(|ow| {
            let qid = ow.overlap.return_other_id(rid);
            let cigar = ovlps_cigar_map.get(&qid).unwrap();
            overlap_window_filter(&cigar[ow.cigar_start_idx..ow.cigar_end_idx])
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
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        let sorted_win: Vec<OverlapWindow> = order.into_iter().map(|idx| windows[i][idx].clone()).collect();
        windows[i] = sorted_win;

        let max_ins = get_max_ins_for_window(
            &windows[i],
            &ovlps_cigar_map,
            rid,
            i * window_size as usize,
            win_len,
        );

        let (bases, quals) = get_features_for_window(
            &windows[i],
            &ovlps_cigar_map,
            rid,
            reads,
            &max_ins,
            i * window_size as usize,
            win_len,
            tbuf,
            qbuf,
        );

        let qids: Vec<&str> = windows[i]
            .iter()
            .map(|ow| {
                std::str::from_utf8(&reads[ow.overlap.return_other_id(rid) as usize].id).unwrap()
            })
            .collect();

        let supported = get_supported(&bases);
        all_features.push((i as u16, win_len, bases, quals, supported, qids));
    }

    // Two-pass target agreement ranking (starter heuristic)
    let mut ratios: HashMap<&str, (f64, f64)> = HashMap::new();
    for (_wid, _win_len, bases, _quals, supported, qids) in all_features.iter() {
        let pos_to_idx: Vec<usize> = (0..bases.rows)
            .filter(|&r| bases.get(r, 0) != b'*')
            .collect();
        let mut indices: Vec<usize> = supported
            .iter()
            .map(|s| pos_to_idx[s.pos as usize] + s.ins as usize)
            .collect();
        indices.sort_unstable();
        indices.dedup();

        for (&qid, col_idx) in qids.iter().zip(1usize..) {
            for &pos in indices.iter() {
                let t = (bases.get(pos, 0) as char).to_ascii_uppercase();
                let q = (bases.get(pos, col_idx) as char).to_ascii_uppercase();
                if t == '*' {
                    continue;
                }
                let entry = ratios.entry(qid).or_insert((0.0, 0.0));
                if q == t {
                    entry.0 += 1.0;
                } else {
                    entry.1 += 1.0;
                }
            }
        }
    }

    create_dir_all(&read_out_dir).expect("Cannot create read output directory.");
    let mut metas = Vec::with_capacity(n_windows);

    for (wid, win_len, bases, quals, _old_supp, qids) in all_features {
        let mut iden = vec![f64::MAX];
        for &qry_rid in qids.iter() {
            let s = ratios
                .get(qry_rid)
                .map_or(0.0, |&(n, d)| n / (n + d) * (n + d + 1.0).ln());
            iden.push(s);
        }

        let mut sr: Vec<usize> = (0..iden.len()).collect();
        sr.sort_by(|&a, &b| iden[b].total_cmp(&iden[a]).then_with(|| a.cmp(&b)));

        let n_kept = qids.len().min(TOP_K_SORT);
        let src_cols: Vec<usize> = sr
            .iter()
            .take(TOP_K_SORT + 1)
            .copied()
            .chain(sr.len()..TOP_K_SORT + 1)
            .collect();

        let retain_idx: Vec<usize> = (0..bases.rows)
            .filter(|&r| {
                let row = bases.row(r);
                let all_gap = src_cols
                    .iter()
                    .map(|&c| row[c])
                    .filter(|&b| b != b'.')
                    .all(|b| b == b'*' || b == b'#');
                !all_gap
            })
            .collect();

        let mut new_bases_vec = Vec::with_capacity(retain_idx.len() * (TOP_K_SORT + 1));
        let mut new_quals_vec = Vec::with_capacity(retain_idx.len() * (TOP_K_SORT + 1));
        for &r in retain_idx.iter() {
            let brow = bases.row(r);
            let qrow = quals.row(r);
            for &c in src_cols.iter() {
                new_bases_vec.push(brow[c]);
                new_quals_vec.push(qrow[c]);
            }
        }

        let new_bases = Matrix2D {
            rows: retain_idx.len(),
            cols: TOP_K_SORT + 1,
            data: new_bases_vec,
        };
        let new_quals = Matrix2D {
            rows: retain_idx.len(),
            cols: TOP_K_SORT + 1,
            data: new_quals_vec,
        };

        let supported = get_supported(&new_bases);
        let kept_qids: Vec<&str> = sr.iter().skip(1).take(n_kept).map(|&idx| qids[idx - 1]).collect();

        if n_kept >= 2 {
            let dir = read_out_dir.as_ref();
            write_npy_u8_2d(
                dir.join(format!("{}.bases.npy", wid)),
                new_bases.rows,
                new_bases.cols,
                &new_bases.data,
            )
            .unwrap();
            write_npy_u8_2d(
                dir.join(format!("{}.quals.npy", wid)),
                new_quals.rows,
                new_quals.cols,
                &new_quals.data,
            )
            .unwrap();

            let mut supp_flat = Vec::with_capacity(supported.len() * 2);
            for sp in &supported {
                supp_flat.push(sp.pos);
                supp_flat.push(sp.ins as u16);
            }
            write_npy_u16_2d(
                dir.join(format!("{}.supported.npy", wid)),
                supported.len(),
                2,
                &supp_flat,
            )
            .unwrap();

            let mut qw = BufWriter::new(File::create(dir.join(format!("{}.qids.txt", wid))).unwrap());
            for qid in &kept_qids {
                writeln!(qw, "{}", qid).unwrap();
            }
        }

        metas.push(WindowMeta {
            wid,
            n_alns: n_kept,
            win_len,
            pileup_len: new_bases.rows,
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
