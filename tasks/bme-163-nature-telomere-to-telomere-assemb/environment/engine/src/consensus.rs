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

        let (mut pos, mut ins) = (-1i32, 0u8);
        for r in 0..window.rows {
            let row = &window.bases[r * window.cols..r * window.cols + n_cols_active];
            let t_tok = BASES_MAP[row[0] as usize];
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
                // Starter unweighted strand-collapsed majority vote with target tie-break
                let mut counts = [0u32; 5];
                for &b in row {
                    let tok = BASES_MAP[b as usize];
                    if tok < 10 {
                        counts[BASES_UPPER_COUNTER[tok as usize]] += 1;
                    }
                }

                let (mut i0, mut i1) = if counts[1] > counts[0] { (1, 0) } else { (0, 1) };
                for i in 2..5 {
                    if counts[i] > counts[i0] {
                        i1 = i0;
                        i0 = i;
                    } else if counts[i] > counts[i1] {
                        i1 = i;
                    }
                }
                let mc0 = (counts[i0], BASES_UPPER[i0]);
                let mc1 = (counts[i1], BASES_UPPER[i1]);
                let tbase = BASES_UPPER[t_tok as usize];

                let base = if mc0.0 < 2 || (mc0.0 == mc1.0 && (mc0.1 == tbase || mc1.1 == tbase)) {
                    tbase
                } else {
                    mc0.1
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
