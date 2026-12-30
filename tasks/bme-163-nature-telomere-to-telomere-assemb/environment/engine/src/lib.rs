pub mod aligners;
pub mod consensus;
pub mod features;
pub mod npy_io;
pub mod overlaps;
pub mod seq_io;
pub mod windowing;

use std::collections::{HashMap, HashSet};
use std::fs::{create_dir_all, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::consensus::run_consensus_pipeline;
use crate::features::extract_features_for_read;
use crate::overlaps::parse_paf_file;
use crate::seq_io::get_reads;

pub fn read_cluster(cluster_path: Option<&str>) -> (Option<HashSet<String>>, Option<HashSet<String>>) {
    let Some(path) = cluster_path else {
        return (None, None);
    };
    if path.is_empty() {
        return (None, None);
    }
    let file = File::open(path).expect("Failed to open cluster file.");
    let reader = BufReader::new(file);
    let mut core = HashSet::new();
    let mut neighbour = HashSet::new();
    for line in reader.lines() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed.split('\t').collect();
        match fields[0] {
            "0" => {
                core.insert(fields[1].to_owned());
            }
            "1" => {
                neighbour.insert(fields[1].to_owned());
            }
            _ => panic!("Invalid cluster role: {}", fields[0]),
        }
    }
    (Some(core), Some(neighbour))
}

pub fn extract_all<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
    reads_path: P1,
    paf_path: P2,
    out_dir: P3,
    cluster_path: Option<&str>,
    window_size: u32,
    max_overlaps: usize,
) {
    let (core, neighbour) = read_cluster(cluster_path);
    let reads = get_reads(&reads_path, window_size, &core, &neighbour);
    if reads.is_empty() {
        create_dir_all(&out_dir).unwrap();
        let mut mw = BufWriter::new(File::create(out_dir.as_ref().join("manifest.tsv")).unwrap());
        writeln!(mw, "read_id\trid\tread_len\tn_windows\twindow_size").unwrap();
        return;
    }

    let name_to_id: HashMap<&[u8], u32> = reads
        .iter()
        .enumerate()
        .map(|(i, r)| (&r.id[..], i as u32))
        .collect();

    let alns_by_tid = parse_paf_file(&paf_path, &name_to_id, &core);

    let max_len = reads.iter().map(|r| r.seq.len()).max().unwrap_or(1);
    let mut tbuf = vec![0u8; max_len];
    let mut qbuf = vec![0u8; max_len];

    create_dir_all(out_dir.as_ref().join("reads")).unwrap();
    let mut manifest = BufWriter::new(File::create(out_dir.as_ref().join("manifest.tsv")).unwrap());
    writeln!(manifest, "read_id\trid\tread_len\tn_windows\twindow_size").unwrap();

    for (rid, rec) in reads.iter().enumerate() {
        let rid_u32 = rid as u32;
        let read_id_str = std::str::from_utf8(&rec.id).unwrap();
        if let Some(ref core_set) = core {
            if !core_set.contains(read_id_str) {
                continue;
            }
        }

        let empty_alns = Vec::new();
        let overlaps = alns_by_tid.get(&rid_u32).unwrap_or(&empty_alns);
        let rdir = out_dir.as_ref().join("reads").join(read_id_str);
        let metas = extract_features_for_read(
            rid_u32,
            &reads,
            overlaps,
            window_size,
            max_overlaps,
            (&mut tbuf, &mut qbuf),
            &rdir,
        );

        writeln!(
            manifest,
            "{}\t{}\t{}\t{}\t{}",
            read_id_str,
            rid_u32,
            rec.seq.len(),
            metas.len(),
            window_size
        )
        .unwrap();
    }
    manifest.flush().unwrap();
}

pub fn run_consensus<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>, P4: AsRef<Path>, P5: AsRef<Path>>(
    reads_path: P1,
    feat_dir: P2,
    pred_dir: P3,
    out_fasta: P4,
    out_info: P5,
    window_size: u32,
) {
    let reads = get_reads(&reads_path, window_size, &None, &None);
    run_consensus_pipeline(&reads, feat_dir, pred_dir, out_fasta, out_info);
}
