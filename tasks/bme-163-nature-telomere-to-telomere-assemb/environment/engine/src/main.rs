use std::env;
use std::process;

use longread_ec::{extract_all, run_consensus};

fn usage() -> ! {
    eprintln!(
        "Usage:\n  \
         longread_ec extract --reads <FASTQ> --paf <PAF> --out-dir <DIR> [--window-size 4096] [--max-overlaps 96] [--cluster <TSV>]\n  \
         longread_ec consensus --reads <FASTQ> --feat-dir <DIR> --pred-dir <DIR> --out-fasta <FASTA> --out-info <TSV> [--window-size 4096]"
    );
    process::exit(2);
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> String {
    *idx += 1;
    if *idx >= args.len() {
        eprintln!("Missing value for {}", flag);
        usage();
    }
    args[*idx].clone()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }

    match args[1].as_str() {
        "extract" => {
            let mut reads = String::new();
            let mut paf = String::new();
            let mut out_dir = String::new();
            let mut cluster: Option<String> = None;
            let mut window_size: u32 = 4096;
            let mut max_overlaps: usize = 96;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--reads" => reads = next_arg(&args, &mut i, "--reads"),
                    "--paf" => paf = next_arg(&args, &mut i, "--paf"),
                    "--out-dir" => out_dir = next_arg(&args, &mut i, "--out-dir"),
                    "--cluster" => cluster = Some(next_arg(&args, &mut i, "--cluster")),
                    "--window-size" => {
                        window_size = next_arg(&args, &mut i, "--window-size").parse().unwrap()
                    }
                    "--max-overlaps" => {
                        max_overlaps = next_arg(&args, &mut i, "--max-overlaps").parse().unwrap()
                    }
                    other => {
                        eprintln!("Unknown flag for extract: {}", other);
                        usage();
                    }
                }
                i += 1;
            }
            if reads.is_empty() || paf.is_empty() || out_dir.is_empty() {
                usage();
            }
            extract_all(
                &reads,
                &paf,
                &out_dir,
                cluster.as_deref(),
                window_size,
                max_overlaps,
            );
        }
        "consensus" => {
            let mut reads = String::new();
            let mut feat_dir = String::new();
            let mut pred_dir = String::new();
            let mut out_fasta = String::new();
            let mut out_info = String::new();
            let mut window_size: u32 = 4096;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--reads" => reads = next_arg(&args, &mut i, "--reads"),
                    "--feat-dir" => feat_dir = next_arg(&args, &mut i, "--feat-dir"),
                    "--pred-dir" => pred_dir = next_arg(&args, &mut i, "--pred-dir"),
                    "--out-fasta" => out_fasta = next_arg(&args, &mut i, "--out-fasta"),
                    "--out-info" => out_info = next_arg(&args, &mut i, "--out-info"),
                    "--window-size" => {
                        window_size = next_arg(&args, &mut i, "--window-size").parse().unwrap()
                    }
                    other => {
                        eprintln!("Unknown flag for consensus: {}", other);
                        usage();
                    }
                }
                i += 1;
            }
            if reads.is_empty()
                || feat_dir.is_empty()
                || pred_dir.is_empty()
                || out_fasta.is_empty()
                || out_info.is_empty()
            {
                usage();
            }
            run_consensus(&reads, &feat_dir, &pred_dir, &out_fasta, &out_info, window_size);
        }
        other => {
            eprintln!("Unknown subcommand: {}", other);
            usage();
        }
    }
}
