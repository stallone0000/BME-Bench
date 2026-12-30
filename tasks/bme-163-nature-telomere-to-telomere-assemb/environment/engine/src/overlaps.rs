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

fn rfind_tab(s: &[u8]) -> Option<usize> {
    s.iter().rposition(|&c| c == b'\t')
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
    let mut processed: HashSet<(u32, u32)> = HashSet::new();
    let mut last_qname: Vec<u8> = Vec::new();
    let mut last_qid = None;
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
        let mut data = line.split(|&c| c == b'\t');

        let qname = data.next().unwrap();
        if qname != &last_qname[..] {
            last_qid = name_to_id.get(qname).copied();
            last_qname.clear();
            last_qname.extend_from_slice(qname);
        }
        let qid = match last_qid {
            Some(qid) => qid,
            None => {
                buffer.clear();
                continue;
            }
        };
        let qlen = bytes_to_u32(data.next().unwrap());
        let qstart = bytes_to_u32(data.next().unwrap());
        let qend = bytes_to_u32(data.next().unwrap());

        let strand = match data.next().unwrap()[0] {
            b'+' => Strand::Forward,
            b'-' => Strand::Reverse,
            _ => panic!("Invalid strand character."),
        };
        let tstr = data.next().unwrap();
        if let Some(core_set) = core {
            if !core_set.contains(std::str::from_utf8(tstr).unwrap()) {
                buffer.clear();
                continue;
            }
        }
        let tid = match name_to_id.get(tstr) {
            Some(tid) => *tid,
            None => {
                buffer.clear();
                continue;
            }
        };

        let tlen = bytes_to_u32(data.next().unwrap());
        let tstart = bytes_to_u32(data.next().unwrap());
        let tend = bytes_to_u32(data.next().unwrap());

        // Require at least 10 columns; extract CIGAR from the last tab-delimited tag (cg:Z:...)
        data.next().unwrap();
        let last_tab = rfind_tab(line).unwrap();
        let tag = &line[last_tab + 1..];
        if !tag.starts_with(b"cg:Z:") {
            buffer.clear();
            continue;
        }
        let cigar = &tag[5..];

        if tid == qid {
            buffer.clear();
            continue;
        }

        if !processed.insert((qid, tid)) {
            buffer.clear();
            continue;
        }

        let overlap = Overlap::new(qid, qlen, qstart, qend, strand, tid, tlen, tstart, tend);
        let alignment = Alignment::new(overlap, cigar.to_owned());
        tid_to_alns.entry(tid).or_default().push(alignment);

        buffer.clear();
    }

    tid_to_alns
}
