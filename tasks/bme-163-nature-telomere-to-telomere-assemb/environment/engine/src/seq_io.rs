use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::RangeBounds;
use std::path::Path;
use std::collections::HashSet;

const BASE_ENCODING: [u64; 256] = {
    let mut t = [255u64; 256];
    t[b'A' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b'a' as usize] = 0;
    t[b'c' as usize] = 1;
    t[b'g' as usize] = 2;
    t[b't' as usize] = 3;
    t
};

const BASE_DECODING: [u8; 4] = [b'A', b'C', b'G', b'T'];

pub struct SeqRecord {
    pub id: Vec<u8>,
    pub description: Option<Vec<u8>>,
    pub seq: PackedSeq,
    pub qual: Vec<u8>,
}

impl SeqRecord {
    pub fn new(id: Vec<u8>, description: Option<Vec<u8>>, seq: PackedSeq, qual: Vec<u8>) -> Self {
        SeqRecord {
            id,
            description,
            seq,
            qual,
        }
    }
}

#[derive(PartialEq, Debug)]
pub struct PackedSeq {
    data: Vec<u64>,
    length: usize,
}

impl PackedSeq {
    pub fn new(data: Vec<u64>, length: usize) -> Self {
        PackedSeq { data, length }
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn get_sequence(&self, buffer: &mut [u8]) {
        decode(&self.data, self.length, .., false, buffer)
    }

    pub fn get_subseq<R: RangeBounds<usize>>(&self, range: R, buffer: &mut [u8]) {
        decode(&self.data, self.length, range, false, buffer)
    }

    pub fn get_rc_subseq<R: RangeBounds<usize>>(&self, range: R, buffer: &mut [u8]) {
        decode(&self.data, self.length, range, true, buffer)
    }
}

impl From<&[u8]> for PackedSeq {
    fn from(value: &[u8]) -> Self {
        let (data, length) =
            encode(value).unwrap_or_else(|i| panic!("Invalid base at position {i}."));
        PackedSeq::new(data, length)
    }
}

pub fn encode(sequence: &[u8]) -> Result<(Vec<u64>, usize), usize> {
    let mut data = Vec::with_capacity((sequence.len() + 31) / 32);
    let mut block = 0u64;
    let mut acc = 0u64;

    for (i, b) in sequence.iter().enumerate() {
        let c = BASE_ENCODING[*b as usize];
        acc |= c;
        block |= c << ((i << 1) & 63);
        if (i + 1) & 31 == 0 || i == sequence.len() - 1 {
            data.push(block);
            block = 0;
        }
    }

    if acc > 3 {
        return Err(sequence
            .iter()
            .position(|b| BASE_ENCODING[*b as usize] > 3)
            .unwrap());
    }

    Ok((data, sequence.len()))
}

pub fn decode<R: RangeBounds<usize>>(
    sequence: &[u64],
    length: usize,
    range: R,
    is_reversed: bool,
    buffer: &mut [u8],
) {
    let start = match range.start_bound() {
        std::ops::Bound::Unbounded => 0,
        std::ops::Bound::Included(s) => *s,
        std::ops::Bound::Excluded(s) => *s + 1,
    };

    let end = match range.end_bound() {
        std::ops::Bound::Unbounded => length,
        std::ops::Bound::Included(e) => *e + 1,
        std::ops::Bound::Excluded(e) => *e,
    };

    assert!(end <= length, "Out of bounds for 2-bit sequence decoding.");
    if start >= end {
        return;
    }

    let out = &mut buffer[..end - start];
    let mut idx = 0;
    if !is_reversed {
        let mut pos = start;
        while pos < end {
            let n = (32 - (pos & 31)).min(end - pos);
            let mut word = sequence[pos >> 5] >> ((pos & 31) << 1);
            for b in &mut out[idx..idx + n] {
                *b = BASE_DECODING[(word & 3) as usize];
                word >>= 2;
            }
            idx += n;
            pos += n;
        }
    } else {
        let mut pos = end;
        while pos > start {
            let last = pos - 1;
            let n = ((last & 31) + 1).min(pos - start);
            let mut word = sequence[last >> 5] << ((31 - (last & 31)) << 1);
            for b in &mut out[idx..idx + n] {
                *b = BASE_DECODING[((word >> 62) ^ 3) as usize];
                word <<= 2;
            }
            idx += n;
            pos -= n;
        }
    }
}

pub fn bytes_to_u32(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0u32, |acc, &d| {
        if d.is_ascii_digit() {
            acc * 10 + (d - b'0') as u32
        } else {
            panic!("Character is not a valid digit");
        }
    })
}

fn trim_eol(buf: &mut Vec<u8>) {
    while buf.last().copied() == Some(b'\n') || buf.last().copied() == Some(b'\r') {
        buf.pop();
    }
}

pub fn get_reads<P: AsRef<Path>>(
    path: P,
    min_length: u32,
    core: &Option<HashSet<String>>,
    neighbour: &Option<HashSet<String>>,
) -> Vec<SeqRecord> {
    let file = File::open(&path).expect("Cannot open FASTQ reads file.");
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut reads = Vec::new();
    let mut header = Vec::new();
    let mut seq_buf = Vec::new();
    let mut plus_buf = Vec::new();
    let mut qual_buf = Vec::new();

    loop {
        header.clear();
        let n = reader.read_until(b'\n', &mut header).unwrap();
        if n == 0 {
            break;
        }
        trim_eol(&mut header);
        if header.is_empty() {
            continue;
        }
        assert_eq!(header[0], b'@', "Expected FASTQ header starting with '@'.");

        seq_buf.clear();
        let sn = reader.read_until(b'\n', &mut seq_buf).unwrap();
        assert!(sn > 0, "Truncated FASTQ record (missing sequence).");
        trim_eol(&mut seq_buf);

        plus_buf.clear();
        let pn = reader.read_until(b'\n', &mut plus_buf).unwrap();
        assert!(pn > 0, "Truncated FASTQ record (missing '+' line).");

        qual_buf.clear();
        let qn = reader.read_until(b'\n', &mut qual_buf).unwrap();
        assert!(qn > 0, "Truncated FASTQ record (missing quality line).");
        trim_eol(&mut qual_buf);

        assert_eq!(
            seq_buf.len(),
            qual_buf.len(),
            "Sequence and quality lengths differ."
        );
        if seq_buf.len() < min_length as usize {
            continue;
        }

        let line = &header[1..];
        let mut split = line.splitn(2, |c| *c == b' ' || *c == b'\t');
        let id = split.next().expect("Invalid read id.").to_owned();
        let description = split.next().map(|d| d.to_owned());

        if let (Some(core_set), Some(neigh_set)) = (core, neighbour) {
            let id_str = std::str::from_utf8(&id).unwrap();
            if !core_set.contains(id_str) && !neigh_set.contains(id_str) {
                continue;
            }
        }

        let (data, length) = encode(&seq_buf).unwrap_or_else(|pos| {
            eprintln!(
                "Invalid base '{}' at position {} in read {}.",
                seq_buf[pos].escape_ascii(),
                pos,
                String::from_utf8_lossy(&id)
            );
            std::process::exit(1);
        });
        reads.push(SeqRecord::new(
            id,
            description,
            PackedSeq::new(data, length),
            qual_buf.clone(),
        ));
    }

    reads
}
