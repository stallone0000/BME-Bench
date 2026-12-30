use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result, Write};
use std::path::Path;

fn make_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let parts: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape_str
    );
    let prefix_len = 10usize;
    let total = prefix_len + dict.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');

    let hdr_len = dict.len() as u16;
    let mut out = Vec::with_capacity(prefix_len + dict.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&hdr_len.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

pub fn write_npy_u8_2d<P: AsRef<Path>>(path: P, rows: usize, cols: usize, data: &[u8]) -> Result<()> {
    assert_eq!(data.len(), rows * cols);
    let mut w = BufWriter::new(File::create(path)?);
    let hdr = make_header("|u1", &[rows, cols]);
    w.write_all(&hdr)?;
    w.write_all(data)?;
    w.flush()
}

pub fn write_npy_u16_2d<P: AsRef<Path>>(path: P, rows: usize, cols: usize, data: &[u16]) -> Result<()> {
    assert_eq!(data.len(), rows * cols);
    let mut w = BufWriter::new(File::create(path)?);
    let hdr = make_header("<u2", &[rows, cols]);
    w.write_all(&hdr)?;
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&bytes)?;
    w.flush()
}

fn read_npy_header(reader: &mut impl Read) -> Result<(String, Vec<usize>)> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    assert_eq!(&magic[..6], b"\x93NUMPY", "Invalid NPY magic header.");
    let major = magic[6];
    let hdr_len: usize = if major == 1 {
        let mut lb = [0u8; 2];
        reader.read_exact(&mut lb)?;
        u16::from_le_bytes(lb) as usize
    } else if major == 2 || major == 3 {
        let mut lb = [0u8; 4];
        reader.read_exact(&mut lb)?;
        u32::from_le_bytes(lb) as usize
    } else {
        panic!("Unsupported NPY version {}", major);
    };

    let mut hdr_bytes = vec![0u8; hdr_len];
    reader.read_exact(&mut hdr_bytes)?;
    let hdr_str = std::str::from_utf8(&hdr_bytes).expect("Invalid UTF-8 in NPY header.");

    // Extract descr
    let d_idx = hdr_str.find("'descr'").expect("Missing descr in NPY header.");
    let after_d = &hdr_str[d_idx + 7..];
    let q1 = after_d.find('\'').unwrap();
    let after_q1 = &after_d[q1 + 1..];
    let q2 = after_q1.find('\'').unwrap();
    let descr = after_q1[..q2].to_string();

    // Extract shape
    let s_idx = hdr_str.find("'shape'").expect("Missing shape in NPY header.");
    let after_s = &hdr_str[s_idx + 7..];
    let p1 = after_s.find('(').unwrap();
    let p2 = after_s[p1 + 1..].find(')').unwrap();
    let shape_inner = &after_s[p1 + 1..p1 + 1 + p2];
    let mut shape = Vec::new();
    for tok in shape_inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            shape.push(t.parse::<usize>().expect("Invalid shape dim in NPY."));
        }
    }

    Ok((descr, shape))
}

pub fn read_npy_u8_2d<P: AsRef<Path>>(path: P) -> Result<(usize, usize, Vec<u8>)> {
    let mut r = BufReader::new(File::open(path)?);
    let (descr, shape) = read_npy_header(&mut r)?;
    assert_eq!(descr, "|u1", "Expected |u1 NPY dtype, got {}", descr);
    assert_eq!(shape.len(), 2, "Expected 2D array, got {:?}", shape);
    let n = shape[0] * shape[1];
    let mut data = vec![0u8; n];
    r.read_exact(&mut data)?;
    Ok((shape[0], shape[1], data))
}

pub fn read_npy_u16_2d<P: AsRef<Path>>(path: P) -> Result<(usize, usize, Vec<u16>)> {
    let mut r = BufReader::new(File::open(path)?);
    let (descr, shape) = read_npy_header(&mut r)?;
    assert_eq!(descr, "<u2", "Expected <u2 NPY dtype, got {}", descr);
    assert_eq!(shape.len(), 2, "Expected 2D array, got {:?}", shape);
    let n = shape[0] * shape[1];
    let mut raw = vec![0u8; n * 2];
    r.read_exact(&mut raw)?;
    let mut data = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        data.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok((shape[0], shape[1], data))
}

pub fn read_npy_f32_1d<P: AsRef<Path>>(path: P) -> Result<Vec<f32>> {
    let mut r = BufReader::new(File::open(path)?);
    let (descr, shape) = read_npy_header(&mut r)?;
    assert_eq!(descr, "<f4", "Expected <f4 NPY dtype, got {}", descr);
    assert_eq!(shape.len(), 1, "Expected 1D array, got {:?}", shape);
    let n = shape[0];
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut data = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(data)
}

pub fn read_npy_f32_2d<P: AsRef<Path>>(path: P) -> Result<(usize, usize, Vec<f32>)> {
    let mut r = BufReader::new(File::open(path)?);
    let (descr, shape) = read_npy_header(&mut r)?;
    assert_eq!(descr, "<f4", "Expected <f4 NPY dtype, got {}", descr);
    assert_eq!(shape.len(), 2, "Expected 2D array, got {:?}", shape);
    let n = shape[0] * shape[1];
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut data = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((shape[0], shape[1], data))
}
