use crate::{
    aligners::{CigarIter, CigarOp},
    overlaps::Overlap,
};

#[derive(Clone, Debug)]
pub struct OverlapWindow<'a> {
    pub overlap: &'a Overlap,
    pub tstart: u32,
    pub qstart: u32,
    pub qend: u32,
    pub cigar_start_idx: usize,
    pub cigar_start_offset: u32,
    pub cigar_end_idx: usize,
    pub cigar_end_offset: u32,
}

impl<'a> OverlapWindow<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        overlap: &'a Overlap,
        tstart: u32,
        qstart: u32,
        qend: u32,
        cigar_start_idx: usize,
        cigar_start_offset: u32,
        cigar_end_idx: usize,
        cigar_end_offset: u32,
    ) -> Self {
        OverlapWindow {
            overlap,
            tstart,
            qstart,
            qend,
            cigar_start_idx,
            cigar_start_offset,
            cigar_end_idx,
            cigar_end_offset,
        }
    }
}

type Windows<'a> = Vec<Vec<OverlapWindow<'a>>>;

pub(crate) fn extract_windows<'a>(
    windows: &mut Windows<'a>,
    overlap: &'a Overlap,
    cigar: &[u8],
    tshift: u32,
    qshift: u32,
    is_target: bool,
    window_size: u32,
) {
    if (is_target && (overlap.tend - overlap.tstart) < window_size)
        || (!is_target && (overlap.qend - overlap.qstart) < window_size)
    {
        return;
    }

    let zeroth_window_thresh = (0.1 * window_size as f32) as u32;
    let nth_window_thresh = if is_target {
        overlap.tlen - zeroth_window_thresh
    } else {
        overlap.qlen - zeroth_window_thresh
    };

    let (first_window, last_window, tstart, mut tpos) = if is_target {
        let fw = if overlap.tstart < zeroth_window_thresh {
            0
        } else {
            (overlap.tstart + window_size - 1) / window_size
        };
        let lw = if overlap.tend > nth_window_thresh {
            (overlap.tend - 1) / window_size + 1
        } else {
            overlap.tend / window_size
        };
        (fw, lw, overlap.tstart, overlap.tstart)
    } else {
        let fw = if overlap.qstart < zeroth_window_thresh {
            0
        } else {
            (overlap.qstart + window_size - 1) / window_size
        };
        let lw = if overlap.qend > nth_window_thresh {
            (overlap.qend - 1) / window_size + 1
        } else {
            overlap.qend / window_size
        };
        (fw, lw, overlap.qstart, overlap.qstart)
    };

    if last_window <= first_window {
        return;
    }

    let mut qpos = 0u32;
    let mut t_window_start = None;
    let mut q_window_start = None;
    let mut cigar_start_idx = None;
    let mut cigar_start_offset = None;

    // Shift target or query due to cigar fixing
    tpos += tshift;
    qpos += qshift;

    // Start of the window OR beginning of the target
    if tpos % window_size == 0 || tstart < zeroth_window_thresh {
        t_window_start = Some(tpos);
        q_window_start = Some(qpos);
        cigar_start_idx = Some(0);
        cigar_start_offset = Some(0);
    }

    let mut cigar_iter = CigarIter::new(cigar).peekable();
    while let Some((op, range)) = cigar_iter.next() {
        let (tnew, qnew) = match op {
            CigarOp::Match(l) | CigarOp::Mismatch(l) => (tpos + l, qpos + l),
            CigarOp::Deletion(l) => (tpos + l, qpos),
            CigarOp::Insertion(l) => {
                qpos += l;
                continue;
            }
        };

        let current_w = tpos / window_size;
        let new_w = tnew / window_size;
        let diff_w = new_w - current_w;

        if diff_w == 0 {
            tpos = tnew;
            qpos = qnew;
            continue;
        }

        for i in 1..diff_w {
            let offset = (current_w + i) * window_size - tpos;

            let q_start_new = if matches!(op, CigarOp::Match(_) | CigarOp::Mismatch(_)) {
                qpos + offset
            } else {
                qpos
            };

            if cigar_start_idx.is_some() {
                windows[(current_w + i) as usize - 1].push(OverlapWindow::new(
                    overlap,
                    t_window_start.unwrap(),
                    q_window_start.unwrap(),
                    q_start_new,
                    cigar_start_idx.unwrap(),
                    cigar_start_offset.unwrap(),
                    range.end,
                    offset,
                ));

                t_window_start.replace(tpos + offset);
                q_window_start.replace(q_start_new);
                cigar_start_idx.replace(range.start);
                cigar_start_offset.replace(offset);
            } else {
                t_window_start = Some(tpos + offset);
                q_window_start = Some(q_start_new);
                cigar_start_idx = Some(range.start);
                cigar_start_offset = Some(offset);
            }
        }

        let offset = new_w * window_size - tpos;

        let mut qend = if matches!(op, CigarOp::Match(_) | CigarOp::Mismatch(_)) {
            qpos + offset
        } else {
            qpos
        };

        let cigar_end_idx;
        let cigar_end_offset;
        let next_cigar_start_idx;
        let next_cigar_start_offset;
        if tnew == new_w * window_size {
            if let Some((CigarOp::Insertion(l), range_next)) = cigar_iter.peek() {
                qend += *l;
                cigar_end_idx = range_next.end;
                cigar_end_offset = *l;
            } else {
                cigar_end_idx = range.end;
                cigar_end_offset = op.get_length();
            }

            next_cigar_start_idx = cigar_end_idx;
            next_cigar_start_offset = 0;
        } else {
            cigar_end_idx = range.end;
            cigar_end_offset = offset;

            next_cigar_start_idx = range.start;
            next_cigar_start_offset = cigar_end_offset;
        }

        if cigar_start_idx.is_some() {
            windows[new_w as usize - 1].push(OverlapWindow::new(
                overlap,
                t_window_start.unwrap(),
                q_window_start.unwrap(),
                qend,
                cigar_start_idx.unwrap(),
                cigar_start_offset.unwrap(),
                cigar_end_idx,
                cigar_end_offset,
            ));

            t_window_start.replace(tpos + offset);
            q_window_start.replace(qend);
            cigar_start_idx.replace(next_cigar_start_idx);
            cigar_start_offset.replace(next_cigar_start_offset);
        } else {
            t_window_start = Some(tpos + offset);
            q_window_start = Some(qend);
            cigar_start_idx = Some(next_cigar_start_idx);
            cigar_start_offset = Some(next_cigar_start_offset);
        }

        tpos = tnew;
        qpos = qnew;
    }

    if tpos > nth_window_thresh && tpos % window_size != 0 {
        if let (Some(tws), Some(qws), Some(csi), Some(cso)) = (
            t_window_start,
            q_window_start,
            cigar_start_idx,
            cigar_start_offset,
        ) {
            if csi < cigar.len() {
                windows[last_window as usize - 1].push(OverlapWindow::new(
                    overlap,
                    tws,
                    qws,
                    qpos,
                    csi,
                    cso,
                    cigar.len(),
                    get_last_cigar_op(cigar).get_length(),
                ));
            }
        }
    }
}

fn get_last_cigar_op(cigar: &[u8]) -> CigarOp {
    let op = cigar[cigar.len() - 1];

    let len = cigar[..cigar.len() - 1]
        .iter()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .enumerate()
        .fold(0u32, |len, (i, c)| {
            len + (c - b'0') as u32 * 10u32.pow(i as u32)
        });

    match op {
        b'M' => CigarOp::Match(len),
        b'I' => CigarOp::Insertion(len),
        b'D' => CigarOp::Deletion(len),
        _ => panic!("Invalid cigar op"),
    }
}
