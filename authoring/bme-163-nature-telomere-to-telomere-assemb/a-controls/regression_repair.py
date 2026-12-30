"""Small private metamorphic checks. Run inside the solved image."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import torch
from gpu_infer import infer


def check_pair_order(root):
    # Both reads are core. Missing tags must not reserve either directed pair.
    seq = "".join(np.random.default_rng(941).choice(list("ACGT"), 8192))
    ids = ("A", "B", "C")
    reads = root / "reads.fastq"
    reads.write_text("".join(f"@{rid}\n{seq}\n+\n{'I' * len(seq)}\n" for rid in ids))
    def pair(q, t, cigar):
        row = f"{q}\t8192\t0\t8192\t+\t{t}\t8192\t0\t8192\t8100\t8192\t60"
        return row + (f"\tcg:Z:{cigar}" if cigar else "") + "\n"
    lines = [pair("A", "B", "8192M"), pair("B", "A", "100M40D100M40I7952M")]
    for first in (0, 1):
        paf = root / "reads.paf"
        paf.write_text(pair("B", "A", "") + lines[first] + lines[1-first] +
                       pair("C", "A", "8192M") + pair("B", "C", "8192M"))
        feat = root / str(first)
        subprocess.run(["engine/target/release/longread_ec", "extract", "--reads", reads,
                        "--paf", paf, "--out-dir", feat], check=True)
        for rid in ids[:2]:
            rows = (feat / "reads" / rid / "windows.tsv").read_text().splitlines()[1:]
            assert [int(row.split()[1]) for row in rows] == [2-first, 2], rows
    print("PASS first tagged pair in either direction, two core endpoints")


def check_fragments(root):
    device = torch.device("cuda:0")
    lut = torch.from_numpy(infer.BASE_LUT).to(device)
    # An invalid singleton and missing windows break the query linkage.
    runs = [[0], [2, 3], [6]]
    windows = [dict(wid=i, n_alns=n) for i,n in enumerate([19,1,19,19,0,0,19])]
    for run in runs:
        for i in run:
            b = np.full((48, 20), ord("A"), np.uint8)
            b[:, 10:] = ord("C")
            b[:, 0] = ord("C" if i == 0 else "A")
            b[:, 1::2] += 32
            np.save(root / f"{i}.bases.npy", b)
            np.save(root / f"{i}.quals.npy", np.full_like(b, 56))
            np.save(root / f"{i}.supported.npy", np.array([[j,0] for j in range(48)], np.uint16))
            (root / f"{i}.qids.txt").write_text("".join(f"{run[0]}_q{q}\n" for q in range(19)))
    with torch.no_grad():
        together = root / "combined"
        assert infer.infer_single_read_gpu(root,together,windows,lut,device) == (4,192)
        assert len(list(together.glob("*.npy"))) == 12
        for run in runs:
            alone = root / f"run{run[0]}"
            infer.infer_single_read_gpu(root,alone,[windows[i] for i in run],lut,device)
            for f in alone.glob("*.npy"):
                assert f.read_bytes() == (together / f.name).read_bytes()
    print("PASS all 12 CUDA prediction arrays identical across joint and isolated fragment calls")


def check_outliers():
    # Three blocks of biallelic sites distinguish four real copies.
    codes = torch.tensor([[0,0,0], [0,1,1], [1,0,1], [1,1,0]], device="cuda:0")
    reads = torch.repeat_interleave(codes, torch.tensor([21,14,10,9], device=codes.device), dim=0)
    X = torch.cat([codes[:1], reads, torch.full_like(codes[:1], 3)]).T.repeat(20,1)
    s = infer.medoid_views_gpu(X, torch.arange(60,device=X.device)//20, torch.ones(60,device=X.device), 3, 4)
    labels = s[0, [1,22,36,46]].argmax(1)
    assert labels.unique().numel() == 4
    print("PASS four supported copies retained in the presence of an isolated distant read")


with TemporaryDirectory() as temp:
    check_pair_order(Path(temp))
    check_fragments(Path(temp))
    check_outliers()
