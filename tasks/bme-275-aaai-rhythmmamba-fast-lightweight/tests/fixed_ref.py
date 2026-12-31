"""Immutable reference implementations of the fixed pipeline stages."""
import hashlib
import numpy as np

MARKER = b"# --- editable extension ---\n"
STEM_PREFIX_LEN = 1924
STEM_PREFIX_SHA256 = "f7a8ba8494d1633fe21b022132647dd20e918987a35328bbb7ccddb4659e891c"
PREDICTOR_PREFIX_LEN = 2271
PREDICTOR_PREFIX_SHA256 = "c99d69e57d92b822de5f5ae6909d093825067970cc29086e23fe535eafdbed8c"


def verify_immutable_prefix(path: str, expected_len: int, expected_sha256: str) -> tuple[bool, str]:
    try:
        raw = open(path, "rb").read()
    except OSError as exc:
        return False, f"Cannot read {path}: {exc}"
    idx = raw.find(MARKER)
    if idx < 0:
        return False, f"Missing marker line in {path}"
    prefix = raw[: idx + len(MARKER)]
    if len(prefix) != expected_len:
        return False, f"Prefix length mismatch in {path}: got {len(prefix)}, expected {expected_len}"
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != expected_sha256:
        return False, f"Prefix SHA-256 mismatch in {path}: got {digest}, expected {expected_sha256}"
    return True, "OK"


class FusionStem:
    alpha = beta = 0.5

    def stem11(self, x):
        return 4 * x

    def stem12(self, x):
        a, b, c, d = np.split(x, 4, axis=1)
        return (a + b - c - d) / 24

    def stem21(self, x):
        return x

    def stem22(self, x):
        return x

    def forward(self, x):
        N, D, C, H, W = x.shape
        x1 = np.concatenate([x[:, :1, :, :, :], x[:, :1, :, :, :], x[:, : D - 2, :, :, :]], 1)
        x2 = np.concatenate([x[:, :1, :, :, :], x[:, : D - 1, :, :, :]], 1)
        x3 = x
        x4 = np.concatenate([x[:, 1:, :, :, :], x[:, D - 1 :, :, :, :]], 1)
        x5 = np.concatenate([x[:, 2:, :, :, :], x[:, D - 1 :, :, :, :], x[:, D - 1 :, :, :, :]], 1)
        x_diff = self.stem12(np.concatenate([x2 - x1, x3 - x2, x4 - x3, x5 - x4], 2).reshape(N * D, 12, H, W))
        x3 = x3.reshape(N * D, C, H, W)
        x = self.stem11(x3)

        x_path1 = self.alpha * x + self.beta * x_diff
        x_path1 = self.stem21(x_path1)

        x_path2 = self.stem22(x_diff)
        x = self.alpha * x_path1 + self.beta * x_path2
        return x


class AttentionMask:
    def forward(self, x):
        xsum = np.sum(x, axis=3, keepdims=True)
        xsum = np.sum(xsum, axis=4, keepdims=True)
        xshape = x.shape
        return x / xsum * xshape[3] * xshape[4] * 0.5


def encode(rgb: np.ndarray) -> np.ndarray:
    log_rgb = np.log(rgb.transpose(0, 3, 1, 2))[None]
    return np.ascontiguousarray(FusionStem().forward(log_rgb).transpose(0, 2, 3, 1), dtype=np.float64)


def pool(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tiles = fields.reshape(len(fields), 2, 2, 2, 2, 2)
    tiles = tiles.transpose(0, 1, 3, 5, 2, 4).reshape(len(fields), 4, 2, 2, 2)
    value, confidence = tiles[:, :, :1], tiles[:, :, 1:]
    mask = AttentionMask().forward(confidence)
    return (2 * value * mask).mean((3, 4))[:, :, 0], confidence.mean((2, 3, 4))


def selective_scan_ref(u, delta, A):
    batch, dim, length = u.shape
    x = np.zeros((batch, dim, 1))
    ys = []
    deltaA = np.exp(np.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = (1 - deltaA) * u[..., None]
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(x[..., 0])
    return np.stack(ys, axis=2)


class SpectralLayer:
    def __call__(self, x):
        x_fre = np.fft.fft(x, axis=1, norm="ortho")
        f = np.fft.fftfreq(x.shape[1], 1 / 30)
        common = x_fre.mean(axis=2, keepdims=True)
        x_fre = 0.8 * x_fre + 0.2 * common
        r = (-1 / (1 + (f / 0.48) ** 4) + 0.08 * np.exp(-((abs(f) - 3) / 2) ** 2))[None, :, None]
        i = (0.15 * np.sin(2 * np.pi * f / 30))[None, :, None]
        x_real = x_fre.real * r - x_fre.imag * i
        x_imag = x_fre.imag * r + x_fre.real * i
        x_fre = x_real + 1j * x_imag
        return np.fft.ifft(x_fre, axis=1, norm="ortho").real


class Block:
    mlp = SpectralLayer()

    def attn(self, tokens):
        u, gate = np.split(tokens.transpose(0, 2, 1), 2, axis=1)
        y = selective_scan_ref(u, 0.15 + 1.6 * gate, -np.ones((u.shape[1], 1)))
        return (y - u).transpose(0, 2, 1)

    def forward(self, x):
        B, D, C = x.shape
        path = 3
        segment = 2 ** (path - 1)
        tt = D // segment
        x_r = np.tile(x, (segment, 1, 1))
        x_o = x_r.copy()
        for i in range(1, segment):
            x_o[i * B : (i + 1) * B, : D - i * tt, :] = x_r[i * B : (i + 1) * B, i * tt :, :]
        x_o = self.attn(x_o)
        for i in range(1, segment):
            for j in range(i):
                x_o[0:B, tt * i : tt * (i + 1), :] = (
                    x_o[0:B, tt * i : tt * (i + 1), :] + x_o[B * (j + 1) : B * (j + 2), tt * (i - j - 1) : tt * (i - j), :]
                )
            x_o[0:B, tt * i : tt * (i + 1), :] = x_o[0:B, tt * i : tt * (i + 1), :] / (i + 1)
        x = x[:, :, : C // 2] + 0.75 * x_o[0:B]
        x = x + self.mlp(x)
        return x


def process(data: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    out = Block().forward(np.concatenate([data, confidence], axis=1)[None])[0]
    return np.ascontiguousarray(out, dtype=np.float64)
