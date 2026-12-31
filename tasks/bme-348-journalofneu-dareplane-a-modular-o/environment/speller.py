"""Headless matrix speller. The display and marker loop run on a virtual clock."""
from pathlib import Path
import numpy as np


def create_key2seq_and_code2key(cfg: dict, phase: str) -> tuple[dict, dict]:
    codes_file = Path(cfg[phase]["codes_file"])
    codes = np.loadtxt(Path(cfg["speller"]["codes_dir"]) / codes_file, delimiter=",")
    codes = np.repeat(
        codes,
        int(cfg["speller"]["screen"]["refresh_rate_hz"]
            / cfg["speller"]["presentation_rate_hz"]),
        axis=1,
    )
    if phase == "online":
        subset, layout = cfg["decoder"]
        codes = codes[subset, :]
        codes = codes[layout, :]
    key_to_sequence = dict()
    code_to_key = dict()
    i_code = 0
    keys_from_cfg = cfg["speller"]["keys"]["keys_upper"]
    for row in keys_from_cfg:
        for key in row:
            key_to_sequence[key] = codes[i_code, :].tolist()
            code_to_key[i_code] = key
            i_code += 1
    if cfg["speller"]["stt"]["enabled"]:
        key_to_sequence["stt"] = [1] + [0] * int(
            (1 + cfg["speller"]["timing"]["trial_s"])
            * cfg["speller"]["screen"]["refresh_rate_hz"]
        )

    return key_to_sequence, code_to_key


class Inlet:
    def __init__(self):
        self.pending = []

    def update(self):
        self.buffer = np.asarray(self.pending)
        self.n_new = self.buffer.size
        self.pending = []

    def unfold_buffer(self):
        return self.buffer


class Speller:
    def __init__(self, layout):
        keys = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") + ["backspace"]
        self.cfg = dict(speller=dict(codes_dir=Path(__file__).parent,
                                     screen=dict(refresh_rate_hz=60),
                                     presentation_rate_hz=60,
                                     keys=dict(keys_upper=np.reshape(keys, (7, 9))),
                                     stt=dict(enabled=False),
                                     key_backspace="backspace"),
                        online=dict(codes_file="flashes.csv"),
                        decoder=(np.arange(63), layout))
        self.sequences, self.key_map = create_key2seq_and_code2key(self.cfg, "online")
        self.decoder_sw = Inlet()
        self.text = ""
        self.refresh_rate = 60

    def run(self, sequences, duration, source):
        """Replace drawing by the actual per-flip stimulus matrix."""
        n_frames = int(duration * self.refresh_rate)
        frames = []
        for i in range(n_frames):
            frames.append([code[i % len(code)] for name, code in sequences.items()])
        displayed = np.asarray(frames, dtype=np.uint8)
        return displayed[source].T.copy()

    def has_decoding_event(self) -> bool:
        """
        Check if the marker inlet contained a `speller_select <key_idx>` marker.
        """

        # disregard all previous data
        self.decoder_sw.n_new = 0
        self.decoder_sw.update()

        if self.decoder_sw.n_new != 0:
            prediction = self.decoder_sw.unfold_buffer()[
                -self.decoder_sw.n_new :
            ].flatten()


            selections = prediction[prediction >= 0]

            # In case multiple decode markers arrive -> consider only last
            if len(selections) > 0:
                self.last_selected_key_idx = int(selections[-1])
                return True

        return False

    def handle_decoding_event(self):
        prediction = self.last_selected_key_idx % len(self.key_map)
        key_name = self.key_map[prediction]
        symbol = key_name
        text = self.text
        if symbol == self.cfg["speller"]["key_backspace"]:
            text = text[:-1]
        else:
            text += symbol
        self.text = text
        return key_name

    def poll(self, marker):
        self.decoder_sw.pending.append(marker)
        if self.has_decoding_event():
            return self.handle_decoding_event()


# Editable methods below
    def calibrate(self, flashes, eeg, cues):
        """Called once per session."""
        raise NotImplementedError

    def begin(self):
        """Called once before each online trial."""
        raise NotImplementedError

    def observe(self, flashes, eeg):
        """Return probabilities, selection marker, estimated response and RMS."""
        raise NotImplementedError
