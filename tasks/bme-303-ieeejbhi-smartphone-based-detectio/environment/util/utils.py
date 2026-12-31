import math
import torch
import torchaudio
import torchaudio.transforms as T
from types import SimpleNamespace

def cut_pad_sample_torchaudio(data, args):
    fade_samples_ratio = 16
    fade_samples = int(args.sample_rate / fade_samples_ratio)
    fade_out = T.Fade(fade_in_len=0, fade_out_len=fade_samples, fade_shape='linear')
    target_duration = args.desired_length * args.sample_rate

    if data.shape[-1] > target_duration:
        data = data[..., :target_duration]
        if data.dim() == 1:
            data = data.unsqueeze(0)
    else:
        if args.pad_types == 'zero':
            tmp = torch.zeros(1, target_duration, dtype=torch.float32)
            diff = target_duration - data.shape[-1]
            tmp[..., diff//2:data.shape[-1]+diff//2] = data
            data = tmp
        elif args.pad_types == 'repeat':
            ratio = math.ceil(target_duration / data.shape[-1])
            data = data.repeat(1, ratio)
            data = data[..., :target_duration]
            data = fade_out(data)

    return data


def generate_fbank(args, audio, sample_rate, n_mels=128,frame_shift=10):
    """
    use torchaudio library to convert mel fbank
    """

    fbank = torchaudio.compliance.kaldi.fbank(audio, htk_compat=True, sample_frequency=sample_rate, use_energy=False, window_type='hanning', num_mel_bins=n_mels, dither=0.0, frame_shift=frame_shift)


    fbank = fbank.unsqueeze(-1).numpy()
    return fbank


def features(wave):
    args = SimpleNamespace(sample_rate=16000, desired_length=4, pad_types='repeat')
    data = torch.tensor(wave, dtype=torch.float32).reshape(1, -1)
    data = T.Resample(4000, 16000)(data)
    data = cut_pad_sample_torchaudio(data, args)
    return generate_fbank(args, data, args.sample_rate)[..., 0]
