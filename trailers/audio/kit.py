"""The studio both trailers share: signals, filters, spaces, stems, loudness and WAV files.

A signal is a float array of shape (2, n) at SR; one-channel helpers work on (n,).
"""
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, oaconvolve, resample_poly, sosfilt

SR = 48000
WORK = Path(os.environ.get('TRAILER_AUDIO', '/tmp/tr/audio'))  # samples, models and results


def db(x):
    return 10 ** (x / 20)


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def clock(seconds):
    """Sample times, in seconds, of a signal this long."""
    return np.arange(int(seconds * SR)) / SR


def curve(t, *points):
    """Straight lines through (time, value) points, sampled at t."""
    return np.interp(t, *zip(*points))


def noise(seconds, seed):
    return np.random.default_rng(seed).standard_normal(int(seconds * SR))


def band(x, lo=None, hi=None, order=2):
    """Keep what lies between lo and hi Hz; leave one out for a high- or low-pass."""
    if lo and hi:
        sos = butter(order, [lo, hi], 'bandpass', fs=SR, output='sos')
    else:
        sos = butter(order, lo or hi, 'highpass' if lo else 'lowpass', fs=SR, output='sos')
    return sosfilt(sos, x)


def sweep(x, centre, width=.5):
    """Noise x through a band whose centre (Hz, one value per sample) moves; width in octaves.

    A state-variable filter would need a loop per sample, so this crossfades fixed bands.
    """
    octave = np.log2(np.clip(centre, 40, 18000))
    steps = np.arange(np.floor(octave.min() / width) * width, octave.max() + width, width)
    return sum(band(x, 2 ** (s - width), min(2 ** (s + width), 22000), 1)
               * np.clip(1 - abs(octave - s) / width, 0, 1) for s in steps)


def unit(x):
    return x / (np.abs(x).max() + 1e-12)


def drive(x, amount):
    """Soft clipping: adds the harmonics that carry low drums on small speakers."""
    return np.tanh(x * amount) / np.tanh(amount)


def brighten(x, above, gain):
    """Lift (dB) everything above a frequency."""
    return x + (db(gain) - 1) * band(x, above, None, 1)


def edges(x, fade_in=.002, fade_out=.01):
    """Short ramps at both ends, so that nothing starts or stops with a click."""
    x = np.array(x, float)
    a, b = max(1, int(fade_in * SR)), max(1, int(fade_out * SR))
    x[..., :a] *= np.linspace(0, 1, a)
    x[..., -b:] *= np.linspace(1, 0, b)
    return x


def pan(x, where=0.):
    """Place a signal between -1 (left) and 1 (right) at equal power."""
    angle = (where + 1) * np.pi / 4
    return np.atleast_2d(x) * np.array([[np.cos(angle)], [np.sin(angle)]]) * 2 ** .5


def space(seconds, predelay, dark, seed, reflections=12):
    """Impulse response of a made-up room.

    seconds is how long the middle takes to fall by 60 dB; highs fall sooner, the more
    so the larger dark is. A few early reflections give the room its size.
    """
    rng = np.random.default_rng(seed)
    t = clock(seconds * 1.6)
    out = np.zeros((2, len(t)))
    tops = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    for i, top in enumerate(tops):
        fall = seconds * (1.25 - dark * i / len(tops))
        for channel in out:
            channel += band(rng.standard_normal(len(t)), top / 2, top, 1) * np.exp(-6.9 * t / fall)
    out *= np.minimum(1, t / (.02 * seconds)) / np.sqrt((out ** 2).sum(1, keepdims=True))
    early = np.zeros_like(out)
    for when in predelay * rng.uniform(.25, 2.5, reflections):
        early[rng.integers(2), int(when * SR)] += rng.choice([-1, 1]) * .25 * np.exp(-when / predelay)
    early = band(early, None, 9000 * (1 - dark / 2), 1)
    return early + np.pad(out, ((0, 0), (int(predelay * SR), 0)))[:, :len(t)]


class Stem:
    """One part of the soundtrack (music, effects or voice): a dry bus and sends to spaces."""

    def __init__(self, seconds, spaces):
        self.length = int(round(seconds * SR))
        self.spaces = spaces
        self.dry = np.zeros((2, self.length))
        self.wet = {name: np.zeros((2, self.length)) for name in spaces}

    def add(self, when, x, gain=0., where=0., **sends):
        """Mix x in at a time (seconds) and gain (dB); sends are dB per space, e.g. hall=-12."""
        x = pan(x, where) * db(gain)
        start = int(round(when * SR))
        x = x[:, max(0, -start):]
        start = max(0, start)
        x = x[:, :self.length - start]
        for bus, level in [(self.dry, 0), *((self.wet[s], v) for s, v in sends.items())]:
            bus[:, start:start + x.shape[1]] += x * db(level)

    def render(self):
        """The dry bus and what every space gives back; the deepest lows stay dry, or they turn to mud."""
        out = self.dry.copy()
        for name, bus in self.wet.items():
            if bus.any():
                out += oaconvolve(band(bus, 90), self.spaces[name], axes=1)[:, :self.length]
        return out


def blow(stem, cues, when, name, x, gain=0., where=0., **sends):
    """Add a big hit and note it as a cue, which ends where the hit has fallen by 10 dB."""
    stem.add(when, x, gain, where, **sends)
    level = uniform_filter1d(np.abs(np.atleast_2d(x)).max(0), int(.05 * SR))
    peak = level.argmax()
    fallen = peak + np.argmax(np.append(level[peak:] < .3 * level[peak], True))
    cues.append(dict(name=name, start=when, end=when + fallen / SR, hit=True))


def automate(x, *points):
    """Gain in dB over time, straight between (time, dB) points."""
    return x * db(curve(np.arange(x.shape[-1]) / SR, *points))


def silence(x, *spans, ramp=.012):
    """Cut a signal, reverb and all, between each start and end: a hard film-trailer stop."""
    t = np.arange(x.shape[-1]) / SR
    for start, end in spans:
        x = x * np.clip(np.maximum((start - t) / ramp, (t - end) / ramp + 1), 0, 1)
    return x


def end_at(cues, spans):
    """Let no cue outlast the start of a silence."""
    for cue in cues:
        if 'end' in cue:
            cue['end'] = min([cue['end'], *(start for start, _ in spans if start > cue['start'])])


def duck(x, key, depth, early=.12, attack=.07, release=.3):
    """Lower x by up to depth dB (a number, or one per sample) while key, the narrator, is speaking.

    It starts a little early, so that the first syllable is already clear.
    """
    ahead = int(early * SR)
    level = np.pad(np.abs(key).max(0), (0, ahead))[ahead:]
    size = int(.05 * SR)
    level = np.sqrt(uniform_filter1d(level ** 2, size))
    speaking = np.clip(level / (.15 * level.max()), 0, 1)
    step = SR // 1000  # follow at 1 kHz: fast enough, and cheap in a plain loop
    follow, out = 0., []
    for v in speaking[::step]:
        follow += (v - follow) / (1000 * (attack if v > follow else release))
        out.append(follow)
    return x * db(-depth * np.interp(np.arange(x.shape[-1]), np.arange(len(out)) * step, out))


def loudness(x):
    """Integrated loudness (LUFS), range (LU) and true peak (dBTP), as ffmpeg measures them."""
    report = subprocess.run(
        ['ffmpeg', '-hide_banner', '-threads', '1', '-f', 'f32le', '-ar', str(SR), '-ac', '2',
         '-i', '-', '-af', 'ebur128=peak=true:framelog=quiet', '-f', 'null', '-'],
        input=x.T.astype('<f4').tobytes(), capture_output=True, check=True).stderr.decode()
    summary = report[report.rindex('Summary:'):]
    return tuple(float(re.search(key + r':\s+(-?[\d.]+)', summary)[1]) for key in ('I', 'LRA', 'Peak'))


def limit(signals, ceiling=-1.6, reach=.004):
    """The gain curve that keeps every signal's true peak under the ceiling (dB), looking ahead a little."""
    peak = np.max([np.abs(resample_poly(x, 4, 1, axis=1)).max(0).reshape(-1, 4).max(1) for x in signals], 0)
    size = int(reach * SR) * 2 + 1
    gain = minimum_filter1d(np.minimum(1, db(ceiling) / (peak + 1e-9)), size)
    window = np.hanning(size + 2)[1:-1]
    return np.convolve(np.pad(gain, size // 2, 'edge'), window / window.sum(), 'valid')


def master(name, stems, target):
    """Bring the sum of the stems to a loudness (LUFS) and write it and each stem.

    Gain and limiting are the same curve for every stem, so the stems still add up to the mix.
    What lies below 30 Hz goes: few speakers play it, and it would cost the rest its loudness.
    """
    stems = {part: band(x, 30) for part, x in stems.items()}
    mix = sum(stems.values())
    fade = np.minimum(1, (mix.shape[1] - 1 - np.arange(mix.shape[1])) / (.5 * SR))
    gain = target - loudness(mix)[0]
    for _ in range(5):
        level = db(gain) * limit([x * db(gain) for x in (mix, *stems.values())]) * fade
        loud, spread, peak = loudness(mix * level)
        gain += target - loud
    for part, x in {'': mix, **stems}.items():
        path = WORK / f'{name}{"-" * bool(part)}{part}.wav'
        soundfile.write(path, (x * level).T, SR, subtype='PCM_24')
    print(f'{name}: {mix.shape[1] / SR:.3f} s, {loud:.1f} LUFS, range {spread:.1f} LU, peak {peak:.1f} dBTP')
