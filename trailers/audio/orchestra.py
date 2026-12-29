"""The players: sampled instruments fetched on first use, a soundfont, and a synthetic choir."""
import subprocess
from functools import lru_cache
from pathlib import PureWindowsPath
from urllib.parse import quote
from urllib.request import urlretrieve

import fluidsynth
import numpy as np
import soundfile
import soxr
from scipy.signal import butter, sosfilt

from kit import SR, WORK, band, clock, curve, db, edges, hz, unit

VSCO = 'https://raw.githubusercontent.com/sgossner/VSCO-2-CE/SFZ/'
VCSL = 'https://raw.githubusercontent.com/sgossner/VCSL/master/'


def fetch(url):
    """The local copy of a file, downloaded once."""
    path = WORK / 'samples' / url.split('sgossner/')[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(quote(url, safe=':/'), path)
    return path


def package(name, inside):
    """A file from an Ubuntu package, unpacked without installing it."""
    folder = WORK / 'samples' / name
    if not folder.exists():
        folder.mkdir(parents=True)
        subprocess.run(['apt-get', 'download', name], cwd=folder, check=True)
        subprocess.run(['dpkg-deb', '-x', next(folder.glob('*.deb')), folder], check=True)
    return next(folder.rglob(inside))


@lru_cache(None)
def load(path, tune=0.):
    """A recording as a stereo signal, tuned by semitones and trimmed to where it starts to sound."""
    x, rate = soundfile.read(path, always_2d=True)
    x = soxr.resample(x[:, :2], rate, SR / 2 ** (tune / 12)).T
    x = np.repeat(x, 2, 0) if len(x) == 1 else x
    loud = np.abs(x).max(0)
    first = np.argmax(loud > .03 * loud.max())
    return edges(x[:, max(0, first - int(.003 * SR)):], .002, .02)


def hit(library, path, tune=0.):
    """One struck or scraped sound from a sample library, at full level."""
    return unit(load(fetch(library + path), tune))


def effect(name, tune=0.):
    """One of the public-domain sounds that come with Sonic Pi, at full level."""
    return unit(load(package('sonic-pi-samples', name + '.flac'), tune))


class Sampled:
    """An instrument of the VSCO library, played from the recordings its .sfz file lists."""

    def __init__(self, name):
        self.regions, region, folder, self.turn = [], {}, '', 0
        for line in fetch(f'{VSCO}{name}.sfz').read_text(errors='replace').splitlines():
            key, _, value = line.strip().partition('=')
            if key == 'default_path':
                folder = PureWindowsPath(value).as_posix()
            elif key == '<region>':
                region = {}
                self.regions.append(region)
            elif value:
                region[key] = value.strip() if key == 'sample' else value
        self.folder = f'{VSCO}{folder}/'

    def note(self, midi, seconds, velocity=100, attack=None, release=.25, tune=0.):
        """One note, levelled so that velocity alone sets how loud it is.

        The recordings swell at their own pace; attack (seconds) skips the swell instead.
        """
        def distance(r):
            low, high = float(r.get('lovel', 0)), float(r.get('hivel', 127))
            return abs(midi - float(r['pitch_keycenter'])), max(low - velocity, velocity - high, 0)
        nearest = min(map(distance, self.regions))
        takes = [r for r in self.regions if distance(r) == nearest]
        self.turn += 1
        r = takes[self.turn % len(takes)]
        x = load(fetch(self.folder + r['sample']), midi - float(r['pitch_keycenter']) + tune)
        size = int(.1 * SR)
        power = np.cumsum(np.pad((x ** 2).mean(0), (size, 0)))
        level = np.sqrt(np.maximum(power[size:] - power[:-size], 0) / size)
        if attack is not None:
            x = x[:, max(0, np.argmax(level > .7 * level.max()) - int(attack * SR)):]
        x = x[:, :int((seconds + release) * SR)]
        return edges(x, attack or .002, release) * .15 / level.max() * (velocity / 127) ** 1.5


def soundfont(program, notes, seconds):
    """A General MIDI instrument of FluidR3 playing (start, seconds, midi, velocity) notes."""
    synth = fluidsynth.Synth(gain=.5, samplerate=float(SR))
    synth.setting('synth.reverb.active', 0)
    synth.setting('synth.chorus.active', 0)
    bank = synth.sfload(str(package('fluid-soundfont-gm', '*.sf2')))
    synth.program_select(0, bank, 0, program)
    events = sorted([(int(t * SR), synth.noteon, (0, m, v)) for t, d, m, v in notes]
                    + [(int((t + d) * SR), synth.noteoff, (0, m)) for t, d, m, v in notes], key=lambda e: e[0])
    out, now = [], 0
    for when, do, args in [*events, (int(seconds * SR), None, ())]:
        out.append(synth.get_samples(when - now))
        now = when
        if do:
            do(*args)
    synth.delete()
    return np.concatenate(out).reshape(-1, 2).T / 32768


# Vowel formants: (Hz, bandwidth, level in dB) for a man; women's sit about a sixth higher.
VOWELS = {
    'ah': [(650, 90, 0), (1080, 100, -5), (2650, 130, -14), (2900, 140, -16), (3300, 160, -22)],
    'oh': [(430, 70, 0), (820, 90, -9), (2500, 120, -22), (2800, 130, -24), (3300, 160, -30)],
    'oo': [(330, 60, 0), (700, 80, -16), (2400, 120, -32), (2700, 130, -34), (3200, 160, -40)],
}


def sing(pitch, vowel, seed, woman=False, vibrato=.35, breath=.02):
    """One singer: a wavering glottal tone through the throat's resonances.

    pitch is a midi number per sample, so a line may glide from note to note.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(len(pitch)) / SR
    drift = band(rng.standard_normal(len(t)), None, 3, 1)
    wave = np.sin(2 * np.pi * rng.uniform(4.7, 6.1) * t + rng.uniform(0, 6.28)) * np.clip(t / .6, 0, 1)
    f = hz(pitch + vibrato * wave + .1 * drift / (drift.std() + 1e-9) + rng.normal(0, .06))
    phase = np.cumsum(f) / SR + rng.uniform()
    source = np.zeros(len(t))
    for k in range(1, 48):  # additive, so that no harmonic folds back
        audible = f * k < 9000
        if not audible.any():
            break
        source += np.sin(2 * np.pi * k * phase) * audible / k ** 1.1
    source += breath * rng.standard_normal(len(t))
    size = rng.normal(1.17 if woman else 1, .03)
    return sum(db(level) * sosfilt(butter(1, [c * size - w, c * size + w], 'bandpass', fs=SR, output='sos'), source)
               for c, w, level in VOWELS[vowel])


def choir(midi, seconds, vowel='ah', singers=5, seed=0, attack=.12, release=.4):
    """A section holding one note, every singer a little late, off pitch and in their own place."""
    rng = np.random.default_rng([seed, midi])
    t = clock(seconds + release)
    out = np.zeros((2, len(t)))
    for i in range(singers):
        rise = attack * rng.uniform(.6, 1.6)
        scoop = curve(t, (0, -rng.uniform(.1, .6)), (rise, 0))
        voice = sing(midi + scoop, vowel, int(rng.integers(1 << 31)), woman=midi > 57)
        voice = voice * curve(t, (0, 0), (rise, 1), (seconds, .9), (seconds + release, 0))
        side = rng.uniform(.25, 1)
        out += np.array([[side], [1.25 - side]]) * voice
    return out / singers ** .5
