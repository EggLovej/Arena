"""The narrator of The First Move: Kokoro's deepest clear voice, slowed, lowered and darkened."""
from functools import lru_cache
from urllib.request import urlretrieve

import numpy as np
import onnxruntime
import soxr
from kokoro_onnx import Kokoro
from scipy.signal import lfilter

from kit import SR, WORK, band, db, edges, unit

RELEASE = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
VOICE = 'bm_lewis'  # am_onyx is as deep, but swallows short lines: "Apex" is not understood
LOWER = 1.6  # semitones; throat and pitch together, as in a bigger man


@lru_cache(None)
def kokoro():
    """The speech model, fetched on first use and kept to two threads."""
    for name in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
        path = WORK / 'models' / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(RELEASE + name, path)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(str(WORK / 'models/kokoro-v1.0.onnx'), options,
                                           providers=['CPUExecutionProvider'])
    return Kokoro.from_session(session, str(WORK / 'models/voices-v1.0.bin'))


def compress(x, threshold, ratio, attack=.004, release=.12):
    """Even out the level (dB threshold), as a voice-over chain does."""
    level = np.maximum(np.abs(x), 1e-5)
    rise, fall = np.exp(-1 / (attack * SR)), np.exp(-1 / (release * SR))
    level = np.maximum(lfilter([1 - rise], [1, -rise], level), lfilter([1 - fall], [1, -fall], level))
    over = np.maximum(0, 20 * np.log10(level) - threshold)
    return x * db(-over * (1 - 1 / ratio))


def speak(text, speed):
    """One phrase as a dry, close trailer voice, trimmed to where it sounds, at a steady level."""
    x, rate = kokoro().create(text, voice=VOICE, speed=speed * 2 ** (LOWER / 12), lang='en-us')
    x = soxr.resample(x.astype(float), rate, SR * 2 ** (LOWER / 12))
    x = band(x, 45)
    x = x + .55 * band(x, 70, 190, 1) - .3 * band(x, 300, 620, 1) + .5 * band(x, 2600, 5200, 1) + .35 * band(x, 7000, None, 1)
    x = compress(unit(x), -22, 3.5)
    hiss = band(x, 4800, None, 1)
    x = x - hiss + compress(hiss, -38, 5, .001, .04)
    x = np.tanh(1.6 * unit(x))
    heard = np.nonzero(np.abs(x) > .02)[0]
    x = edges(x[max(0, heard[0] - 400):heard[-1] + 2400], .004, .04)
    return .12 * x / np.sqrt((x[np.abs(x) > .05] ** 2).mean())
