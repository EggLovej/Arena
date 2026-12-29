# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["kokoro-onnx", "numpy", "pyfluidsynth", "scipy", "soundfile", "soxr"]
# ///
"""Make both soundtracks, their parts, the cue list and the list of sources: uv run make.py"""
import json
import shutil
from pathlib import Path

import first_move
import standoff
from kit import WORK

WORK.mkdir(parents=True, exist_ok=True)
cues = {'standoff': standoff.make(), 'first-move': first_move.make()}
for found in cues.values():
    found.sort(key=lambda cue: cue['start'])
    for cue in found:
        cue.update({key: round(float(cue[key]), 3) for key in ('start', 'end') if key in cue})
(WORK / 'cues.json').write_text(json.dumps(cues, indent=1))
shutil.copy(Path(__file__).with_name('SOURCES.md'), WORK)
