# The trailers' sound

Makes the whole sound of both trailers from code: music, effects and narrator.

```sh
TRAILER_AUDIO=/tmp/tr/audio uv run make.py    # about four minutes on two cores
```

`TRAILER_AUDIO` is the folder for samples, models (about 800 MB, fetched once)
and results. It needs ffmpeg, libfluidsynth and, for two Ubuntu packages of
samples, `apt-get` and `dpkg-deb`.

It writes, at 48 kHz, 24-bit:

- `standoff.wav` (55 s, -16 LUFS) and `first-move.wav` (90 s, -14 LUFS)
- `standoff-music.wav`, `first-move-voice.wav` and so on: the parts, which add
  up to the mix exactly
- `cues.json`: start and end, in seconds, of every line, big hit and other
  sound the picture can follow. `hit` marks a big hit, `voice` a spoken line,
  and `suggested` a time the script leaves open.

| File | What it holds |
| --- | --- |
| `standoff.py`, `first_move.py` | the two scores: what sounds when |
| `effects.py` | every sound effect |
| `orchestra.py` | sampled instruments, soundfont, choir |
| `voice.py` | the narrator |
| `kit.py` | signals, filters, reverb, mixing, loudness |
| `SOURCES.md` | where the recordings and the voice come from, and their licences |
