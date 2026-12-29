"""The First Move, 90 s: orchestra, choir, big drums, effects and the narrator.

D minor. Apex is low brass, men's voices and a flattened second; Instinct is glass and one
high voice in a brighter mode; the battle rides at 120 beats a minute, so that the script's
full-screen words (0:58.5, 1:00.5, 1:02.5) fall on bar lines.
"""
from collections import defaultdict

import numpy as np

import effects as fx
from kit import (SR, Stem, automate, band, blow, brighten, clock, curve, drive, duck, edges, end_at,
                 master, silence, space, unit)
from orchestra import VCSL, VSCO, Sampled, choir, effect, hit, sing, soundfont
from voice import speak

LENGTH = 90
BEAT = .5
WORDS = [58.5, 60.5, 62.5]
FLIPS = [65.8, 67.2, 68.6, 70., 71.2]  # the citadel changes hands
SILENT = [(45., 49.29), (79.5, LENGTH + 1)]  # everything stops dead
CUT_SHORT = [gap for w in WORDS for gap in ((w - .13, w - .004), (w + .42, w + .5))]  # a gasp around each word

# When each phrase starts, how fast it is read, and its level in dB against the others.
LINES = [
    (2., 'Nobody is holding the pencil.', .76, 3.5),
    (8.35, 'It drew ten fortresses, and the roads between them.', .8, 4.5),
    (12.3, 'Then it drew something to want them.', .8, 4.5),
    (19., 'Apex.', .74, 4.5),
    (20.35, 'It took the crown from the one before.', .78, 4.5),
    (27., 'Instinct.', .76, 3.5),
    (28.6, 'It does not plan.', .78, 3.5),
    (30.75, 'It knows.', .74, 3.5),
    (37., 'For fifty-one seconds, the whole world waits.', .76, 3.5),
    (51.5, 'No one gave the order.', .78, 9.5),
    (66.05, 'Take it.', .76, 9),
    (67.45, 'Lose it.', .76, 9),
    (68.85, 'Take it again.', .8, 9),
    (82.8, 'Actual size.', .76, 0.5),
]

# Chords: the bass note, then the middle voices.
CHORDS = {
    'Dm': (26, (50, 53, 57, 62)), 'Bb': (34, (50, 53, 58, 62)), 'F': (29, (48, 53, 57, 60)),
    'C': (36, (48, 52, 55, 60)), 'Gm': (31, (50, 55, 58, 62)), 'A': (33, (49, 52, 57, 61)),
    'Eb': (27, (51, 55, 58, 63)), 'D5': (26, (50, 57, 62, 69)),
}

# Where each section sits and how loud it plays: recordings, side, dB.
SEATS = {
    'violins': ('ViolinEnsSusVib', -.45, -4), 'violas': ('ViolaEnsSusVib', .1, -7), 'cellos': ('CelloEnsSusVib', .4, -5),
    'basses': ('ContrabassSusVB', .5, -4), 'violins trem': ('ViolinEnsTrem', -.45, -6),
    'violas trem': ('ViolaEnsTrem', .1, -8), 'cellos trem': ('CelloEnsTrem', .4, -7),
    'violins spic': ('ViolinEnsSpic', -.45, -8), 'violas spic': ('ViolaEnsSpic', .1, -7),
    'cellos spic': ('CelloEnsSpic', .35, -4), 'basses spic': ('ContrabassSpic', .5, -4),
    'horns': ('FHornSus', -.3, -4), 'trumpets': ('TrumpetSus', .2, -7), 'trombones': ('TromboneSus', .3, -4),
    'tuba': ('TubaSus', .1, -5), 'horns stac': ('FHornStac', -.3, -4), 'trombones stac': ('TromboneStac', .3, -4),
    'glockenspiel': ('Glockenspiel', -.2, -16), 'bells': ('TubularBells', .3, -9), 'timpani': ('Timpani', .05, -2),
}
STRINGS, BRASS, CHOIR = 48, 61, 52  # General MIDI programs


class Orchestra:
    """Everyone on stage: writes notes for the players onto the music stem."""

    def __init__(self, stem):
        self.stem = stem
        self.players = {}
        self.midi = defaultdict(list)
        self.rng = np.random.default_rng(12)

    def play(self, section, when, midi, seconds, gain=0., velocity=105, attack=None, release=.3):
        """One note by two desks of a section, not quite together."""
        name, side, level = SEATS[section]
        player = self.players.setdefault(section, Sampled(name))
        for desk in (-1, 1):
            x = player.note(midi, seconds, velocity, attack, release, desk * self.rng.uniform(.02, .07))
            self.stem.add(when + self.rng.uniform(0, .012), x, level + gain - 3, side + .15 * desk, hall=-9)

    def sing(self, when, notes, seconds, gain=0., vowel='ah', attack=.12, release=.5):
        for midi in notes:
            self.stem.add(when - .3 * attack, unit(choir(midi, seconds, vowel, 6, 0, attack, release)),
                          gain - 13, hall=-3)
            self.midi[CHOIR].append((when, seconds, midi, 90))

    def tutti(self, when, seconds, chord, top, gain=0., sung=True, attack=.03):
        """The whole orchestra on one chord with a given top note."""
        bass, middle = CHORDS[chord]
        low = bass + 12 if bass < 34 else bass
        parts = [('basses', bass), ('basses', low), ('tuba', low), ('cellos', low), ('cellos', low + 7),
                 ('trombones', low), ('trombones', low + 7), ('trombones', middle[0]),
                 *(('horns', m) for m in middle[:3]), ('violas', middle[2]), ('violas', middle[3]),
                 ('trumpets', top - 12), ('trumpets', top), ('violins', top), ('violins', top + 12 * (top < 75))]
        for section, midi in parts:
            self.play(section, when, midi, seconds, gain, 122, attack)
        for section, midi in (('trombones stac', low), ('trombones stac', middle[0]),
                              ('horns stac', middle[1]), ('horns stac', middle[3])):
            self.play(section, when, midi, .5, gain + 2, 125)  # the bite at the front
        self.midi[STRINGS] += [(when, seconds, m, 100) for m in (*middle[1:], top)]
        self.midi[BRASS] += [(when, seconds, m, 112) for m in (low, low + 7, *middle)]
        if sung:
            self.sing(when, (low + 12, low + 19, middle[3], top), seconds, gain, attack=.05)

    def ostinato(self, when, steps, step, chord, gain=0., high=False):
        """Short strings running in sixteenths over a chord."""
        bass, middle = CHORDS[chord]
        low = bass + 12 if bass < 34 else bass
        run = (0, 0, 7, 0, 12, 0, 7, 0, 0, 7, 12, 7)
        for i in range(steps):
            accent = 0 if i % 4 == 0 else -4
            at = when + i * step
            self.play('cellos spic', at, low + run[i % 12], step, gain + accent)
            self.play('violas spic', at, middle[(0, 1, 2, 1)[i % 4]], step, gain + accent)
            if i % 2 == 0:
                self.play('basses spic', at, low, step, gain + accent)
            if high:
                self.play('violins spic', at, middle[(3, 1, 2, 1)[i % 4]] + 12, step, gain + accent)

    def finish(self):
        """Let the soundfont's players join, all in one go."""
        for program, level in ((STRINGS, 3), (BRASS, 1), (CHOIR, 2)):
            self.stem.add(0, soundfont(program, self.midi[program], LENGTH), level, hall=-8)


def big_drums(stem, when, gain=0., size=.6, seed=0, side=0.):
    stem.add(when, fx.drum(size, seed), gain, side, hall=-12)


def snare(stem, when, gain, hard=False):
    """A field drum, started early because its wires answer late."""
    turn = int(when * 8) % 2 + 1
    x = hit(VSCO, f'Percussion/Snare2-HitSN_v{9 if hard else 7}_rr{turn}_Sum.wav', -2)
    stem.add(when - .015, unit(brighten(x, 2000, 8)), gain, .15, hall=-11)


def anvil(stem, when, gain):
    stem.add(when, hit(VCSL, 'Idiophones/Struck Idiophones/Anvil/Anvil_Hit1_v3_rr1_Mid.wav', -5), gain, .4, hall=-9)


def gallop(stem, when, beats, gain=0.):
    """Hooves for drums: long, short-short, with a heavier fall on every other beat."""
    for i in range(beats):
        at = when + i * BEAT
        big_drums(stem, at, gain - 3 + 2 * (i % 2 == 0), .32, i, -.15)
        for k, off in enumerate((.25, .375)):
            big_drums(stem, at + off, gain - 8 + 2 * k, .1, 10 + i + k, .3 * (-1) ** k)
            snare(stem, at + off, gain - 8 + 2 * k)
        if i % 2:
            snare(stem, at, gain - 2, hard=True)
        else:
            anvil(stem, at, gain - 13)


def crash(stem, when, gain=0.):
    stem.add(when - .035, hit(VSCO, 'Percussion/cymbal-crash1_ff_rr1.wav', -1), gain - 5, -.2, hall=-12)


def swell(stem, when, gain=0.):
    """A cymbal that rolls up to a moment."""
    x = hit(VSCO, 'Percussion/susCymb1-cresc-Median_v1.wav')
    peak = np.argmax(np.abs(x).max(0)) / SR
    stem.add(when - peak, edges(x[:, :int(peak * SR)], .2, .03), gain - 12, .2, hall=-12)


def braam(band_, when, seconds, notes, gain=0.):
    """Low brass blown past its limit."""
    for midi in notes:
        for section in ('trombones', 'tuba') if midi < 50 else ('trombones', 'horns'):
            band_.play(section, when, midi, seconds, gain + 1, 127, .02, .5)
    t = clock(seconds + .5)
    torn = sum(2 * (440 * 2 ** ((m - 69 + d) / 12) * t % 1) - 1 for m in notes for d in (-.07, .08))
    torn = drive(unit(band(torn, 50, 900, 1)), 4) * curve(t, (0, 0), (.03, 1), (seconds, .5), (seconds + .5, 0))
    band_.stem.add(when, torn, gain - 13, hall=-9)


def music(stem):
    """The score, in the script's order."""
    band_ = Orchestra(stem)

    # 0:00 the plain: almost nothing, then the pencil lands at 0:05.
    stem.add(0, automate(fx.drone(15, 26, 1), (0, -40), (3, -10), (5, 0), (9, -8), (15, -14)), -21, hall=-14)
    for midi in (38, 45):
        band_.play('basses', .8, midi, 4.2, -14, 60, None, .1)
    swell(stem, 5, -3)
    stem.add(3.2, fx.riser(1.8, 21, (38, 45), .5), -20, hall=-14)
    for midi, start in ((38, 5.9), (45, 6.1), (50, 6.4), (57, 6.7)):  # looking up the shaft
        band_.play('horns', start, midi, 8.1 - start, -11, 70, .6, .6)
        band_.play('cellos', start, midi, 8.1 - start, -13, 70, .6, .6)
    band_.sing(6., (50, 57, 62), 1.9, -11, 'oh', .8, .8)

    # 0:08 the road: first strings; ten fortresses land on ten beats, one step higher each.
    for bar, chord in enumerate(('Dm', 'Dm', 'Bb', 'A')):
        band_.ostinato(8 + 2 * bar, 16 if bar < 3 else 8, .125, chord, -5 + 2 * bar, high=bar > 1)
    for i, midi in enumerate((50, 52, 53, 55, 57, 58, 60, 62, 64, 67)):
        at = 10 + i * BEAT
        band_.play('horns stac', at, midi, .4, -1 + .5 * i, 110)
        band_.play('trombones stac', at, midi - 12, .4, -2 + .5 * i, 110)
        band_.play('timpani', at, 38 if i < 8 else 45, 1., -5 + .6 * i)
    for midi in (57, 61, 64, 69):
        band_.play('violins trem' if midi > 60 else 'violas trem', 13., midi, 2., -8, 100, 1.2, .08)
    swell(stem, 15, -4)

    # 0:15 Apex: men's voices on two notes, then the eye opens at 0:18.
    big_drums(stem, 15, -4, .9, 3)
    stem.add(15, edges(hit(VSCO, 'Percussion/gongHit_mf.wav', -7)[:, :9 * SR], .002, 3), -12, hall=-10)
    stem.add(15, fx.drone(9, 26, 2), -19, hall=-14)
    for start, long, notes in ((15.1, 2.8, (38, 45, 50)), (18.2, 2.2, (39, 46, 50)),
                               (20.5, 1.8, (38, 45, 53)), (22.4, 1.5, (39, 46, 55))):
        band_.sing(start, notes, long, -5, 'oh', .5, .5)
        band_.play('basses', start, notes[0], long, -9, 80, .3, .4)
        band_.play('cellos trem', start, notes[1], long, -12, 80, .3, .4)
    braam(band_, 18, 1.2, (26, 38, 45, 51), 0)
    big_drums(stem, 18, -1, 1, 4)
    for start, midi in ((21., 38), (21.75, 39), (22.5, 41), (23.1, 39), (23.4, 42)):  # the other heads
        band_.play('trombones', start, midi, .6, -11 + 2 * (start - 21), 100, .1, .3)
        big_drums(stem, start, -14 + 2 * (start - 21), .7, int(start * 4))

    # 0:24 Instinct: glass, a shimmer, and one high voice.
    for midi, level in ((55, -13), (62, -14), (66, -15), (73, -17)):
        band_.play('violins trem' if midi > 60 else 'violas trem', 24.1, midi, 8.6, level, 60, .7, .5)
    glasses = (('glass1_D#4_Fast_1_main', 63, 62), ('glass2_F#4_Fast_1_Main', 66, 66),
               ('glass3_A#4_Fast_1_Main', 70, 69), ('glass4_D5_Fast_1_Main', 74, 73))
    for i, (name, recorded, wanted) in enumerate(glasses):
        x = hit(VCSL, f'Idiophones/Friction Idiophones/Wine Glasses/Sustains/Fast/{name}.wav', wanted - recorded)
        stem.add(24.2 + .1 * i, edges(x[:, :int(8.5 * SR)], .5, 1.5), -21, .4 * i - .6, hall=-6)
    thoughts = np.random.default_rng(3)
    for at in np.arange(24.25, 32.6, .125):  # thought to thought
        if thoughts.random() < .62:
            band_.play('glockenspiel', at, int(thoughts.choice((79, 81, 85, 86, 90, 93))), .8, thoughts.uniform(-10, -2), 80)
    line = ((24.6, 78), (26.2, 73), (27.4, 74), (28.5, 71), (29.7, 78), (31., 81), (31.9, 85), (33.2, 86))
    t = clock(8.8)
    pitch = curve(t, *[p for (a, m), (b, _) in zip(line, line[1:]) for p in ((a - 24.6, m), (b - 24.72, m))])
    alone = sing(pitch, 'oh', 5, woman=True, vibrato=.45, breath=.05) + .5 * sing(pitch, 'ah', 6, woman=True, breath=.05)
    stem.add(24.6, unit(alone) * curve(t, (0, 0), (.5, .8), (4.5, .7), (7.3, 1), (8.2, .9), (8.8, 0)), -15, -.1, hall=-1)

    # 0:33 one held note, all the way to the cut.
    for start, long in ((32.8, 6.6), (38.8, 6.3)):  # two bows
        for midi, level in ((74, -4), (86, -11)):
            band_.play('violins', start, midi, long, level + (start > 35) * 3, 70, .6, .6)
    whine = np.sin(2 * np.pi * np.cumsum(587.33 * (1 + curve(clock(8), (0, 0), (8, .009)))) / SR)
    stem.add(37, whine * curve(clock(8), (0, 0), (8, 1)), -23, hall=-8)
    stem.add(39, automate(fx.riser(6, 22, (26, 38), .4), (0, -8), (6, 0)), -15, hall=-14)

    # 0:49.3 the gates; a roll; the ride starts on the bar at 0:50.5.
    braam(band_, 49.3, 1.1, (26, 38, 45, 50), 2)
    band_.sing(49.3, (50, 57, 62, 69), 1., 1, attack=.05)
    for i in range(18):
        big_drums(stem, 49.6 + i * .05, -20 + .75 * i, .2, i, .3 * (-1) ** i)
        band_.play('timpani', 49.6 + i * .05, 45, .3, -20 + .8 * i, 110)
    swell(stem, 50.5)
    bars = [(50.5, 'Dm', 2), (52.5, 'Bb', 2), (54.5, 'F', 2), (56.5, 'A', 1.85)]
    for i, (at, chord, long) in enumerate(bars):
        bass, middle = CHORDS[chord]
        crash(stem, at, 2 * (i == 0))
        big_drums(stem, at, 0, 1, i)
        band_.ostinato(at, int(long * 8), .125, chord, -3, high=True)
        gallop(stem, at, int(long / BEAT + .5), -1)
        band_.sing(at, (bass + 12 if bass < 34 else bass, *middle[1:]), long - .05, -3 + .7 * i, attack=.08, release=.2)
        for midi in ((bass if bass > 27 else 38), middle[0]):
            band_.play('trombones', at, midi, long - .1, -2, 115, .04)
        band_.play('tuba', at, bass + 12 * (bass < 30), long - .1, -2, 115, .04)
    theme = [(0, 2, 62), (2, 1.5, 69), (3.5, .5, 67), (4, 2, 65), (6, 1, 62), (7, .5, 64), (7.5, .5, 65),
             (8, 2, 69), (10, 1.5, 72), (11.5, .5, 70), (12, 1, 69), (13, 1, 73), (14, 1.6, 76)]
    for beat, long, midi in theme:
        at, seconds = 50.5 + beat * BEAT, long * BEAT
        band_.play('horns', at, midi, seconds, 3, 120, .03, .15)
        band_.play('horns', at, midi - 12, seconds, -1, 120, .03, .15)
        band_.play('trumpets', at, midi, seconds, 1, 115, .02, .15)
        band_.play('violins', at, midi + 12, seconds, 1, 115, .04, .15)
        band_.midi[BRASS].append((at, seconds, midi, 115))

    # 0:58.5 three words, three chords, each cut short; the ride breaks in between.
    for at, chord, top in zip(WORDS, ('Dm', 'Eb', 'A'), (74, 75, 76)):
        band_.tutti(at, .6, chord, top, 2)
        crash(stem, at, 2)
    for at, beats, chord in ((59., 2.74, 'Gm'), (61., 2.74, 'A'), (63., 1, 'A')):
        band_.ostinato(at, int(beats * 4), .125, chord, 0, high=True)
        gallop(stem, at, int(beats + .3), 0)
        band_.sing(at, CHORDS[chord][1], beats * BEAT, -1, attack=.06, release=.1)
        for i, midi in enumerate(CHORDS[chord][1][:3]):
            band_.play('horns', at + i * BEAT / 2, midi + 12, beats * BEAT - i * BEAT / 2, 0, 120, .03, .1)

    # 1:03.5 three fortresses in one heartbeat, and a breath before the citadel.
    band_.tutti(63.5, 1.1, 'Dm', 81, 1)
    crash(stem, 63.5, 3)
    for i in range(3):
        big_drums(stem, 63.5 + .09 * i, 1, 1 - .1 * i, i, (0, -.5, .5)[i])
    for i in range(22):
        band_.play('timpani', 64.7 + i * .05, 45, .3, -19 + .8 * i, 110)
        big_drums(stem, 64.7 + i * .05, -21 + .7 * i, .2, i, .3 * (-1) ** i)
    stem.add(64.1, fx.riser(1.7, 23, (45, 52, 57), 1), -11, hall=-14)
    swell(stem, FLIPS[0], 2)

    # 1:05.8 the choir climbs a step with every change of flag.
    steps = zip(FLIPS, (*FLIPS[1:], 72.), ('Dm', 'C', 'F', 'Gm', 'A'), (74, 76, 77, 79, 81))
    for i, (at, after, chord, top) in enumerate(steps):
        long = after - at
        band_.tutti(at, long - .06, chord, top, -1 + .6 * i)
        band_.ostinato(at, 12, long / 12, chord, -2 + .5 * i, high=True)
        crash(stem, at, i / 2)
        big_drums(stem, at, 0, 1, i)
        for k in range(1, 6):
            big_drums(stem, at + k * long / 6, -7 + .5 * i + (k == 3) * 3, .3, 20 + k, .3 * (-1) ** k)
            snare(stem, at + k * long / 6, -7 + i + (k == 3) * 5, hard=k == 3)

    # 1:12 slow motion: half the pulse, a scale that climbs faster and faster to one note.
    climb = [(72., 'Dm', 74), (73.2, 'C', 76), (74.3, 'Bb', 77), (75.2, 'Gm', 79), (76., 'F', 81), (76.6, 'Gm', 82),
             (77.1, 'C', 84), (77.5, 'A', 85), (78., None, 86)]
    big_drums(stem, 72, 1, 1, 5)
    for i, ((at, chord, top), (after, *_)) in enumerate(zip(climb, climb[1:])):
        bass, middle = CHORDS[chord]
        long, level = after - at, -9 + 1.2 * i
        band_.sing(at, (*middle[1:], top - 12, top), long, level + 1, attack=.15, release=.35)
        for section, midi in (('violins', top), ('violins trem', top - 12), ('violas trem', middle[3]), ('cellos', middle[0]),
                              ('basses', bass if bass > 27 else 38), ('horns', middle[1]), ('horns', middle[2]), ('horns', top - 24)):
            band_.play(section, at, midi, long, level, 90 + 4 * i, .12, .3)
        if i > 2:
            for section, midi in (('trumpets', top - 12), ('trombones', middle[0]),
                                  ('trombones', bass + 12 * (bass < 34)), ('tuba', bass + 12 * (bass < 30))):
                band_.play(section, at, midi, long, level - 1, 110, .08, .2)
        band_.midi[STRINGS] += [(at, long, m, 60 + 7 * i) for m in (*middle, top)]
        band_.play('timpani', at, 38, 1, -8 + i, 110)
        big_drums(stem, at, -10 + 1.2 * i, .8, i)
    for i, at in enumerate(75. + 3 * (np.arange(44) / 44) ** .75):
        big_drums(stem, at, -24 + .42 * i, .2, i, .35 * (-1) ** i)
    stem.add(74, fx.riser(4, 24, (38, 50, 57), 1), -9, hall=-14)
    swell(stem, 78, 3)

    # 1:18 one note in every octave, until 1:19.5 cuts it off.
    band_.tutti(78, 1.7, 'D5', 86, 3)
    for midi in (62, 74):
        band_.play('trumpets', 78, midi, 1.7, 2, 125, .02)
        band_.play('horns', 78, midi, 1.7, 2, 125, .02)
        band_.play('bells', 78, midi, 2, 2, 120)
    crash(stem, 78, 4)
    for i in range(30):
        band_.play('timpani', 78 + i * .05, 38, .3, -9 + .3 * i, 115)
    band_.finish()


def effects(stem, cues):
    """The world's own sounds; every big hit is also a cue."""
    # 0:00 to 0:15, the plain and the road.
    stem.add(0, automate(fx.wind(15, 1), (0, -30), (1.2, 0), (4.6, 2), (5.2, -4), (8, -6), (15, -14)), -15, hall=-20)
    stem.add(2.9, fx.groan(2.3, 2), -10, -.1, hall=-12)
    blow(stem, cues, 5, 'pencil tip lands', fx.impact(1, 1), 0, hall=-9)
    dust = band(fx.whoosh(1.6, 3, 150, 2600)[:, ::-1], 120)
    stem.add(5.02, dust, -11, hall=-12)
    stem.add(8, fx.tearing_stone(6.6, 4), -8, hall=-15)
    for i in range(10):
        side = -.8 + 1.6 * (i * 7 % 10) / 9
        blow(stem, cues, 10 + i * BEAT, f'fortress {i + 1} of 10 stands up', fx.stone_thud(40 + i, i), -9 + .4 * i, side, hall=-10)

    # 0:15, Apex breathes.
    for at, long, inward, level in ((15.3, 1.3, True, -15), (16.7, 1.3, False, -12),
                                    (19.8, 1.1, True, -23), (21.1, 1.6, False, -21)):
        stem.add(at, fx.bellows(long, int(at * 10), inward), level, hall=-10)
    blow(stem, cues, 18, "Apex's eye opens", fx.impact(.7, 5), -7, hall=-9)
    stem.add(18.02, fx.roar(1.3, 6), -8, hall=-8)
    stem.add(23.35, fx.roar(.9, 7, 46), -9, .2, hall=-9)

    # 0:24, Instinct sparks.
    stem.add(24, automate(fx.current(9, 8), (0, 0), (2.8, -3), (7.5, -5), (9, -30)), -19, hall=-16)
    blow(stem, cues, 24, 'cut to Instinct', fx.zap(.6, 9), -5, hall=-9)
    rng = np.random.default_rng(10)
    for i, at in enumerate((24.7, 25.1, 25.9, 26.4, 27.9, 29.9, 31.6, 31.9, 32.3)):
        stem.add(at, fx.zap(rng.uniform(.2, .5), 11 + i), rng.uniform(-16, -9), rng.uniform(-.9, .9), hall=-7)
    for at in (28.3, 30.2, 31.5):  # a glass soldier stands up
        stem.add(at, fx.glass_rain(1.3, 26, int(at * 10))[:, ::-1], -21, rng.uniform(-.6, .6), hall=-8)
        stem.add(at + 1.25, fx.shard(int(at * 10)), -17, rng.uniform(-.6, .6), hall=-6)
        cues.append(dict(name='glass soldier stands', start=at + 1.25))

    # 0:33, nobody moves.
    stem.add(33, automate(fx.wind(12, 12, 250, 1100), (0, -8), (3, 0), (12, -4)), -25, hall=-20)
    beats = [33.9]
    while beats[-1] < 43:
        beats.append(beats[-1] + .85 * 1.105 ** len(beats))
    for at in beats:
        stem.add(at, fx.heartbeat(), -9, hall=-20)
        cues.append(dict(name='heartbeat', start=at))
    corner = [(36., fx.snap(31), -24), (36.12, fx.snap(32), -21), (36.31, fx.snap(33), -26)]
    link = 'Idiophones/Struck Idiophones/Anvil/Anvil_Hit1_v1_rr1_Mid.wav'
    watchers = [(39.7, 'Strategic folds the map', [(0, fx.snap(34), -20), (.22, fx.snap(35), -18), (.4, fx.snap(36), -22)]),
                (41., 'Careful pulls in its head', [(0, fx.groan(1.2, 13), -20)]),
                (42.3, 'Aggressive strains at the chains',
                 [(.1, fx.roar(.8, 14, 60), -22), *((d, hit(VCSL, link, 2 + k), -27 + k % 2 * 3)
                                                    for k, d in enumerate((0, .07, .16, .31, .37)))]),
                (43.6, 'Atlas and ten burning futures', [(0, effect('ambi_glass_rub', -5)[:, :int(1.4 * SR)], -24)])]
    for at, x, level in corner:
        stem.add(at, x, level, .5, hall=-14)
    for start, name, sounds in watchers:
        cues.append(dict(name=name, start=start, suggested=True))
        for at, x, level in sounds:
            stem.add(start + at, edges(x, .002, .1), level, hall=-9)

    # 0:49.3, the charge.
    blow(stem, cues, 49.3, 'gates burst', fx.impact(1, 18), 1, hall=-9)
    stem.add(49.3, fx.slam(19), -4, hall=-9)
    for i in range(9):  # splintering beams
        stem.add(49.33 + .05 * i ** 1.3, fx.stone_thud(60 + i, 5 + 2 * i), -10 - i, rng.uniform(-.8, .8), hall=-10)
    stem.add(49.4, fx.roar(2., 20), -5, hall=-9)
    stem.add(49.5, fx.crowd_shout(2.2, 21), -12, hall=-9)
    stem.add(49.6, automate(fx.charge(15.6, 22), (0, -14), (1.5, 0), (7, 2), (15, 0), (15.6, -20)), -11, hall=-18)
    stem.add(54.3, fx.roar(1.8, 23, 44), -10, -.3, hall=-9)

    # 0:57, one for one; three words.
    for i, at in enumerate(np.sort(rng.uniform(57, 65, 58))):
        stem.add(at, fx.burst(70 + i % 14), rng.uniform(-18, -9), rng.uniform(-.9, .9), hall=-12)
    for i, at in enumerate((57.6, 59.2, 59.7, 61.15, 61.6, 62., 63.1, 63.3)):
        stem.add(at, fx.zap(rng.uniform(.25, .5), 90 + i), -10, rng.uniform(-.8, .8), hall=-8)
    for i, (at, words) in enumerate(zip(WORDS, ('NO HUMANS.', 'NO MERCY.', 'TEN CIRCLES.'))):
        blow(stem, cues, at, f'card: {words}', fx.slam(24 + i), 1, hall=-12)
    blow(stem, cues, 63.5, 'three fortresses turn red', fx.impact(1, 27), 0, hall=-8)
    stem.add(63.5, fx.glass_rain(2, 40, 28), -13, hall=-8)

    # 1:05.8, the citadel; blue answers with glass, red with a roar.
    stem.add(65, automate(fx.charge(7.2, 29), (0, -20), (1, 0), (7, 0), (7.2, -30)), -12, hall=-18)
    for i, at in enumerate(FLIPS):
        blow(stem, cues, at, f'banners turn {"blue" if i % 2 else "red"}', fx.impact(.6, 30 + i), -3, hall=-9)
        stem.add(at - .35, fx.whoosh(.35, 35 + i), -14, (-1) ** i * .5, hall=-14)
        if i % 2:
            stem.add(at, fx.zap(.5, 100 + i), -8, .3, hall=-8)
            stem.add(at, fx.glass_rain(1.2, 30, 40 + i), -15, hall=-8)
        else:
            stem.add(at + .05, fx.roar(1., 45 + i, 44), -11, -.3, hall=-9)

    # 1:12, the leap, the rain of glass, the last bolt, the light.
    blow(stem, cues, 72, 'Apex leaps', fx.impact(.8, 50), -4, hall=-8)
    stem.add(72, automate(fx.glass_rain(6.2, 34, 51), (0, 0), (6, 3)), -13, hall=-5)
    stem.add(72.2, automate(fx.wind(6, 52, 90, 500), (0, 0), (6, 6)), -19, hall=-16)
    stem.add(76.9, unit(np.stack([fx.zap(1.15, 53), fx.zap(1.15, 54)])[:, ::-1]), -7, hall=-9)
    blow(stem, cues, 78, 'they meet', fx.impact(1, 55), 1, hall=-8)
    stem.add(78, fx.slam(56), -3, hall=-10)
    light = unit(band(np.random.default_rng(57).standard_normal((2, int(1.6 * SR))), 900, 9000, 1))
    stem.add(78, light * curve(clock(1.6), (0, .15), (1.5, 1)) ** 1.5, -10, hall=-12)
    cues.append(dict(name='cut to white and silence', start=79.5))


def silences(stem, cues):
    """What is heard while everything else is silent: before the charge, and after the end."""
    # 0:45, thin air; a foot, a crack, black, one breath in.
    stem.add(45, edges(fx.room_tone(4.3, 60), .2, .1), -48)
    stem.add(45.5, fx.scrape(.75, 15), -9, .2, room=-12)
    blow(stem, cues, 46.5, 'the ground cracks', fx.crack(.75, 16), -5, room=-10, hall=-16)
    stem.add(47.8, fx.bellows(1.15, 17, True), -9, room=-12, hall=-20)
    cues += [dict(name='silence', start=45., end=49.3), dict(name='every eye opens, breath in', start=47.8, end=48.95)]

    # 1:20, the real, small, quiet thing.
    stem.add(79.9, edges(fx.room_tone(LENGTH - 79.9, 58), .6, .01), -43)
    blow(stem, cues, 82, 'tiny tick: the circle turns red', fx.tick(0, .15), -14, .05, room=-10)
    for i, (start, long) in enumerate(fx.handwriting(2.4)):
        at = 85.2 + start
        stem.add(at, fx.stroke(long, 300 + 3 * i), -13, -.4 + .8 * start / 2.4, room=-12)
        cues.append(dict(name='pencil stroke of GRAPHITE', start=at, end=at + long))
    blow(stem, cues, 88.15, 'pencil hits the paper', fx.pencil_falls(), -8, .35, room=-10)
    rolling = fx.pencil_rolls(1.25)
    side = curve(clock(1.25), (0, .35), (1.25, 1))
    stem.add(88.4, rolling * np.stack([1 - side, side]) * 1.4, -9, room=-12)
    cues.append(dict(name='pencil rolls out', start=88.4, end=89.65))


def narrator(stem, cues):
    """Place every phrase; the last one is said in the small room, close by."""
    for start, text, speed, gain in LINES:
        x = speak(text, speed)
        far = dict(room=-26) if start > 80 else dict(room=-18, hall=-15)
        stem.add(start, x, gain, **far)
        cues.append(dict(name=text, start=start, end=start + len(x) / SR, voice=True))


def make():
    spaces = {'room': space(.4, .007, .6, 1), 'hall': space(3.4, .035, .75, 3)}
    score, world, quiet, voice = (Stem(LENGTH, spaces) for _ in range(4))
    cues = []
    narrator(voice, cues)
    music(score)
    effects(world, cues)
    silences(quiet, cues)
    said = voice.render()
    depth = curve(np.arange(said.shape[1]) / SR, (49, 5), (50, 11), (55, 11), (60, 8.5))  # deepest in the charge
    cuts = SILENT + CUT_SHORT
    end_at(cues, cuts)
    stems = {
        'music': duck(silence(brighten(score.render(), 3000, 5), *cuts), said, depth),
        'effects': duck(silence(world.render(), *cuts), said, depth) + quiet.render(),
        'voice': said,
    }
    master('first-move', stems, -14)
    return cues
