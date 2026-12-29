"""The Standoff, 55 s: a desk, a clock and paper, close and dry, against real low end.

No melody and no narrator. Every time below comes from the script or is a cue for the picture.
"""
import numpy as np

import effects as fx
from kit import Stem, automate, blow, end_at, master, silence, space
from orchestra import VCSL, VSCO, hit

LENGTH = 55
LAMP_ON, LAMP_OFF = .6, 50.
CUTS = [10, 13, 16, 18.5, 20.5, 22]  # the clock is louder after each; at the last it stops
STAMPS = [40.5, 41.4, 42.3, 43.2, 44.1]
STOP = 45.
LOG = 'Percussion/LogDrum{}_MedM_v{}_rr{}_Sum.wav'
CAJON = 'Idiophones/Struck Idiophones/Cajon/Cajon_hit1_{}_rr{}.wav'


def drawing():
    """Pencil strokes (start, seconds, turns, side) that draw ten bases and seventeen roads by 0:04.8.

    The first are slow enough to follow; then more and more hands seem to draw at once.
    """
    rng = np.random.default_rng(4)
    starts = 1. + 3.6 * (np.arange(28) / 27) ** .7
    circles = {0, 2, 4, 7, 9, 12, 15, 18, 21, 25}
    for i, (start, after) in enumerate(zip(starts, starts[1:])):
        yield start, .9 * (after - start) * rng.uniform(.75, 1), int(i in circles), rng.uniform(-.8, .8)


def ticking(stem):
    """Half-second ticks from 0:10 to 0:22, each cut nearer: louder, deeper, drier."""
    for i, when in enumerate(np.arange(CUTS[0], CUTS[-1], .5)):
        near = sum(when >= c for c in CUTS[1:]) / 4
        stem.add(when, fx.tick(i % 2, near), -22 + 18 * near, .25 * (1 - near) * (-1) ** i,
                 room=-6 - 8 * near, dark=-22 + 6 * near)
        if near == 1:  # on the last cut the desk itself answers
            stem.add(when, fx.drum(.05, i), -12, room=-14)


def percussion(stem):
    """0:30 to 0:45: drums made of a desk. Eighths, then sixteenths, then around the stamps."""
    rng = np.random.default_rng(8)

    def taps(when, gain):
        stem.add(when, fx.tap(int(rng.integers(1000)), .4), gain + rng.normal(0, 1), rng.uniform(-.6, .6), room=-13)

    def wood(when, high, force, gain):
        stem.add(when, hit(VSCO, LOG.format('Hi' if high else 'Lo', force, int(rng.integers(1, 3))), -3), gain,
                 .35 if high else -.35, room=-11, dark=-20)

    def box(when, gain):
        stem.add(when, hit(VCSL, CAJON.format('fff', int(rng.integers(1, 3))), -5), gain, -.15, room=-14)

    def low(when, size, gain):
        stem.add(when, fx.drum(size, int(rng.integers(1000))), gain, room=-18, dark=-13)

    def paper(when, gain):
        stem.add(when, fx.snap(int(rng.integers(1000))), gain, rng.uniform(-.25, .25), room=-10, dark=-20)

    for step in range(20):  # 0:30, eighths at 120 beats a minute, a little fuller every bar
        when, beat, build = 30 + step / 4, step % 8, step / 20
        taps(when, (-6 if beat % 2 == 0 else -11) + 4 * build)
        if step >= 8:
            taps(when + .125, -15 + 5 * build)
        if beat in (0, 5):
            low(when, .3, -10 + 3 * build)
        if beat in (2, 6):
            paper(when, -5 + 3 * build)
        if beat in (3, 7) and step >= 4:
            wood(when, beat == 7, 2, -11 + 4 * build)
        if beat in (0, 4) and step >= 12:
            box(when, -10)
    for i, when in enumerate((34.5, 34.625, 34.75, 34.875)):
        wood(when, i % 2, 3, -13 + 2 * i)
    for step in range(40):  # 0:35, sixteenths: twice the notes, twice the drums
        when, beat, build = 35 + step / 8, step % 16, step / 40
        taps(when, (-5 if step % 4 == 0 else -10) + 3 * build)
        if step % 4 == 2:
            taps(when + .0625, -12 + 3 * build)
        if beat in (0, 3, 6, 8, 11, 14):
            low(when, .35 if beat in (0, 8) else .1, (-8 if beat in (0, 8) else -11) + 2 * build)
        if step % 8 == 4:
            paper(when, -2 + 2 * build)
        if step % 2 and beat not in (3, 11):
            wood(when, beat % 4 == 1, 3 if beat > 8 else 2, -12 + 5 * build)
        if step % 4 == 0:
            box(when, -8 + 2 * build)
    for step in range(20):  # 0:40.5, the gaps between the stamps fill up and press towards the stop
        when, spot, build = STAMPS[0] + .225 * step, step % 4, step / 20
        if spot:
            taps(when, -12 + 6 * build)
            taps(when + .1125, -15 + 7 * build)
            wood(when, spot == 2, 3, -14 + 8 * build)
        if spot == 3 or (build > .55 and spot):
            low(when, .15, -13 + 5 * build)
        if build > .75 and spot:
            paper(when + .1125, -13 + 4 * build)


def score():
    """Build the two stems and the list of cues."""
    spaces = {'room': space(.35, .006, .7, 1), 'dark': space(2.6, .03, .95, 2)}
    desk, effects, music = (Stem(LENGTH, spaces) for _ in range(3))  # the desk itself is never cut
    cues = [dict(name='lamp on', start=LAMP_ON), dict(name='lamp off', start=LAMP_OFF)]

    desk.add(0, fx.room_tone(LENGTH), -45)
    lit = fx.lamp_hum(LAMP_OFF - LAMP_ON)
    desk.add(LAMP_ON, automate(lit, (0, -30), (.15, 0), (4, -5), (21, -5), (21.6, 0), (25, 0), (29, -8),
                               (43, -8), (44.6, 5)), -40, room=-12)
    for when, on in ((LAMP_ON, True), (LAMP_OFF, False)):
        desk.add(when - .055, fx.lamp_click(on), -10, .1, room=-7, dark=-24)

    for i, (start, long, turns, side) in enumerate(drawing()):
        near = (3 * i % 7) / 6  # some strokes pass right by the microphone
        effects.add(start, fx.stroke(long, 60 + 3 * i, turns), -21 + 8 * near, side, room=-16 + 8 * (1 - near))
        cues.append(dict(name=f'draws {"circle" if turns else "road"}', start=start, end=start + long))

    for when, low, side in ((5.6, True, -.45), (8., False, .45)):
        effects.add(when, fx.ink_drop(low), -9, side, room=-9, dark=-14)
        cues.append(dict(name=f'{"red" if low else "blue"} ink drop', start=when))

    ticking(effects)
    cues += [dict(name='clock ticks, louder from here', start=a, end=b) for a, b in zip(CUTS, CUTS[1:])]
    bed = fx.drone(CUTS[-1] - 9, 26, 5)
    music.add(9, automate(bed, (0, -60), (1.5, -20), (7, -12), (11.5, -4), (13, 0)), -17, dark=-14)
    music.add(18.5, fx.riser(3.5, 6, (26, 33), .5), -20, dark=-16)

    # The first moves: one scratch, a second, then the drum.
    for when, long, side, seed in ((23.6, .42, .3, 71), (27., .55, -.25, 74)):
        effects.add(when, fx.stroke(long, seed), -9, side, room=-9, dark=-20)
    cues += [dict(name='scratch: Instinct sends 16', start=23.6), dict(name='scratch: Apex sends 10', start=27.)]
    music.add(26.1, fx.whoosh(2.2, 7, 60, 700), -21, dark=-10)
    blow(music, cues, 28.3, 'deep drum: Apex sends 68', fx.drum(1, 2), -1, room=-16, dark=-8)
    music.add(28.3, fx.impact(.8, 3), -9, dark=-14)

    percussion(music)
    music.add(29.4, automate(fx.drone(STOP - 29.4, 26, 9), (0, -40), (1.5, -8), (6, -4), (10.6, 0), (11, -6), (15.6, 4)), -25, dark=-14)
    music.add(37, fx.riser(3.5, 8, (38, 45), 1), -19, dark=-16)
    blow(music, cues, 33, 'mine taken', fx.drum(.7, 4), -5, room=-14, dark=-10)
    music.add(33, fx.snap(12), -4, room=-10, dark=-14)
    for i, when in enumerate((37.75, 38, 38.25)):  # three circles turn red
        blow(music, cues, when, f'circle {i + 1} of 3 turns red', fx.stamp(.3 + .1 * i), -5, (i - 1) * .5, room=-10, dark=-12)
    for i, when in enumerate(STAMPS):
        blow(effects, cues, when, f'stamp {i + 1}', fx.stamp(i / 4), -2 + 1.5 * i, (-1) ** i * .1, room=-12, dark=-20 + 3 * i)
        effects.add(when - .3, fx.whoosh(.3, 80 + i), -28 + 3 * i, room=-12)
    cues.append(dict(name='dead stop', start=STOP))
    desk.add(46, fx.ink_drop(True), -27, -.3, room=-9)

    for i, (start, long) in enumerate(fx.handwriting(2.2)):
        desk.add(50.8 + start, fx.stroke(long, 200 + 3 * i), -12, -.45 + .9 * start / 2.2, room=-11)
        cues.append(dict(name='pencil stroke of GRAPHITE', start=50.8 + start, end=50.8 + start + long))

    stops = (CUTS[-1], 23.5), (STOP, LENGTH + 1)  # the clock at 0:22, the drums at 0:45
    end_at(cues, stops)
    return {'effects': desk.render() + silence(effects.render(), *stops),
            'music': silence(music.render(), *stops)}, cues


def make():
    stems, cues = score()
    master('standoff', stems, -16)
    return cues
