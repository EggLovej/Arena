"""The sound effects, each a function that returns one sound: some built from nothing, some
layered with recordings. Each peaks near full scale; the scores set how loud it is."""
import numpy as np
from scipy.signal import lfilter

from kit import SR, band, clock, curve, db, drive, edges, hz, noise, pan, sweep, unit
from orchestra import VCSL, VSCO, choir, effect, hit

DRUM = 'Percussion/BDrumNewhit_v{}_rr{}_Sum.wav'


def strike(modes, seconds, seed, contact=.002, grit=.3):
    """Something struck: its (Hz, decay, level) modes ring after a short noise of contact."""
    rng = np.random.default_rng(seed)
    t = clock(seconds)
    ring = sum(level * np.sin(2 * np.pi * f * rng.uniform(.99, 1.01) * t) * np.exp(-t / decay)
               for f, decay, level in modes)
    return edges(unit(ring + grit * band(rng.standard_normal(len(t)), 900) * np.exp(-t / contact)), .0003, .01)


def scatter(seconds, rate, seed, spread=.8):
    """Random impulses, rate per second (one number or one per sample), of very uneven strength."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    return (rng.random(n) < np.asarray(rate) / SR) * rng.lognormal(0, spread, n) * rng.choice([-1, 1], n)


def layers(seconds, *parts):
    """Stack sounds, each given as (start, gain in dB, sound), into one stereo sound at full level."""
    out = np.zeros((2, int(seconds * SR)))
    for start, gain, x in parts:
        i = int(start * SR)
        x = np.atleast_2d(x)[:, :out.shape[1] - i]
        out[:, i:i + x.shape[1]] += x * db(gain)
    return edges(unit(out), .0003, .02)


# --- a desk at night

def room_tone(seconds, seed=1):
    """The air of a small quiet room."""
    air = np.stack([noise(seconds, seed + c) for c in range(2)])
    return unit(band(air, 60, 400, 1) + .25 * band(air, 400, 5000, 1))


def lamp_hum(seconds):
    """An old lamp on the mains: a hum at twice 50 Hz, its overtones, and a thin filament buzz."""
    t = clock(seconds)
    waver = 1 + .06 * band(noise(seconds, 3), None, 2, 1) * 60
    hum = sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in
              [(50, .3, 0), (100, 1, 1), (200, .5, 2), (300, .32, .5), (400, .16, 3), (500, .1, 1), (700, .06, 2)])
    buzz = band(np.maximum(0, np.sin(2 * np.pi * 100 * t)) ** 12 * noise(seconds, 4), 2500, 8000)
    return unit((hum + .25 * buzz) * waver)


def lamp_click(on=True):
    """A metal toggle: the spring gives, the contact snaps, the lamp's shade answers."""
    high = 1.08 if on else .92
    spring = strike([(1900 * high, .004, 1), (3300 * high, .003, .8), (5200, .002, .6)], .05, 5)
    snap = strike([(620 * high, .012, .6), (1450 * high, .009, 1), (2700 * high, .007, .9), (4600, .004, .7),
                   (7300, .003, .4)], .2, 6, grit=.8)
    shade = strike([(310, .06, .5), (883, .09, .25), (1610, .07, .16), (2440, .05, .1)], .5, 7, grit=0)
    base = strike([(95, .03, 1), (170, .025, .7)], .3, 8)
    return layers(.6, (0, -9, spring), (.055, 0, snap), (.055, -10, shade), (.055, -5, base))


def graphite(speed, seed):
    """Pencil on paper moving at speed (one value per sample, 0 to about 1).

    The lead catches on fibres: a crackle whose rate, level and pitch rise with speed,
    heard through the pencil's own wood and, faintly, the desk below.
    """
    seconds = len(speed) / SR + 1e-9
    catches = scatter(seconds, 9000 * speed, seed, .5)[:len(speed)]
    grain = np.exp(1.5 * unit(band(noise(seconds, seed + 1), 15, 240, 1))[:len(speed)])
    rub = (catches + .5 * noise(seconds, seed + 2)[:len(speed)]) * grain * speed ** 1.3
    body = (band(rub, 900, 2100, 1) + 1.1 * band(rub, 2600, 4800, 1) + .8 * band(rub, 5200, 11000, 1)
            + .9 * band(rub, 220, 520, 1))
    return drive(unit(band(body, None, 7500, 1)), 2.5)


def stroke(seconds, seed, turns=0):
    """One pencil stroke, touch to lift; with turns, a circle whose sound sways as it goes round."""
    t = clock(seconds)
    x = t / seconds
    speed = (np.sin(np.pi * np.clip(x, 0, 1) ** .8) ** .55) * (1 - .35 * np.cos(4 * np.pi * turns * x) * bool(turns))
    touch = strike([(1150, .006, .6), (2900, .004, .8), (190, .02, 1)], .06, seed)
    return layers(seconds + .06, (0, 0, graphite(speed, seed)), (0, -6, touch))


# How long each stroke of G R A P H I T E takes, against the others.
LETTERS = [(1.6, .7), (1, .9, 1), (.9, .9, .6), (1, 1), (1, 1, .6), (1,), (.8, 1), (1, .5, .5, .6)]


def handwriting(seconds):
    """When each pencil stroke of GRAPHITE starts and how long it lasts, spread over seconds."""
    beats, now = [], 0
    for letter in LETTERS:
        for length in letter:
            beats.append((now, length))
            now += length + .35
        now += .45
    scale = seconds / (now - .8)
    return [(start * scale, length * scale) for start, length in beats]


def ink_drop(low):
    """A drop of ink: a tap on paper, the bubble's rising note, then the soft fizz of soaking in."""
    t = clock(1.6)
    f = 170 if low else 620
    note = np.sin(2 * np.pi * np.cumsum(f * (1 + .9 * (1 - np.exp(-t / .03)))) / SR) * np.exp(-t / (.07 if low else .045))
    second = np.sin(2 * np.pi * np.cumsum(1.5 * f * (1 + 1.2 * (1 - np.exp(-t / .02)))) / SR) * np.exp(-t / .03)
    tap = strike([(260, .015, 1), (900, .006, .5)], .1, 11 + low)
    soak = band(scatter(1.6, 2600 * np.exp(-t / .45), 13), 2500, 9000) * np.minimum(1, t / .1)
    bloom = np.sin(2 * np.pi * (48 if low else 72) * t) * np.minimum(1, t / .05) * np.exp(-t / .4)
    return layers(1.6, (0, -8, tap), (.012, 0, edges(note)), (.075, -9, edges(second)), (.03, -22, unit(soak)),
                  (0, -7 if low else -14, bloom))


def tick(tock, close):
    """One beat of a clock's escapement, dry; close (0 to 1) adds the case, the desk and the spring."""
    f = .86 if tock else 1
    pin = [(2150 * f, .005, .8), (3420 * f, .004, 1), (5700 * f, .003, .7), (8800, .002, .3)]
    case = strike([(410 * f, .022, 1), (790 * f, .016, .8), (1240 * f, .01, .5)], .2, 23)
    desk = strike([(62, .07, 1), (118, .05, .8), (205, .03, .5)], .4, 24)
    spring = strike([(1890, .16, .5), (2874, .12, .4), (4411, .09, .3)], .5, 25, grit=0)
    return layers(.6, (0, -7, strike(pin, .05, 20 + tock)), (.009, 0, strike(pin, .05, 22, grit=.6)),
                  (.016, -11, strike(pin, .04, 26)), (.009, -10 + 7 * close, case),
                  (.009, -30 + 27 * close, desk), (.012, -34 + 12 * close, spring))


def tap(seed, weight=.5):
    """A pencil's end on a wooden desk."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(.93, 1.07)
    wood = strike([(980 * f, .011, 1), (2350 * f, .007, .8), (4300 * f, .004, .5)], .08, seed, grit=.5)
    desk = strike([(128, .035, 1), (236 * f, .028, .8), (415 * f, .018, .5)], .25, seed + 1)
    return layers(.25, (0, 0, wood), (0, -14 + 14 * weight, desk))


def snap(seed):
    """A sheet of paper pulled tight: a crack, its ragged tail, and the sheet's own boom."""
    t = clock(.3)
    ragged = scatter(.3, 12000 * np.exp(-t / .014), seed)
    crack = band(ragged + .3 * noise(.3, seed) * np.exp(-t / .008), 1100, 12000, 1)
    sheet = strike([(210, .03, 1), (340, .025, .8), (560, .014, .5)], .3, seed + 1)
    return layers(.3, (0, 0, edges(unit(crack), .0005)), (0, -7, sheet),
                  (0, -9, hit(VCSL, 'Idiophones/Struck Idiophones/Slapstick/slapstick_rr{}.wav'.format(seed % 3 + 1))))


def drum(size, seed=0):
    """A low drum. size 0 is a skin on a table, 1 a drum the size of a house."""
    seconds = 1 + 3.5 * size
    t = clock(seconds)
    low = 41 + 16 * (1 - size)
    skin = np.sin(2 * np.pi * np.cumsum(low * (1 + 1.6 * np.exp(-t / .035))) / SR) * np.exp(-t / (.09 + .8 * size ** 1.5))
    rumble = band(noise(seconds, seed + 30), 35, 160, 1) * np.exp(-t / (.1 + .5 * size))
    beater = band(noise(seconds, seed + 31), 300, 3500, 1) * np.exp(-t / .007)
    punch = np.sin(2 * np.pi * np.cumsum(3 * low * (1 + np.exp(-t / .02))) / SR) * np.exp(-t / (.07 + .1 * size))
    real = hit(VSCO, DRUM.format(int(3 + 4 * size), seed % 2 + 1), -4 * size)
    real = real * np.exp(-np.arange(real.shape[1]) / SR / (.12 + 1.5 * size ** 1.5))
    return layers(seconds, (0, 0, drive(edges(skin + .6 * unit(rumble)), 2.6)), (0, 1, real),
                  (0, -4, edges(punch)), (0, -11, unit(beater)))


def stamp(weight):
    """A rubber stamp on a desk; weight 0 to 1 takes it from office to verdict."""
    t = clock(.2)
    handle = strike([(720, .012, 1), (1510, .009, .7), (2600, .006, .4)], .1, 41)
    slap = band(noise(.2, 42), 400, 6000, 1) * np.exp(-t / .018)
    desk = strike([(78, .1, 1), (131, .08, 1), (222, .06, .8), (390, .035, .5)], .6, 43)
    box = hit(VCSL, 'Idiophones/Struck Idiophones/Cajon/Cajon_hit1_fff_rr1.wav', -5 - 4 * weight)
    rattle = strike([(1320, .02, .6), (2110, .018, .5), (3700, .012, .4)], .15, 44)
    return layers(3 + 1.5 * weight, (0, -6, handle), (.004, -3, edges(unit(slap), .0005)), (.004, -2, box),
                  (.004, 0, drive(desk, 2 + 3 * weight)), (.05, -18, rattle), (.004, -14 + 14 * weight, drum(.2 + .7 * weight, 45)))


# --- a world of graphite

def wind(seconds, seed, low=180, high=900):
    """Gusts that rise and fall at their own pace, different in each ear."""
    out = []
    for c in range(2):
        turns = np.arange(0, seconds + 1.7, 1.7)
        gust = np.interp(clock(seconds), turns, np.random.default_rng(seed + c).uniform(0, 1, len(turns)))
        out.append(sweep(noise(seconds, seed + 5 + c), low * (high / low) ** gust, .7) * (.25 + gust))
    return unit(np.stack(out))


def creak(seconds, seed, rate, beams):
    """Wood that sticks and slips rate times a second (per sample), heard through beams of (Hz, level)."""
    rng = np.random.default_rng(seed)
    wander = 1 + .5 * unit(band(noise(seconds, seed), None, 5, 1))
    slips = np.diff(np.floor(np.cumsum(rate * wander) / SR), prepend=0) * rng.uniform(.3, 1, len(rate))
    slips = np.convolve(slips, np.exp(-clock(.004) / .0009))[:len(rate)]
    return unit(sum(a * unit(band(slips, f / 1.05, f * 1.05, 1)) for f, a in beams))


def groan(seconds, seed):
    """Timber the size of a mountain giving way: long beams, smaller ones answering, a deep rub."""
    x = clock(seconds) / seconds
    swell = np.sin(np.pi * x) ** .6
    great = creak(seconds, seed, curve(x, (0, 9), (.4, 34), (.75, 19), (1, 5)),
                  [(74, 1), (131, 1), (236, .9), (389, .8), (640, .5)])
    small = creak(seconds, seed + 1, curve(x, (0, 30), (.3, 75), (.55, 48), (.8, 88), (1, 25)),
                  [(410, 1), (735, 1), (1130, .8), (1900, .5), (2900, .25)])
    rub = hit(VSCO, 'Percussion/bassdrum_rub2_v1.wav', -7)
    return layers(seconds, (0, 0, great * swell), (0, -9, small * swell), (.1, -4, edges(rub, .2, .4)))


def impact(size=1., seed=0):
    """The big one: a falling sub, a huge drum, a gong, debris."""
    t = clock(6)
    sub = np.sin(2 * np.pi * np.cumsum(35 + 75 * np.exp(-t / .13)) / SR) * np.exp(-t / (1.1 * size))
    debris = band(scatter(6, 1500 * np.exp(-t / .5), seed + 50, 1.2), 300, 6000, 1) * np.exp(-t / .9)
    blast = band(noise(6, seed + 51), 70, 1800, 1) * np.exp(-t / .22)
    return layers(6, (0, -1, drive(edges(sub), 3)), (0, 0, drum(1, seed)), (0, -1, edges(unit(blast), .001)),
                  (.01, -9, unit(debris)), (0, -6, hit(VSCO, 'Percussion/gongHit_fff.wav', -5)),
                  (0, -2, effect('misc_cineboom')))


def tearing_stone(seconds, seed):
    """Rock ripped open along a road: grinding low noise, and breaks that come in bursts."""
    t = clock(seconds)
    rough = np.exp(1.6 * unit(band(noise(seconds, seed), 4, 30, 1)))
    grind = band(noise(seconds, seed + 1), 45, 420, 1) * rough
    burst = np.maximum(0, unit(band(noise(seconds, seed + 2), None, 5, 1))) ** 1.5
    breaks = band(scatter(seconds, 1600 * burst, seed + 3, 1.3), 250, 5000, 1)
    ear = unit(grind) + .7 * unit(breaks)
    swell = curve(t, (0, 0), (.12, 1), (.75 * seconds, .8), (seconds, 0))
    delay = int(.011 * SR)
    return np.stack([ear, np.pad(ear, (delay, 0))[:-delay]]) * swell


def stone_thud(seed, pitch):
    """A block of stone landing; pitch in semitones."""
    f = 2 ** (pitch / 12)
    ring = strike([(58 * f, .16, 1), (97 * f, .12, .9), (171 * f, .07, .7), (322 * f, .04, .5), (610 * f, .02, .3)], .9, seed)
    t = clock(.9)
    gravel = band(scatter(.9, 1800 * np.exp(-t / .12), seed, 1.1), 700, 7000, 1)
    return layers(.9, (0, 0, drive(ring, 2)), (.01, -13, unit(gravel)))


def bellows(seconds, seed, inward):
    """A chest like a forge: air drawn in, or let out with a rattle under it."""
    t = clock(seconds)
    x = t / seconds
    centre = curve(x, (0, 260), (1, 900)) if inward else curve(x, (0, 700), (.2, 560), (1, 170))
    air = unit(sweep(noise(seconds, seed), centre, .6)) + .3 * unit(sweep(noise(seconds, seed + 1), 3.1 * centre, .5))
    rattle = 1 + .6 * (not inward) * np.sign(np.sin(2 * np.pi * np.cumsum(24 + 5 * np.sin(5 * t)) / SR))
    shape = x ** 1.4 * np.minimum(1, (1 - x) / .06) if inward else np.minimum(1, x / .12) * (1 - x) ** 1.2
    return air * band(rattle, None, 200, 1) * shape


def roar(seconds, seed, low=38):
    """Apex: several throats at once, folded sub-tones and torn air, mouths opening then closing."""
    rng = np.random.default_rng(seed)
    t = clock(seconds)
    x = t / seconds
    out = np.zeros((2, len(t)))
    for i in range(4):
        jaw = curve(x, (0, .75), (.2, 1.25), (.65, 1.05), (1, .6)) * rng.uniform(.85, 1.2)
        jitter = unit(band(rng.standard_normal(len(t)), 6, 45, 1))
        cords = np.cumsum(low * rng.uniform(.9, 1.5) * jaw * (1 + .25 * jitter)) / SR % 1
        throat = (2 * cords - 1) * (1 + .7 * jitter) + .5 * rng.standard_normal(len(t)) * (cords < .4)
        voice = sweep(throat, 420 * jaw, .7) + .8 * sweep(throat, 1050 * jaw, .5) + .35 * band(throat, 2300, 5200, 1)
        out += pan(drive(unit(band(voice, 90)), 3), rng.uniform(-.7, .7))
    rub = hit(VSCO, 'Percussion/bassdrum_rub{}_v1.wav'.format(seed % 4 + 1), -9)
    return layers(seconds, (0, 0, unit(out) * np.minimum(1, x / .1) * (1 - x) ** .7), (0, -13, rub))


def zap(seconds, seed):
    """A bolt of lightning, close: torn-up buzz that jumps about, and the snap that starts it."""
    rng = np.random.default_rng(seed)
    t = clock(seconds)
    jump = np.repeat(rng.uniform(.5, 2, len(t) // 700 + 1), 700)[:len(t)]
    arc = 2 * (np.cumsum(110 * jump) / SR % 1) - 1
    flicker = np.repeat(rng.random(len(t) // 400 + 1) ** 2, 400)[:len(t)]
    buzz = band(np.sign(arc) * .4 + arc * rng.standard_normal(len(t)), 700, 9500, 1) * flicker
    first = band(rng.standard_normal(len(t)), 1500) * np.exp(-t / .004)
    return edges(unit(buzz) * np.exp(-3 * t / seconds) + 1.2 * unit(first), .0005, .02)


def current(seconds, seed):
    """The electric hum of a mind at work: detuned mains tones that flutter."""
    rng = np.random.default_rng(seed)
    t = clock(seconds)
    out = np.zeros((2, len(t)))
    for f in (55, 110, 110.7, 220.4, 330, 441, 660, 1322):
        flutter = 1 + .8 * unit(band(rng.standard_normal(len(t)), .5, 9, 1))
        out += pan(np.sin(2 * np.pi * f * t + 1.5 * np.sin(2 * np.pi * 100 * t)) * flutter / (f / 55) ** .55, rng.uniform(-.8, .8))
    crackle = band(scatter(seconds, 35, seed, 1.2), 2500, 12000)
    return unit(out) + .3 * unit(crackle)


def shard(seed, seconds=1.4):
    """A piece of glass touched or breaking."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(1700, 3600)
    return strike([(f * r * rng.uniform(.97, 1.03), rng.uniform(.08, .4) / r ** .7, 1 / r ** .6) for r in (1, 1.53, 2.32, 2.81, 3.6)],
                  seconds, seed, .001, .15)


def glass_rain(seconds, rate, seed):
    """Glass falling everywhere, small pieces near and far; rate is pieces per second."""
    rng = np.random.default_rng(seed)
    kinds = [shard(seed + i, .9) for i in range(12)]
    pieces = [(when, rng.normal(-14, 6), pan(kinds[rng.integers(12)], rng.uniform(-1, 1)))
              for when in rng.uniform(0, seconds - .5, int(rate * seconds))]
    return unit(layers(seconds, *pieces))


def heartbeat(size=1.):
    """Two soft thuds inside a chest."""
    t = clock(.7)
    lub, dub = (np.sin(2 * np.pi * np.cumsum(f * (1 + .7 * np.exp(-t / .02))) / SR) * np.minimum(1, t / .008) * np.exp(-t / .075)
                for f in (46, 57))
    return drive(layers(1, (0, 0, edges(lub)), (.27, -4, edges(dub))), 1.5 + size)


def scrape(seconds, seed):
    """A heavy foot of glass sliding over grit."""
    speed = np.sin(np.pi * clock(seconds) / seconds) ** .7
    grit = scatter(seconds, 2200 * speed, seed, 1.1)
    return unit(band(grit, 300, 1500, 1) + .7 * band(grit, 2400, 8000, 1) + .5 * band(noise(seconds, seed), 90, 260, 1) * speed)


def crack(seconds, seed):
    """A hairline running through stone: one hard break, then the line racing away to the right."""
    t = clock(seconds)
    run = band(scatter(seconds, curve(t, (0, 900), (.15, 260), (seconds, 15)), seed, 1.3), 900, 11000, 1)
    ping = np.sin(2 * np.pi * np.cumsum(520 + 2800 * np.exp(-t / .018)) / SR) * np.exp(-t / .05)  # as lake ice does
    first = strike([(170, .05, 1), (460, .03, 1), (1240, .016, 1), (3100, .008, .8), (6400, .004, .6)], seconds, seed, grit=1)
    side = curve(t, (0, .5), (.8 * seconds, 1))
    return first + .25 * edges(ping) + np.stack([1.4 - side, side + .2]) * unit(run) * .6 * np.exp(-t / (.5 * seconds))


def charge(seconds, seed):
    """Thousands of feet: a thunder of soft low blows with a clatter above it."""
    out = []
    for c in range(2):
        feet = lfilter([1], [1, -.9985], scatter(seconds, 95, seed + c, .7) * 12)
        clatter = band(scatter(seconds, 700, seed + 5 + c, 1.1), 800, 6500, 1)
        out.append(unit(band(feet * noise(seconds, seed + 9 + c), 40, 260, 1)) + .22 * unit(clatter))
    return unit(np.stack(out))


def burst(seed):
    """Two soldiers gone at once: a dull pop and a puff of charcoal dust."""
    t = clock(.8)
    pop = strike([(88, .05, 1), (190, .03, .8), (420, .015, .6)], .8, seed)
    dust = band(noise(.8, seed), 1200, 7000, 1) * np.minimum(1, t / .015) * np.exp(-t / .13)
    return pop + .35 * edges(unit(dust))


def whoosh(seconds, seed, low=200, high=3500):
    """Air rushing up to a hit: louder and brighter to the end, then gone."""
    x = clock(seconds) / seconds
    sides = [sweep(noise(seconds, seed + c), low * (high / low) ** (x ** 1.5), .6) for c in range(2)]
    return edges(unit(np.stack(sides)) * x ** 2.2, .01, .012)


def riser(seconds, seed, notes=(38, 45, 50), octaves=1.):
    """Tension: tones that climb by octaves, with a rush of air that quickens."""
    x = clock(seconds) / seconds
    t = clock(seconds)
    tones = sum(2 * (np.cumsum(hz(m + d + 12 * octaves * x ** 2)) / SR % 1) - 1 for m in notes for d in (-.08, .09))
    pulse = .55 + .45 * np.sin(2 * np.pi * np.cumsum(3 + 11 * x ** 2) / SR)
    bright = band(tones, 90, 700, 1) * (1 - x) + band(tones, 150, 5000, 1) * x
    return whoosh(seconds, seed) * .9 + edges(unit(bright * pulse) * x ** 1.8 * np.minimum(1, t / .1), .01, .012) * .6


def drone(seconds, midi, seed):
    """A low bed that never quite holds still."""
    rng = np.random.default_rng(seed)
    t = clock(seconds)
    out = np.zeros((2, len(t)))
    for step in (0, .07, 7, 12.05, 19.02):
        move = 1 + .5 * unit(band(rng.standard_normal(len(t)), None, .6, 1))
        tone = 2 * (np.cumsum(hz(midi + step) * (1 + .001 * move)) / SR % 1) - 1
        out += pan(band(tone, 28, 260 + 90 * step, 1) * move / (1 + step / 8), rng.uniform(-.6, .6))
    return unit(out)


def slam(seed):
    """Full-screen words: a steel door, a stamp and a crash in one."""
    return layers(6, (0, 0, impact(.6, seed)), (0, -3, stamp(1)),
                  (0, -7, hit(VCSL, 'Idiophones/Struck Idiophones/Anvil/Anvil_Hit1_v3_rr1_Mid.wav', -9)),
                  (0, -8, hit(VSCO, 'Percussion/cymbal-crash1_ff_rr{}.wav'.format(seed % 2 + 1), -2)))


def crowd_shout(seconds, seed):
    """An army's voices, far more shout than song, falling as they run past."""
    rng = np.random.default_rng(seed)
    return unit(sum(pan(choir(int(rng.integers(48, 66)), seconds, 'ah', 3, int(rng.integers(1 << 31)), .1, .5).mean(0),
                        rng.uniform(-1, 1)) for _ in range(9)))


# --- the actual size

def pencil_falls():
    """A pencil tips over on paper: the clack of its side, then two smaller bounces."""
    clack = [layers(.3, (0, 0, tap(90 + i, .6)), (.011, -5, tap(95 + i, .3))) for i in range(3)]
    return layers(.6, (0, 0, clack[0]), (.09, -10, clack[1]), (.15, -17, clack[2]))


def pencil_rolls(seconds):
    """A six-sided pencil rolling off, a soft click for every side, slowing down."""
    sides, now = [], 0
    while now < seconds - .1:
        x = now / seconds
        sides.append((now, -8 * x + (len(sides) % 6 == 0) * 3 - 6, tap(100 + len(sides), .35)))
        now += .042 + .07 * x ** 2
    t = clock(seconds)
    hush = unit(band(noise(seconds, 99), 250, 1800, 1)) * (1 - t / seconds)
    return layers(seconds, *sides, (0, -24, hush))
