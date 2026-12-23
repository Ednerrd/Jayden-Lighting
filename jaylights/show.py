"""The show engine: MusicState in, a FixtureState per light out.

Each section has its own look, like a lighting designer would program it:

  intro / groove  one of GROOVE_LOOKS, changing every 16 bars: pulse (kick pulse, two colours
                  swapping every bar, figure-8 movers), wave (colour wave rolling across the rig),
                  ping_pong (one light bouncing on the beat), center_out (beats ripple from the
                  middle, movers fan open and shut)
  breakdown       one calm look that follows the music: slow colour waves breathing with the level,
                  a gentle pulse only if the kick is still in, sparkles on real hi-hats, warming
                  toward white as a build gets close
  build           one of BUILD_LOOKS per build: chase, fill (outside in), stack (more pars join every bar), split
                  (halves trade), unison (whole rig breathes, colours roll). Steps speed up 1 per bar -> 1/32s with
                  the snare roll, colour drains PART way to white, movers aim up, no strobes, then BLACKOUT on the
                  last beat before the drop (pre-analyzed mode)
  drop            colour impact (pars + movers, no white wall, no strobes), then one of the DROP_STYLES (pump, chase, split,
                  strobe_hell, fan_blast, rainbow_chase, blackout_stabs, sweep,
                  half_time_heavy, crowd_sweep, ripple, color_bomb, flyout, ballyhoo). "auto" rotates a genre-suited
                  subset every 8 bars; Controls.drop_style locks one.

Genre flavour changes palettes and how hard it hits.

Audience facing: movers aim UP during builds and snap to aim AT THE CROWD on the drop impact
(aiming convention, see fixtures.py: negative dtilt = toward the audience, positive = up).
Blinders (kind "blinder") stay DARK for the whole show: no swell before the drop, no hit on the drop and
no snare / downbeat hits in any drop style (Edward asked, Dec 2026). The fixture kind, its warm-white colour
and the blinders flag are kept so they can come back as an opt-in.

Restraint + colour lock (from LD research, Dec 2026): each song gets ONE base hue; every section's palette is built
from it (groove: base + a neighbour 35 deg away, breakdown: a softer pair around it, drop: base + its complementary
accent), so colours never clash between sections. Grooves only feature about half the pars at full (the featured
half swaps every 8 bars), breakdowns light about a quarter of the rig (a slow spotlight drifting across it), intro
rises and outro fades. Builds start slow (one chase step per bar) and accelerate; the beat before a known drop
goes pitch black (PRE_DROP_GLOW). Movers move slowly outside drops and builds. The heaviest drop styles
(BIG_STYLES) are saved for the 2nd drop on, and each drop starts its rotation at a different look.
Second research pass (Gemini, Dec 2026): intro ~30%, builds ramp 10% -> 100%, the first drop is capped at 85% with
dedicated strobes saved for drop 2+ (auto style only), vocal breakdowns (no kick) nearly freeze the movers, drum
breakdowns bump odds/evens on the snare, hi-hat sparkles stay <= 25%, the outro steps down to dark over its last 20%.

Adaptive: the engine follows the music with two smoothed envelopes, `level` (loudness, ~1 beat) and `drive`
(how steady the kick is, ~2 beats). Groove looks only flash and bounce as hard as the drive allows; with no
kick they melt into a soft colour wave. Breakdowns have one calm look that breathes with the level, pulses
gently only if the kick is still in, and sparkles only on real hi-hats.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .fixtures import BLINDER, BLINDER_COLOR, DIMMER, MOVER, STROBE, WASH, Fixture, FixtureState, hsv, mix, wave
from .state import BREAKDOWN, BUILD, DROP, INTRO, OUTRO, MusicState

WHITE = (1.0, 1.0, 1.0)
WARM = (1.0, 0.75, 0.45)   # warm white / CTO, the colour a flyout fades to
BUILD_LOOKS = ("chase", "fill", "stack", "split", "unison")   # one per build, by section index (Controls.build_style locks one)
BUILD_WHITE = 0.55    # builds drain toward white only this far, stage 2 to BUILD2_WHITE (full white read as blinders)
BUILD2_WHITE = 0.7
STAGE1_TOP = 0.74   # a build with a stage 2 to come ramps up to here (16th-note chase, ~65% white) until stage 2 jumps past it

# hue sets (degrees). Each palette is a list of colours the looks pick from.
PALETTES = {
    "hot": [[0, 300], [330, 30], [280, 0], [0, 45], [300, 200]],
    "cool": [[220, 270], [190, 240], [260, 300], [170, 210]],
    "acid": [[100, 290], [80, 0], [120, 300], [0, 280]],
    "warm": [[30, 330], [15, 45], [340, 20], [40, 280]],
    "mixed": [[300, 180], [0, 220], [270, 30], [160, 320], [200, 60]],
    "melodic": [[180, 300], [190, 310], [200, 320]],   # cyan -> magenta (Seven Lions / Illenium / future bass)
}
# how far the 2nd colour sits from the song's base hue: (groove pair, drop accent). Melodic bass pairs cyan with
# magenta (120 deg) in every section; everything else uses a close neighbour (35) and a complementary drop accent.
PAIR_HUES = {"melodic": (120, 120)}
DEFAULT_PAIR = (35, 180)

GENRES = {
    #              bpm range        drop palette  calm palette  strobe  snare hits
    "auto":        ((90, 190),     "mixed",      "cool",       1.0,    0.8),
    "house":       ((115, 132),    "warm",       "cool",       0.6,    0.6),
    "progressive": ((118, 132),    "mixed",      "cool",       0.7,    0.6),
    "techno":      ((120, 150),    "cool",       "cool",       0.9,    0.7),
    "trance":      ((125, 145),    "mixed",      "cool",       0.9,    0.7),
    "dubstep":     ((134, 156),    "acid",       "cool",       1.0,    1.0),
    "trap":        ((125, 165),    "hot",        "cool",       1.0,    1.0),
    "dnb":         ((160, 182),    "acid",       "cool",       1.0,    0.9),
    "melodic":     ((128, 156),    "melodic",    "cool",       0.6,    0.6),
}


# Drop styles. The first beat of every drop is always the white impact; after that the
# style takes over. "auto" rotates through a genre-appropriate list every 8 bars (32 beats).
DROP_STYLES = ("pump", "chase", "split", "strobe_hell", "fan_blast", "rainbow_chase",
               "blackout_stabs", "sweep", "half_time_heavy", "crowd_sweep", "ripple", "color_bomb",
               "flyout", "ballyhoo")
DROP_ROTATION = {
    "auto":        ("pump", "chase", "ripple", "split", "fan_blast", "crowd_sweep", "ballyhoo", "color_bomb", "rainbow_chase", "sweep", "flyout"),
    "house":       ("pump", "crowd_sweep", "ballyhoo", "ripple", "rainbow_chase", "sweep", "color_bomb", "chase"),
    "progressive": ("sweep", "flyout", "crowd_sweep", "ripple", "rainbow_chase", "ballyhoo", "pump", "chase"),
    "techno":      ("pump", "crowd_sweep", "strobe_hell", "ripple", "chase", "blackout_stabs"),
    "trance":      ("sweep", "flyout", "crowd_sweep", "ripple", "ballyhoo", "rainbow_chase", "pump", "fan_blast"),
    "dubstep":     ("half_time_heavy", "strobe_hell", "crowd_sweep", "color_bomb", "blackout_stabs", "fan_blast"),
    "trap":        ("half_time_heavy", "blackout_stabs", "crowd_sweep", "color_bomb", "strobe_hell", "fan_blast"),
    "dnb":         ("fan_blast", "chase", "color_bomb", "strobe_hell", "pump"),
    "melodic":     ("flyout", "sweep", "crowd_sweep", "ballyhoo", "ripple", "fan_blast", "rainbow_chase", "color_bomb"),
}
# calmer sections rotate looks too: every 16 bars (64 beats), starting at a different look each section
BIG_STYLES = ("color_bomb", "strobe_hell", "blackout_stabs")   # saved for drop 2+ (auto rotation only)
DROP_OFFSET = 3       # each later drop starts its rotation this many looks further on
FEATURE_BEATS = 32    # groove: the featured half of the pars swaps every 8 bars
UNFEATURED = 0.45     # ...and the other half runs at this much
PRE_DROP_GLOW = 0.0   # the beat before a known drop: pitch black (Edward picked it over a 6% glow, Dec 2026)
INTRO_LEVEL = 0.35    # intro sits around 20-30% so the show has headroom (Gemini LD research, Dec 2026)
DROP1_CAP = 0.85      # the first drop of a song holds back: pars/movers capped, dedicated strobes saved for drop 2+
GROOVE_LOOKS = ("pulse", "wave", "ping_pong", "center_out")
LOOK_BEATS = 64
# strobes off: the whole rig shares one flash clock (_calm_flashes), so nothing in the room flashes faster than this
CALM_HZ = 2.0
CALM_JUMP = 0.1       # a rise in brightness bigger than this counts as a flash
CALM_RISE = 0.05      # between flashes a light may only creep up this much per second...
CALM_WINDOW = 0.03    # lights that jump this close together (s) count as one flash
CALM_ATTACK = 0.1     # how long (s) after that a flash may keep getting brighter
CALM_FADE = 0.5       # ...and a colour channel may only change this much per second
LEVEL_BEATS = 1.0   # time constant (beats) of the smoothed loudness envelope
DRIVE_BEATS = 2.0   # ...and of the kick drive (how steady the kick is): a kick that stops fades out over ~2 beats


def look_at(looks, section_index: int, section_beats: float) -> str:
    return looks[(section_index + int(section_beats // LOOK_BEATS)) % len(looks)]


def _hash01(a: int, b: int) -> float:
    """Repeatable 0..1 'random' number for (a, b), identical in engine.js (integers only)."""
    return ((a * 7919 + b * 104729) % 1009) / 1009.0


@dataclass
class Controls:
    master: float = 1.0
    blackout: bool = False
    strobe_enabled: bool = True
    max_strobe_hz: float = 10.0
    movement: float = 1.0     # 0 = movers stay home
    drop_style: str = "auto"  # "auto" (genre rotation) or one of DROP_STYLES to lock it
    blinders: bool = True     # False = audience blinders stay dark (independent of the strobe switch)
    build_style: str = "auto" # "auto" (a different look each build) or one of BUILD_LOOKS


class ShowEngine:
    def __init__(self, fixtures: list[Fixture], genre: str = "auto", seed: int = 1):
        self.fixtures = fixtures
        self.genre = genre if genre in GENRES else "auto"
        _, self.drop_pal_name, self.calm_pal_name, self.strobe_amt, self.snare_amt = GENRES[self.genre]
        self.rng = random.Random(seed)
        self.section_index = -1
        self.palette = [hsv(0), hsv(240)]
        self._smooth = [FixtureState() for _ in fixtures]
        self._first = True
        self._style = "pump"
        self._hz_cap = 10.0
        self._strobes_on = True
        self._clock = 0.0       # show time (s), for the strobes-off flash clock
        self._next_flash = 0.0  # no new flash before this
        self._flash_until = -1.0
        self._lit = [False] * len(fixtures)
        self._shown = [(0.0, 0.0, WHITE) for _ in fixtures]   # per light: (wanted brightness, shown brightness, shown colour)
        self._level = 0.0     # smoothed loudness 0..1
        self._drive = 0.0     # smoothed kick strength 0..1 (1 = steady four-on-the-floor)
        self._last_beat = None
        self._song_hue = None   # the song's base hue (picked at its first section)
        self._drop_n = 0        # drops so far in this song
        self._style_auto = True
        self._build_look = BUILD_LOOKS[0]

    # ------------------------------------------------------------------
    def _pick_palette(self, kind: str):
        """Colour lock: every palette in a song is built from the song's one base hue."""
        if self._song_hue is None:
            self._song_hue = self.rng.choice(PALETTES[self.drop_pal_name])[0]
        h = self._song_hue
        pair, accent = PAIR_HUES.get(self.drop_pal_name, DEFAULT_PAIR)
        if kind == DROP:
            self.palette = [hsv(h), hsv(h + accent)]                    # base + accent (complementary unless melodic)
        elif kind == BREAKDOWN:
            self.palette = [hsv(h - 20, 0.85, 0.9), hsv(h + 25, 0.85, 0.9)]
        else:
            self.palette = [hsv(h), hsv(h + pair)]                      # base + its pair

    def drop_style_at(self, section_beats: float, setting: str = "auto") -> str:
        if setting in DROP_STYLES:
            return setting
        rot = DROP_ROTATION[self.genre]
        i = int(section_beats // 32) + max(0, self._drop_n - 1) * DROP_OFFSET
        style = rot[i % len(rot)]
        if self._drop_n == 1:   # the first drop keeps the heaviest looks in reserve
            while style in BIG_STYLES:
                i += 1
                style = rot[i % len(rot)]
        return style

    def render(self, st: MusicState, ctl: Controls, dt: float | None = None) -> list[FixtureState]:
        if st.section_index != self.section_index:
            if st.section_index < self.section_index:   # a new song
                self._song_hue, self._drop_n = None, 0
            self.section_index = st.section_index
            if st.section == DROP:
                self._drop_n += 1
            if st.section != BUILD:  # builds keep the previous colours and drain them to white
                self._pick_palette(st.section)
        # wash flashing obeys the strobe safety too
        self._hz_cap = max(0.5, ctl.max_strobe_hz if ctl.strobe_enabled else min(CALM_HZ, ctl.max_strobe_hz))
        self._strobes_on = ctl.strobe_enabled
        self._follow(st)
        if st.section == DROP:
            self._style = self.drop_style_at(st.section_beats, ctl.drop_style)
            self._style_auto = ctl.drop_style not in DROP_STYLES
        elif st.section == BUILD:
            self._build_look = ctl.build_style if ctl.build_style in BUILD_LOOKS else BUILD_LOOKS[st.section_index % len(BUILD_LOOKS)]
        out = [FixtureState(pan=f.pan_center, tilt=f.tilt_center) for f in self.fixtures]
        look = {
            DROP: self._drop, BUILD: self._build, BREAKDOWN: self._breakdown,
        }.get(st.section, self._groove)
        for f, fs in zip(self.fixtures, out):
            look(st, f, fs)
        return self._post(st, ctl, out, dt)

    def _follow(self, st: MusicState):
        """Update the music-following envelopes. Time runs in beats, so they behave the same at any frame rate
        and tempo; a seek (beat going back or jumping) just takes one big step."""
        dt = 0.0 if self._last_beat is None else min(2.0, max(0.0, st.beat - self._last_beat))
        if self._last_beat is None:
            self._level, self._drive = st.energy, 0.0
        self._last_beat = st.beat
        self._level += (st.energy - self._level) * (1.0 - math.exp(-dt / LEVEL_BEATS))
        # a kick envelope averages ~0.35 over a beat when the kick is steady (1.0 on the hit, decaying)
        self._drive += (min(1.0, st.kick * 2.8) - self._drive) * (1.0 - math.exp(-dt / DRIVE_BEATS))

    # ------------------------------------------------------------------
    def _move(self, f: Fixture, fs: FixtureState, dpan: float, dtilt: float):
        """dtilt > 0 aims UP at the ceiling, dtilt < 0 aims at the AUDIENCE (-1 = straight at the crowd)."""
        fs.pan = f.pan_center + dpan * f.pan_span
        fs.tilt = f.tilt_center + dtilt * f.tilt_span * f.tilt_up

    def _groove(self, st: MusicState, f: Fixture, fs: FixtureState):
        look = look_at(GROOVE_LOOKS, st.section_index, st.section_beats)
        if look != "pulse":
            getattr(self, "_g_" + look)(st, f, fs)
            if f.kind == STROBE:
                fs.intensity = 0.35 * st.snare * self.snare_amt if st.energy > 0.6 else 0.0
        else:
            self._g_pulse(st, f, fs)
        self._adapt(st, f, fs, look in ("pulse", "wave"))
        if st.section == INTRO:
            fs.intensity *= 0.6 + 0.4 * st.section_progress
        elif st.section == OUTRO:   # ease down, then out to dark over the last 20%
            fs.intensity *= (1.0 - 0.5 * st.section_progress) * min(1.0, (1.0 - st.section_progress) / 0.2)

    def _adapt(self, st: MusicState, f: Fixture, fs: FixtureState, feature: bool = False):
        """Groove looks only hit as hard as the music: blend each par from a soft colour wave (no kick) to the
        look itself (steady kick), and scale it all by the smoothed loudness. Strobes need the drive too.
        feature: looks that light every par keep only half of them at full (the half swaps every 8 bars)."""
        d = self._drive
        if f.kind in (WASH, DIMMER):
            soft = self._calm(st) * (0.15 + 0.45 * self._level) * (0.7 + 0.3 * wave(f.x * 0.5 - st.beat / 16))
            fs.intensity = (soft + (fs.intensity - soft) * d) * (0.6 + 0.4 * self._level)
            if feature and (f.index + int(st.section_beats // FEATURE_BEATS)) % 2:
                fs.intensity *= UNFEATURED
        elif f.kind == MOVER:
            fs.intensity *= 0.6 + 0.4 * d
        elif f.kind == STROBE:
            fs.intensity *= d

    def _g_pulse(self, st: MusicState, f: Fixture, fs: FixtureState):
        A, B = self.palette[0], self.palette[-1]
        calm = self._calm(st)
        swap = st.bar % 2
        if f.kind in (WASH, DIMMER):
            fs.set_color(A if (f.index + swap) % 2 == 0 else B)
            fs.intensity = calm * (0.2 + 0.6 * st.kick + 0.2 * st.energy)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = calm * (0.5 + 0.3 * st.hat)
            ph = f.index * 0.25
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 16 + ph)) * 0.8,
                       math.sin(2 * math.pi * (st.beat / 8 + ph)) * 0.5)
        elif f.kind == STROBE:
            fs.intensity = 0.35 * st.snare * self.snare_amt if st.energy > 0.6 else 0.0

    @staticmethod
    def _calm(st: MusicState) -> float:
        return INTRO_LEVEL if st.section == INTRO else 0.5 if st.section == OUTRO else 1.0

    def _g_wave(self, st, f, fs):
        """colour wave rolling across the rig, a bright band riding it, kick on top; movers cross slowly"""
        A, B = self.palette[0], self.palette[-1]
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(A, B, wave(f.x * 0.7 - st.beat / 16)))
            fs.intensity = self._calm(st) * (0.15 + 0.45 * st.kick + 0.4 * wave(f.x - st.beat / 4) ** 2)
        elif f.kind == MOVER:
            fs.set_color(mix(B, A, wave(st.beat / 16 + f.index * 0.25)))
            fs.intensity = self._calm(st) * (0.45 + 0.35 * st.kick)
            side = 1 if f.index % 2 else -1
            self._move(f, fs, side * math.sin(2 * math.pi * st.beat / 16) * 0.8, 0.15)

    def _g_ping_pong(self, st, f, fs):
        """one light per group bounces across on the beat, the rest glow low on the kick; movers sweep side to side (2 bars)"""
        A, B = self.palette[0], self.palette[-1]
        n = max(1, f.group_size)
        step = int(st.beat) % (2 * n - 2 if n > 2 else n)
        pos = step if step < n else 2 * n - 2 - step
        if f.kind in (WASH, DIMMER):
            lit = pos == f.index
            fs.set_color(A if lit else B)
            fs.intensity = self._calm(st) * (0.9 if lit else 0.05 + 0.2 * st.kick)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = self._calm(st) * (0.5 + 0.3 * st.kick)
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 8 + f.index * 0.5)) * 0.6, 0.25)

    def _g_center_out(self, st, f, fs):
        """each beat lights the next ring out from the middle; movers fan open and shut every 2 bars"""
        A, B = self.palette[0], self.palette[-1]
        n = max(1, f.group_size)
        rings = (n + 1) // 2
        ring = int(abs(f.index - (n - 1) / 2))
        if f.kind in (WASH, DIMMER):
            lit = ring == int(st.beat) % rings
            fs.set_color(A if (st.bar % 2 == 0) == lit else B)
            fs.intensity = self._calm(st) * (0.75 + 0.25 * st.kick if lit else 0.05 + 0.15 * st.kick)
        elif f.kind == MOVER:
            fs.set_color(A if f.index % 2 else B)
            fs.intensity = self._calm(st) * (0.5 + 0.3 * st.kick)
            self._move(f, fs, (f.x - 0.5) * 2 * wave(st.beat / 8 - 0.25), 0.1)

    def _breakdown(self, st: MusicState, f: Fixture, fs: FixtureState):
        """One calm look that follows the music: colour waves breathing with the smoothed loudness, a gentle pulse
        only while the kick is still in (some breakdowns keep it), white sparkles only on real hi-hats, and the
        colours warming toward white over the last third when a build comes next. Restraint: a slow spotlight
        drifts across the rig (one pass per 8 bars) and only ~a quarter of the pars are bright at once."""
        A, B = self.palette[0], self.palette[-1]
        lvl, d = self._level, self._drive
        breathe = 0.65 + 0.35 * wave(st.beat / 16)
        lift = max(0.0, st.section_progress - 0.66) * 3 if st.next_section == BUILD else 0.0
        if f.kind in (WASH, DIMMER):
            base = mix(A, B, wave(f.x * 0.8 + st.beat / 32))
            spark = st.hat * (_hash01(f.index * 31 + f.group_size, int(st.beat * 2)) < 0.3)
            fs.set_color(mix(mix(base, WHITE, 0.25 * lift), WHITE, 0.6 * spark))
            spot = 0.15 + 0.85 * wave(f.x * 0.9 - st.beat / 32) ** 3
            odd_even = 0.3 * st.snare * ((f.index + int(st.beat)) % 2 == 0)   # drum breakdowns: odds/evens on the snare
            fs.intensity = ((0.06 + 0.7 * lvl) * breathe * (1 + 0.3 * lift) * spot + 0.25 * d * st.kick * (0.4 + 0.6 * spot)
                            + 0.25 * spark + odd_even)
        elif f.kind == MOVER:
            fs.set_color(mix(B, A, wave(st.beat / 32 + f.index * 0.3)))
            fs.intensity = (0.2 + 0.25 * lvl) * breathe
            # vocal breakdown (no kick): the movers nearly freeze; with a kick in they drift
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 32 + f.index * 0.37)) * 0.6 * (0.25 + 0.75 * d), 0.6)
        else:
            fs.intensity = 0.0

    def _build(self, st: MusicState, f: Fixture, fs: FixtureState):
        p = st.section_progress
        if st.next_section == DROP and st.beats_to_next is not None:
            if st.beats_to_next <= 1.0:
                # the breath before the drop: pitch black (PRE_DROP_GLOW applies to the pars)
                fs.intensity = PRE_DROP_GLOW if f.kind in (WASH, DIMMER) else 0.0
                self._move(f, fs, 0.0, 1.0)
                return
        if self._stage2(st):
            self._build2(st, f, fs, p)
            return
        # a build with a stage 2 still to come (pre-analyzed only) tops out at p = STAGE1_TOP, short of the
        # stage-2 look, so the step up is obvious. Every other build keeps the full ramp.
        if st.build_stage2_ahead:
            p = min(p, STAGE1_TOP)
        div = 0.25 if p < 0.15 else 0.5 if p < 0.3 else 1 if p < 0.45 else 2 if p < 0.6 else 4 if p < 0.8 else 8   # 1 step/bar -> 1/32s
        div = self._flash_div(st, div)       # chase flashing always obeys the strobe-rate cap (2 Hz with strobes off)
        A, B = self.palette[0], self.palette[-1]
        drain = BUILD_WHITE * p ** 1.5       # colours drain toward white, but never all the way (no blinder look)
        color = mix(A, WHITE, drain)
        sub = st.beat * div
        gate = 1.0 - (sub % 1.0)            # sharp attack, decays until the next subdivision
        look = self._build_look
        lvl = 0.1 + 0.9 * p
        if f.kind in (WASH, DIMMER):
            n = max(1, f.group_size)
            fs.set_color(color)
            if look == "fill":
                # the pars light from the outside in as the build climbs, all flashing together
                edge = min(f.index, n - 1 - f.index)
                lit = edge < max(1, math.ceil(p * ((n + 1) // 2) * 1.15))
                fs.intensity = lvl * (gate if lit else 0.08)
            elif look == "stack":
                # bar by bar more pars join in (a fixed shuffled order), the lit ones flash with the chase
                lit = _hash01(f.index * 13 + n, 11) < 0.15 + 0.85 * p
                fs.intensity = lvl * (0.35 + 0.65 * gate) if lit else 0.04
            elif look == "split":
                # left and right halves trade on every step, faster and faster
                on = (f.x < 0.5) == (int(sub) % 2 == 0)
                fs.intensity = lvl * (gate if on else 0.1)
            elif look == "unison":
                # the whole rig breathes together on each step while the two colours roll across it
                fs.set_color(mix(mix(A, B, wave(st.beat / 8 + f.x * 0.3)), WHITE, drain))
                fs.intensity = lvl * (0.25 + 0.75 * gate)
            elif p < 0.5:   # "chase": one light runs across the group, faster as the build goes
                on = 1.0 if int(sub) % n == f.index else 0.15
                fs.intensity = lvl * on * (0.4 + 0.6 * gate)
            else:
                fs.intensity = lvl * gate
            fs.intensity = max(fs.intensity, st.snare * (0.4 + 0.6 * p))
        elif f.kind == MOVER:
            fs.set_color(color)
            fs.intensity = 0.4 + 0.6 * p
            if look == "split":
                # crossing X that flips on every step
                self._move(f, fs, (1 if (int(sub) + f.index) % 2 else -1) * 0.6 * (1 - 0.5 * p), 0.3 + 0.7 * p)
            elif look == "unison":
                # circles that shrink and speed up as they rise
                a = 2 * math.pi * (st.beat / 4 * (1 + 3 * p) + f.index * 0.25)
                self._move(f, fs, math.sin(a) * 0.8 * (1 - p), 0.3 + 0.6 * p + math.cos(a) * 0.2 * (1 - p))
            else:
                speed = 1 + 3 * p
                self._move(f, fs, math.sin(2 * math.pi * (st.beat / 8 * speed + f.index * 0.25)) * (1 - p),
                           0.3 + 0.7 * p)
        else:
            fs.intensity = 0.0   # no strobes (or blinders) in builds: Edward read them as blinders before the drop

    @staticmethod
    def _stage2(st: MusicState) -> bool:
        """The 2nd, more intense build stage (the sub cut out). Analysis marks it (build_stage 2); a state
        that doesn't say (build_stage 0) falls back to "the sub is gone"."""
        return st.build_stage == 2 or (st.build_stage == 0 and st.low < 0.1)

    def _build2(self, st: MusicState, f: Fixture, fs: FixtureState, p: float):
        """Stage 2 JUMPS a level (no ramp): pale (BUILD2_WHITE), every par bright and never fully dark, the fastest
        chase the strobe cap allows, movers in a tight fast fan aimed up. No strobes: the step is carried by
        pars, movers and colour."""
        div = self._flash_div(st, 8)
        gate = 1.0 - ((st.beat * div) % 1.0)
        white = mix(self.palette[0], WHITE, BUILD2_WHITE)
        if f.kind in (WASH, DIMMER):
            fs.set_color(white)
            fs.intensity = max(0.6 + 0.4 * gate, st.snare)
        elif f.kind == MOVER:
            fs.set_color(white)
            fs.intensity = 1.0
            n = max(1, f.group_size)
            # tight fan (narrow, spread across the group), swept fast: one cycle per beat
            self._move(f, fs, 0.3 * math.sin(2 * math.pi * (st.beat + f.index / n)), 1.0)
        else:
            fs.intensity = 0.0
            fs.strobe_hz = 0.0

    def _drop(self, st: MusicState, f: Fixture, fs: FixtureState):
        sb = st.section_beats
        if sb < 1.0:
            # IMPACT (every style): pars and movers slam on in the drop's two colours, decaying over the first beat.
            # No white wall, no strobes, no blinders (Edward: it read as blinders)
            hit = 1.0 - 0.5 * sb
            fs.set_color(self.palette[0] if f.index % 2 == 0 else self.palette[-1])
            fs.intensity = hit if f.kind in (WASH, DIMMER, MOVER) else 0.0
            # every mover snaps to aim straight at the crowd, slightly fanned out
            self._move(f, fs, (f.x - 0.5) * 0.8, -1.0)
            return
        getattr(self, "_d_" + self._style)(st, f, fs)
        if self._drop_n == 1 and self._style_auto:   # first drop: headroom, strobes saved for drop 2+
            fs.intensity *= 0.0 if f.kind == STROBE else DROP1_CAP

    # ---- drop styles. Each handles every fixture kind, so any rig subset looks good:
    #      washes/dimmers carry the look on their own, movers and strobes add to it.
    def _flash_div(self, st: MusicState, want: float) -> float:
        """Largest flash subdivision <= want that stays under the strobe-rate cap (below 1 = every 2+ beats)."""
        d = want
        while d > 0.125 and st.bpm / 60 * d > self._hz_cap:
            d /= 2
        return d

    def _d_pump(self, st, f, fs):
        """whole group hits on the kick, colours swap every beat; movers fan-sweep in mirrored pairs"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        if f.kind in (WASH, DIMMER):
            fs.set_color(A if (bi + f.index) % 2 == 0 else B)
            fs.intensity = max(0.15 + 0.85 * k, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.5 + 0.5 * k
            mirror = -1 if f.index % 2 else 1
            self._move(f, fs, mirror * math.sin(2 * math.pi * st.beat / 4), -0.3 - 0.6 * k)   # kick = toward the crowd
        elif f.kind == STROBE:
            fs.intensity = self.strobe_amt * max(st.snare ** 2 * self.snare_amt, (k ** 4) * 0.5)
            fs.set_color(WHITE)

    def _d_chase(self, st, f, fs):
        """1/2-beat bouncing chase across each group; movers circle, one bar per lap"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        if f.kind in (WASH, DIMMER):
            n = max(1, f.group_size)
            step = int(st.beat * 2) % (2 * n - 2 if n > 2 else n)
            pos = step if step < n else 2 * n - 2 - step
            fs.set_color(A if (bi // 2) % 2 == 0 else B)
            fs.intensity = max(1.0 if pos == f.index else 0.1, 0.5 * k, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.5 + 0.5 * k
            a = 2 * math.pi * (st.beat / 4 + f.index * 0.25)
            self._move(f, fs, math.sin(a), math.cos(a) * 0.8)
        elif f.kind == STROBE:
            fs.intensity = self.strobe_amt if st.beat_in_bar < 0.15 else 0.0   # downbeats only
            fs.set_color(WHITE)

    def _d_split(self, st, f, fs):
        """left vs right, swapping each beat; movers snap into a crossing X"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        if f.kind in (WASH, DIMMER):
            left = f.x < 0.5
            on = left == (bi % 2 == 0)
            fs.set_color(A if on else B)
            fs.intensity = max((0.3 + 0.7 * k) if on else 0.15 * k, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.5 + 0.5 * k
            self._move(f, fs, (1 if (bi + f.index) % 2 else -1) * 0.9, 0.2)
        elif f.kind == STROBE:
            fs.intensity = self.strobe_amt * max(st.snare ** 2 * self.snare_amt, (k ** 4) * 0.5)
            fs.set_color(WHITE)

    def _d_strobe_hell(self, st, f, fs):
        """strobes + washes flash on every 8th (16ths on the last bar of each 4), colours alternating"""
        A, B = self.palette[0], self.palette[-1]
        k = st.kick
        div = self._flash_div(st, 4 if st.bar % 4 == 3 else 2)
        sub = st.beat * div
        n, on = int(sub), (sub % 1.0) < 0.5
        if f.kind in (WASH, DIMMER):
            fs.set_color(A if n % 2 == 0 else B)
            fs.intensity = 1.0 if on else 0.04 + 0.2 * k
        elif f.kind == MOVER:
            fs.set_color(WHITE if on and n % 4 == 0 else (B if f.index % 2 else A))
            fs.intensity = 1.0 if on else 0.2
            side = 1 if (n + f.index) % 2 else -1
            self._move(f, fs, side * 0.7, 0.3)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = max(self.strobe_amt, 0.8) * (0.6 + 0.4 * k)
            fs.strobe_hz = st.bpm / 60 * div

    def _d_fan_blast(self, st, f, fs):
        """movers fan out from centre on each kick then snap back; washes burst outward in full colour"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        c = A if bi % 2 == 0 else B
        if f.kind in (WASH, DIMMER):
            dist = abs(f.x - 0.5) * 2
            fan = min(1.0, max(0.0, k * 1.6 - dist * 0.9 + 0.25))
            fs.set_color(mix(c, WHITE, 0.6 * st.snare))
            fs.intensity = max(0.08, fan, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(c if f.index % 2 == 0 else (B if bi % 2 == 0 else A))
            fs.intensity = 0.4 + 0.6 * k
            self._move(f, fs, (f.x - 0.5) * 2 * k * 1.1, -0.2 + 0.6 * k)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * max(st.snare ** 2 * self.snare_amt, (k ** 6) * 0.6)

    def _d_rainbow_chase(self, st, f, fs):
        """palette chase (kept the old name): the song's colours roll across the rig while a comet chases on 1/2 beats"""
        A, B = self.palette[0], self.palette[-1]
        k = st.kick
        roll = wave(f.x * 0.8 + st.beat / 8)
        if f.kind in (WASH, DIMMER):
            n = max(1, f.group_size)
            head = int(st.beat * 2) % n
            d = (head - f.index) % n                       # steps behind the comet head
            tail = max(0.0, 1.0 - d / max(2.0, n / 2))
            fs.set_color(mix(A, B, roll))
            fs.intensity = max(0.12 + 0.88 * tail * (0.65 + 0.35 * k), st.snare * self.snare_amt * 0.8)
        elif f.kind == MOVER:
            fs.set_color(mix(B, A, roll))
            fs.intensity = 0.6 + 0.4 * k
            ph = f.x * 0.5
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 8 + ph)) * 0.8,
                       0.1 + 0.4 * math.sin(2 * math.pi * (st.beat / 4 + ph)))
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * (1.0 if st.beat_in_bar < 0.15 else 0.5 * st.snare ** 2)

    def _d_blackout_stabs(self, st, f, fs):
        """everything dark except hard cut-off stabs on every kick and snare"""
        A, B = self.palette[0], self.palette[-1]
        bi, k, sn = int(st.beat), st.kick, st.snare
        v = max(k, sn)
        v = v if v > 0.4 else 0.0
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(B, WHITE, 0.7) if sn > k else A)
            fs.intensity = v
        elif f.kind == MOVER:
            fs.set_color(WHITE if sn > k else (B if f.index % 2 else A))
            fs.intensity = v
            self._move(f, fs, (1 if (bi + f.index) % 2 else -1) * 0.9, -0.9 if sn > k else 0.3)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt if sn > 0.5 else 0.0

    def _d_sweep(self, st, f, fs):
        """smooth and slow: movers sweep wide arcs while washes crossfade colour in a travelling wave"""
        A, B = self.palette[0], self.palette[-1]
        k = st.kick
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(A, B, wave(f.x * 0.6 + st.beat / 16)))
            fs.intensity = max(0.4 + 0.35 * wave(st.beat / 8 - f.x * 0.5) + 0.25 * k, st.snare * 0.5)
        elif f.kind == MOVER:
            fs.set_color(mix(B, A, wave(st.beat / 16 + f.index * 0.25)))
            fs.intensity = 0.6 + 0.3 * k
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 16 + f.index * 0.125)) * 0.9,
                       0.1 + 0.5 * math.sin(2 * math.pi * (st.beat / 32 + f.index * 0.2)))
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * 0.6 * max(st.snare ** 2, k ** 4)

    def _d_half_time_heavy(self, st, f, fs):
        """kick = solid hit, snare = huge white-ish slam with strobes; movers move slowly and snap up on the snare"""
        A, B = self.palette[0], self.palette[-1]
        k, sn = st.kick, st.snare
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(B, WHITE, 0.5 * sn) if sn > k else A)
            fs.intensity = max(0.12 + 0.5 * k ** 1.5, sn * self.snare_amt)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.4 + 0.6 * max(k, sn)
            self._move(f, fs, math.sin(2 * math.pi * (st.beat / 16 + f.index * 0.25)) * 0.7, 0.2 - 1.2 * sn)  # snare slam = at the crowd
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * sn ** 2
            fs.strobe_hz = 14.0 if sn > 0.5 else 0.0

    def _d_crowd_sweep(self, st, f, fs):
        """movers aimed into the crowd sweeping across it in mirrored pairs (1 bar per cycle), pumping on the
        kick; strobes on snares"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        if f.kind in (WASH, DIMMER):
            fs.set_color(A if (bi + f.index) % 2 == 0 else B)
            fs.intensity = max(0.15 + 0.85 * k, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.6 + 0.4 * k
            mirror = -1 if f.index % 2 else 1
            self._move(f, fs, mirror * math.sin(2 * math.pi * st.beat / 4) * 0.9, -0.8 - 0.2 * k)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * st.snare ** 2 * self.snare_amt

    def _d_ripple(self, st, f, fs):
        """rings of light spread from the middle out on every beat; movers splash outward with them"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        d = abs(f.x - 0.5) * 2
        r = (st.beat % 1.0) * 1.3
        ring = max(0.0, 1.0 - abs(d - r) * 3.5)
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(A if bi % 2 == 0 else B, WHITE, 0.4 * ring))
            fs.intensity = max(0.1, ring * (0.6 + 0.4 * k), st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(B if bi % 2 == 0 else A)
            fs.intensity = 0.4 + 0.6 * ring
            self._move(f, fs, (f.x - 0.5) * 2 * (0.3 + 0.7 * (st.beat % 1.0)), -0.5)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * st.snare ** 2 * self.snare_amt

    def _d_color_bomb(self, st, f, fs):
        """a new colour on every beat across the whole rig, from the song's palette (base, accent, their blend, a
        pastel); movers jump to new spots every bar"""
        A, B = self.palette[0], self.palette[-1]
        bi, k = int(st.beat), st.kick
        cols = (A, B, mix(A, B, 0.5), mix(A, WHITE, 0.5))
        c = int(_hash01(bi, 7) * 4)
        if f.kind in (WASH, DIMMER):
            fs.set_color(cols[c])
            fs.intensity = max(0.2 + 0.8 * k, st.snare * self.snare_amt * 0.9)
        elif f.kind == MOVER:
            fs.set_color(cols[(c + 2) % 4])
            fs.intensity = 0.5 + 0.5 * k
            self._move(f, fs, (_hash01(st.bar * 4 + f.index, 3) - 0.5) * 1.8, -0.7 + 0.8 * _hash01(st.bar * 4 + f.index, 5))
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt if st.beat_in_bar < 0.15 else 0.0

    def _d_flyout(self, st, f, fs):
        """movers snap on aimed down at the crowd, sweep up and out over 2 beats fading to warm white, reset in the dark;
        pars hold a soft palette bed that pumps on the kick"""
        A, B = self.palette[0], self.palette[-1]
        k = st.kick
        ph = (st.beat % 2.0) / 2.0
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(A, B, f.x))
            fs.intensity = 0.2 + 0.35 * k + 0.4 * (1.0 - ph) ** 3
        elif f.kind == MOVER:
            fs.set_color(mix(mix(A, WHITE, 0.4), WARM, ph))
            fs.intensity = 0.0 if ph > 0.85 else 1.0 - ph
            self._move(f, fs, (f.x - 0.5) * 2 * (0.2 + 0.8 * ph), -0.6 + 1.4 * ph)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt * 0.6 * st.snare ** 2

    def _d_ballyhoo(self, st, f, fs):
        """movers trace wide figure-8s across the room (2 bars a lap); pars ride a dimmer wave rolling left to right
        every beat"""
        A, B = self.palette[0], self.palette[-1]
        k = st.kick
        if f.kind in (WASH, DIMMER):
            fs.set_color(mix(A, B, f.x))
            fs.intensity = max(0.15 + 0.85 * wave(st.beat - f.x) ** 2 * (0.6 + 0.4 * k), st.snare * self.snare_amt * 0.8)
        elif f.kind == MOVER:
            fs.set_color(B if f.index % 2 else A)
            fs.intensity = 0.6 + 0.4 * k
            t = st.beat / 8 + f.index * 0.125
            self._move(f, fs, math.sin(2 * math.pi * t) * 0.9, 0.2 * math.sin(4 * math.pi * t) - 0.2)
        elif f.kind == STROBE:
            fs.set_color(WHITE)
            fs.intensity = self.strobe_amt if st.beat_in_bar < 0.15 else 0.0

    # ------------------------------------------------------------------
    def _calm_flashes(self, st: MusicState, out: list[FixtureState], dt: float | None):
        """Strobes off = nothing flashes faster than CALM_HZ, whatever the look, the kick or a snare roll asks for.
        All lights share one clock: a flash (a jump up in brightness) may only start once 1 / CALM_HZ s (plus a
        frame or two of slack, so timing jitter can't squeeze in an extra one) has passed since the last one, and
        lights that jump together flash together. Hits in between are skipped rather than delayed, so what does
        flash is still on the beat. Fades down always go through. Does nothing with strobes on."""
        step = 1 / 30 if dt is None else max(0.0, dt)
        self._clock += step
        gap = 1 / self._hz_cap + 1.5 * CALM_WINDOW
        want = [min(1.0, max(0.0, fs.intensity)) for fs in out]
        if self._strobes_on or self._first:
            self._shown = [(w, w, (fs.r, fs.g, fs.b)) for w, fs in zip(want, out)]
            self._next_flash = self._clock + gap if self._first else 0.0
            self._flash_until = -1.0
            return
        jumps = [w >= was - 0.002 and w > shown + CALM_JUMP for w, (was, shown, _) in zip(want, self._shown)]
        # keep the clock free for a drop we know is coming, so its impact always lands
        drop_soon = (st.next_section == DROP and st.beats_to_next is not None
                     and st.beats_to_next * 60 / max(1.0, st.bpm) < gap)
        if any(jumps) and self._clock >= self._next_flash - 1e-9 and not drop_soon:
            self._next_flash = self._clock + gap
            self._flash_until = self._clock + CALM_WINDOW
            self._lit = [False] * len(out)
        window = self._clock <= self._flash_until
        rising = self._clock <= self._flash_until + CALM_ATTACK
        for i, (fs, w, jump) in enumerate(zip(out, want, jumps)):
            was, shown, col = self._shown[i]
            self._lit[i] = rising and ((self._lit[i] and w >= was) or (window and jump))   # still on the way up
            fs.intensity = w if self._lit[i] or w <= shown else min(w, shown + CALM_RISE * step)
            if not window:
                m = CALM_FADE * step
                fs.set_color(tuple(c + min(m, max(-m, x - c)) for c, x in zip(col, (fs.r, fs.g, fs.b))))
            self._shown[i] = (w, fs.intensity, (fs.r, fs.g, fs.b))

    def _post(self, st: MusicState, ctl: Controls, out: list[FixtureState],
              dt: float | None = None) -> list[FixtureState]:
        smooth_move = 0.08 if st.section == BREAKDOWN else 0.3
        if st.section == DROP and st.section_beats < 1.0:
            smooth_move = 0.55    # the drop impact snaps the movers round to the crowd
        if dt is not None:
            dt_clamped = max(0.0, min(0.2, dt))
            smooth_move = 1.0 - (1.0 - smooth_move) ** (dt_clamped * 30.0)
        if not ctl.strobe_enabled:
            for f, fs in zip(self.fixtures, out):
                fs.strobe_hz = 0.0
                if f.kind == STROBE:
                    fs.intensity *= 0.3
        self._calm_flashes(st, out, dt)
        for f, fs, sm in zip(self.fixtures, out, self._smooth):
            # movement: scale by the movement control, then smooth (saves the motors)
            fs.pan = f.pan_center + (fs.pan - f.pan_center) * ctl.movement
            fs.tilt = f.tilt_center + (fs.tilt - f.tilt_center) * ctl.movement
            if self._first:
                sm.pan, sm.tilt = fs.pan, fs.tilt
            sm.pan += (fs.pan - sm.pan) * smooth_move
            sm.tilt += (fs.tilt - sm.tilt) * smooth_move
            fs.pan = min(1.0, max(0.0, sm.pan))
            fs.tilt = min(1.0, max(0.0, sm.tilt))
            # safety + master
            fs.strobe_hz = min(fs.strobe_hz, ctl.max_strobe_hz)
            if f.kind == BLINDER:
                fs.set_color(BLINDER_COLOR)
                fs.strobe_hz = 0.0
                if not ctl.blinders:
                    fs.intensity = 0.0
            fs.intensity = 0.0 if ctl.blackout else min(1.0, max(0.0, fs.intensity)) * ctl.master
        self._first = False
        return out
