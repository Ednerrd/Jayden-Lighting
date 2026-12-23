"""Run with: python -m pytest -q"""

import math

import numpy as np
import pytest

from jaylights.analysis.live import LiveAnalyzer
from jaylights.analysis.offline import analyze_audio
from jaylights.dmx import ArtNet, EnttecPro, build_universes
from jaylights.fixtures import BUILTIN_PROFILES, Fixture, FixtureState
from jaylights.rig import EXAMPLE_RIG, load_rig, parse_rig
from jaylights.show import DROP_ROTATION, DROP_STYLES, GENRES, Controls, ShowEngine
from jaylights.state import BUILD, DROP
from jaylights.synth import SR, make_track


@pytest.fixture(scope="module", params=[(128, False), (174, False), (140, True)], ids=["house128", "dnb174", "dubstep140"])
def track(request):
    bpm, halftime = request.param
    audio, sections = make_track(bpm=bpm, halftime=halftime)
    return bpm, halftime, audio, sections


def _starts(sections, kind):
    return [s for k, s, _ in sections if k == kind]


def test_offline_finds_tempo_builds_and_drops(track):
    bpm, _, audio, truth = track
    tl = analyze_audio(audio, SR)
    assert abs(tl.bpm - bpm) < 0.3
    for kind in (BUILD, DROP):
        got = [s["start"] for s in tl.sections if s["kind"] == kind]
        want = _starts(truth, kind)
        assert len(got) == len(want), (kind, got, want)
        assert np.allclose(got, want, atol=0.1), (kind, got, want)


def test_offline_beats_are_on_the_kick(track):
    bpm, _, audio, _ = track
    tl = analyze_audio(audio, SR)
    grid = np.arange(0, len(audio) / SR, 60 / bpm)
    err = [np.min(np.abs(grid - b)) for b in tl.beats]
    assert np.median(err) < 0.015


def test_live_catches_drops_fast_and_stays_in_phase(track):
    bpm, _, audio, truth = track
    la = LiveAnalyzer(SR)
    drops_seen, last, errs = [], None, []
    drops = [(s, e) for k, s, e in truth if k == DROP]
    for i in range(0, len(audio), 512):
        st = la.push(audio[i:i + 512])
        t = (i + 512) / SR
        if st.section == DROP and last != DROP:
            drops_seen.append(t)
        last = st.section
        tc = t - 1024 / SR
        if any(s + 4 < tc < e for s, e in drops):
            errs.append(((st.beat - tc * bpm / 60 + 0.5) % 1 - 0.5) * 60 / bpm)
    for want in _starts(truth, DROP):
        assert any(0 <= got - want < 0.6 for got in drops_seen), (want, drops_seen)
    assert abs(np.median(errs)) < 0.025  # lights within 25 ms of the beat


def test_enttec_pro_packet():
    pkt = EnttecPro.packet(bytes([1, 2, 3]))
    assert pkt[0] == 0x7E and pkt[1] == 6 and pkt[-1] == 0xE7
    assert pkt[2] | (pkt[3] << 8) == 513
    assert pkt[4] == 0 and pkt[5:8] == bytes([1, 2, 3])


def test_artnet_packet():
    pkt = ArtNet.packet(3, bytes(512), seq=7)
    assert pkt[:8] == b"Art-Net\x00"
    assert pkt[8:10] == b"\x00\x50" and pkt[12] == 7
    assert pkt[14] == 3 and pkt[16:18] == b"\x02\x00"


def test_fixture_rendering():
    par = Fixture("p", BUILTIN_PROFILES["rgb_par_7ch"], address=1)
    assert par.render(FixtureState(intensity=1, r=1, g=0, b=0.5), 0) == [255, 255, 0, 128, 0, 0, 0]
    assert par.render(FixtureState(intensity=1, strobe_hz=20), 0)[4] == 255

    mover = Fixture("m", BUILTIN_PROFILES["mover_wash_14ch"], address=1)
    v = mover.render(FixtureState(intensity=1, pan=0.5, tilt=1.0), 0)
    assert v[0] == 128 and v[1] == 0 and v[2] == 255 and v[3] == 255  # 16-bit pan/tilt

    spot = Fixture("s", BUILTIN_PROFILES["mover_spot_9ch"], address=1)
    assert spot.render(FixtureState(intensity=1, r=0, g=0, b=1), 0)[2] == 50   # blue slot
    assert spot.render(FixtureState(intensity=1, r=1, g=1, b=1), 0)[2] == 0    # white slot
    assert spot.render(FixtureState(intensity=1), 0)[4] == 255                 # shutter open

    # no dimmer channel: intensity scales RGB; no strobe channel: software strobe
    rgb = Fixture("r", BUILTIN_PROFILES["rgb_3ch"], address=1)
    assert rgb.render(FixtureState(intensity=0.5, r=1, g=1, b=1), 0) == [128, 128, 128]
    assert rgb.render(FixtureState(intensity=1, strobe_hz=10), 0.05) == [0, 0, 0]


def test_rig_files():
    rig = parse_rig(EXAMPLE_RIG)
    assert len(rig.fixtures) == 7 and not rig.warnings
    demo = load_rig(None)
    assert not demo.warnings
    custom = parse_rig("""
[profile.bar]
kind = "wash"
channels = ["red", "green", "blue", "mode=42"]
[[fixture]]
profile = "bar"
address = 1
[[fixture]]
profile = "bar"
address = 3
""")
    assert custom.warnings  # overlapping addresses
    u = build_universes(custom.fixtures[:1], [FixtureState(intensity=1)], 0)
    assert list(u[0][:4]) == [255, 255, 255, 42]


def test_show_engine_whole_track():
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    rig = load_rig(None)
    eng = ShowEngine(rig.fixtures, "house")
    ctl = Controls()
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    for t in np.arange(0, tl.duration, 0.05):
        states = eng.render(tl.state_at(float(t)), ctl)
        for s in states:
            assert 0 <= s.intensity <= 1 and 0 <= s.pan <= 1 and 0 <= s.tilt <= 1
            assert s.strobe_hz <= ctl.max_strobe_hz
        if drop_t - 0.3 < t < drop_t - 0.05:
            assert all(s.intensity == 0 for s in states), "blackout right before the drop"
        if drop_t + 0.02 < t < drop_t + 0.1:
            assert max(s.intensity for s in states) > 0.85, "impact on the drop"
    ctl.blackout = True
    assert all(s.intensity == 0 for s in eng.render(tl.state_at(drop_t + 1), ctl))


@pytest.mark.parametrize("style", DROP_STYLES)
@pytest.mark.parametrize("rig_kinds", [None, "wash", "mover", "strobe"])
def test_every_drop_style_renders_a_whole_track(style, rig_kinds):
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    fixtures = load_rig(None).fixtures
    if rig_kinds:                       # degrade gracefully: rigs with only one kind of light
        fixtures = [f for f in fixtures if f.kind == rig_kinds]
        assert fixtures
    eng = ShowEngine(fixtures, "dubstep")
    ctl = Controls(drop_style=style, max_strobe_hz=8.0)
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    drop_end = next(s["end"] for s in tl.sections if s["kind"] == DROP)
    peak = 0.0
    for t in np.arange(0, tl.duration, 0.05):
        states = eng.render(tl.state_at(float(t)), ctl)
        for s in states:
            assert 0 <= s.intensity <= 1 and 0 <= s.pan <= 1 and 0 <= s.tilt <= 1
            assert 0 <= s.strobe_hz <= ctl.max_strobe_hz
            assert all(0 <= c <= 1 for c in (s.r, s.g, s.b))
        if drop_t - 0.3 < t < drop_t - 0.05:
            assert all(s.intensity == 0 for s in states), "blackout right before the drop"
        if drop_t + 0.02 < t < drop_t + 0.1:
            if rig_kinds != "strobe":   # the impact is pars + movers only (no strobes)
                assert max(s.intensity for s in states) > 0.85, "impact on the drop"
        if drop_t + 1.0 < t < drop_end:
            peak = max(peak, max(s.intensity for s in states))
    assert peak > 0.5, "style does something strong on this rig"


def test_drop_style_rotation_and_lock():
    for genre in GENRES:
        eng = ShowEngine(load_rig(None).fixtures, genre)
        assert set(DROP_ROTATION[genre]) <= set(DROP_STYLES)
        seen = {eng.drop_style_at(sb) for sb in range(0, 32 * len(DROP_ROTATION[genre]), 32)}
        assert seen == set(DROP_ROTATION[genre])
        assert eng.drop_style_at(70, "sweep") == "sweep"
        assert eng.drop_style_at(70, "nonsense") in DROP_ROTATION[genre]


def test_strobe_safety_holds_for_every_style():
    audio, _ = make_track(bpm=174)
    tl = analyze_audio(audio, SR)
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    for style in DROP_STYLES:
        eng = ShowEngine(load_rig(None).fixtures, "dnb")
        ctl = Controls(drop_style=style, strobe_enabled=False)
        for t in np.arange(drop_t - 1, drop_t + 6, 0.02):
            assert all(s.strobe_hz == 0 for s in eng.render(tl.state_at(float(t)), ctl))


# ---------------------------------------------------------------- audience blinders + crowd aiming
def _blinders(fixtures):
    return [i for i, f in enumerate(fixtures) if f.kind == "blinder"]


def test_blinder_profiles_and_effective_colour():
    rig = load_rig(None)
    bl = [f for f in rig.fixtures if f.kind == "blinder"]
    assert len(bl) == 2 and sorted(f.x for f in bl) == [0.3, 0.7]
    for name in ("blinder_1ch", "blinder_4ch"):
        assert BUILTIN_PROFILES[name].kind == "blinder"
    four = Fixture("b", BUILTIN_PROFILES["blinder_4ch"], address=1)
    assert four.render(FixtureState(intensity=1, r=1, g=0, b=0), 0) == [255, 255, 255, 255]
    e = bl[0].effective(FixtureState(intensity=1, r=1, g=0, b=0), 0)
    assert (e["r"], e["g"], e["b"]) == (1.0, 0.85, 0.6)


@pytest.mark.parametrize("style", DROP_STYLES)
def test_blinders_stay_dark_all_show(style):
    """Edward asked: no blinders at all, not before the drop, not on it, not in any drop style."""
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    rig = load_rig(None)
    bi = _blinders(rig.fixtures)
    eng = ShowEngine(rig.fixtures, "house")
    ctl = Controls(drop_style=style)
    for t in np.arange(0, tl.duration, 0.05):
        states = eng.render(tl.state_at(float(t)), ctl)
        for i in bi:
            s = states[i]
            assert s.intensity == 0 and s.strobe_hz == 0, (t, style)
            assert (s.r, s.g, s.b) == (1.0, 0.85, 0.6)

def test_blinders_dark_on_the_drop_impact_whatever_the_flags():
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    rig = load_rig(None)
    bi = _blinders(rig.fixtures)
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    st = tl.state_at(drop_t + 0.05)
    for ctl in (Controls(), Controls(strobe_enabled=False), Controls(blinders=False), Controls(blackout=True)):
        out = ShowEngine(rig.fixtures, "house").render(st, ctl)
        assert all(out[i].intensity == 0 for i in bi)
    # the rest of the rig still hits the impact
    out = ShowEngine(rig.fixtures, "house").render(st, Controls())
    assert max(fs.intensity for f, fs in zip(rig.fixtures, out) if f.kind == "wash") > 0.85

def test_live_mode_has_no_blinder_swell():
    from jaylights.state import MusicState
    rig = load_rig(None)
    eng = ShowEngine(rig.fixtures, "house")
    for beat in np.arange(0, 32, 0.25):
        st = MusicState(section=BUILD, section_index=0, beat=beat, beat_in_bar=beat % 4, section_progress=beat / 32,
                        next_section=None, beats_to_next=None)
        assert all(eng.render(st, Controls())[i].intensity == 0 for i in _blinders(rig.fixtures))


def test_crowd_sweep_aims_movers_at_the_crowd_without_blinders():
    from jaylights.state import MusicState
    rig = load_rig(None)
    eng = ShowEngine(rig.fixtures, "house")
    mk = lambda bib, kick: MusicState(section=DROP, section_index=1, section_beats=10 + bib, beat=10 + bib,
                                      beat_in_bar=bib, bar=2, kick=kick)
    ctl = Controls(drop_style="crowd_sweep")
    on = eng.render(mk(0.0, 1.0), ctl)
    for i in _blinders(rig.fixtures):
        assert on[i].intensity == 0
    for i, f in enumerate(rig.fixtures):       # movers are aimed at the crowd (dtilt <= -0.8)
        if f.kind == "mover":
            assert (on[i].tilt - f.tilt_center) * f.tilt_up < 0

def test_movers_snap_to_the_crowd_on_drop_impact_and_aim_up_in_builds():
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    rig = load_rig(None)
    movers = [(i, f) for i, f in enumerate(rig.fixtures) if f.kind == "mover"]
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    for style in DROP_STYLES:
        eng = ShowEngine(rig.fixtures, "house")
        ctl = Controls(drop_style=style)
        for t in np.arange(drop_t - 2, drop_t + 0.45, 0.05):
            states = eng.render(tl.state_at(float(t)), ctl)
            if t < drop_t - 0.4:
                for i, f in movers:   # building: aimed up
                    assert (states[i].tilt - f.tilt_center) * f.tilt_up > 0
        for i, f in movers:           # ~0.4 s into the impact: crowd side of home
            assert (states[i].tilt - f.tilt_center) * f.tilt_up < 0, style


def test_crowd_sweep_in_rotations_and_no_blinders_rig_safety():
    for genre in ("auto", "house", "progressive", "trance", "techno", "dubstep", "trap"):
        assert "crowd_sweep" in DROP_ROTATION[genre]
    rig = parse_rig(EXAMPLE_RIG + "\n[[fixture]]\nname='B'\nprofile='blinder_1ch'\naddress=70\n")
    assert rig.blinders_enabled
    rig.safety["blinders"] = False
    assert not rig.blinders_enabled


# ---------------------------------------------------------------- real tracks
# Per-bar features pasted from the web page's "Copy analysis" button (values x100),
# with the structure the user heard. Keeps real-world fixes from regressing.
import os as _os


def _load_bars(name, folder=None):
    m = {}
    keys = ("kick", "low", "energy", "high", "tension", "density")
    with open(_os.path.join(folder or _os.path.join(_os.path.dirname(__file__), "real_tracks"), name)) as f:
        for line in f:
            k, _, v = line.partition(":")
            if k.strip() not in keys:
                continue  # header lines, live_* trace lines from newer pastes
            try:
                m[k.strip()] = np.array([float(x) for x in v.split(",")]) / 100
            except ValueError:
                continue
    return m


def test_real_not_even_love_builds():
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.27, 1.846  # first downbeat (s), bar length (s) at 130 BPM
    secs = label_sections(_load_bars("not_even_love.txt"))
    builds = [t0 + s.start_bar * bar for s in secs if s.kind == "build"]
    drops = [t0 + s.start_bar * bar for s in secs if s.kind == "drop"]
    # user: build 1:08 -> drop 1:15 ; build 2:15 -> drop 2:29
    assert any(abs(b - 68) < 2 for b in builds), builds
    assert any(abs(b - 134) < 2 for b in builds), builds
    assert any(abs(d - 75) < 2 for d in drops), drops
    assert any(abs(d - 149) < 2 for d in drops), drops
    # user: 1:45 -> 2:15 is the groove (bass dips, kick keeps going), not a drop/breakdown
    for s in secs:
        a, b = t0 + s.start_bar * bar, t0 + s.end_bar * bar
        if a < 133 and b > 107:  # overlaps 1:47 - 2:13
            assert s.kind == "groove", (s, round(a), round(b))


def test_real_chicken_soup_bright_drops():
    """Trap: the groove has MORE sub than the drops (gritty mid-range growl drops)."""
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.05, 1.791  # first downbeat (s), bar length (s) at 134 BPM
    secs = label_sections(_load_bars("chicken_soup.txt"))

    def kind_at(t):
        return next(s.kind for s in secs if t0 + s.start_bar * bar <= t < t0 + s.end_bar * bar)

    # user: build 0:28, a 2nd more intense build 0:36 (still build, not a drop!), the beat
    # pauses at the peak 0:41, drop 0:43 -> 1:11, groove 1:11 -> 1:33, build 1:33 (pause
    # ~1:45), drop ~1:47 -> 2:15, outro. Second half repeats the first exactly, 36 bars later.
    for t, want in [(12, "groove"), (25, "groove"), (31, "build"), (38, "build"), (42, "build"),
                    (44, "drop"), (60, "drop"), (70, "drop"), (75, "groove"), (90, "groove"),
                    (96, "build"), (106, "build"), (109, "drop"), (130, "drop"), (140, "outro")]:
        assert kind_at(t) == want, (t, want, secs)
    drops = [t0 + s.start_bar * bar for s in secs if s.kind == "drop"]
    builds = [t0 + s.start_bar * bar for s in secs if s.kind == "build"]
    # the first drop opens on a sub-less bar right after the pause bar: must not be skipped
    assert len(drops) == 2 and abs(drops[0] - 43) < 1 and abs(drops[1] - 107.5) < 1, drops
    assert len(builds) == 2 and abs(builds[0] - 28) < 2 and abs(builds[1] - 93) < 2, builds


def test_real_love_sosa_hook_vs_drop():
    """Trap: the hook (vocal + hi-hat rolls) is as loud as the drop. The drops are what land
    after the sub cuts out; the build runs from the end of the hook to the drop."""
    from jaylights.analysis.sections import label_sections

    t0, bar = 1.34, 1.714  # first downbeat (s), bar length (s) at 140 BPM
    secs = label_sections(_load_bars("love_sosa.txt"))

    def kind_at(t):
        return next(s.kind for s in secs if t0 + s.start_bar * bar <= t < t0 + s.end_bar * bar)

    # user: intro -> 0:26, groove 0:26 -> 0:41, build 0:41 (2nd build 0:55), drop 1:01 -> 1:29
    # (vocal cut ~1:15 stays drop), groove 1:29 -> 2:10 (hook again ~1:44), build 2:10
    # (2nd build 2:37), drop 2:51 -> 3:20, outro
    for t, want in [(10, "intro"), (30, "groove"), (38, "groove"), (45, "build"), (52, "build"), (58, "build"),
                    (63, "drop"), (75, "drop"), (85, "drop"), (95, "groove"), (106, "groove"), (125, "groove"),
                    (2 * 60 + 15, "build"), (2 * 60 + 40, "build"), (2 * 60 + 48, "build"),
                    (2 * 60 + 53, "drop"), (3 * 60 + 10, "drop"), (3 * 60 + 25, "outro")]:
        assert kind_at(t) == want, (t, want, secs)
    starts = lambda k: [t0 + s.start_bar * bar for s in secs if s.kind == k]
    drops, builds = starts("drop"), starts("build")
    assert len(drops) == 2 and abs(drops[0] - 61) < 1 and abs(drops[1] - 171) < 1, drops
    assert len(builds) == 2 and abs(builds[0] - 41) < 1 and abs(builds[1] - 130) < 1, builds


def test_real_breathe_it_out():
    """Melodic dubstep (Seven Lions & Fiora, 150 BPM): a long kick-running breakdown after a short intro, a
    short sub fade (breakdown) before the 2nd groove, a build that runs into a dip, and a FAKE-OUT: a loud
    8-bar "drop" at 2:46 that leads straight into build 2 and the real, brighter drop at 3:19."""
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.03, 1.6
    secs = label_sections(_load_bars("breathe_it_out.txt"))

    def kind_at(t):
        return next(s.kind for s in secs if t0 + s.start_bar * bar <= t < t0 + s.end_bar * bar)

    # user: intro 0:00, breakdown 0:06 (kick going, sub and energy under the groove), groove 0:56,
    # breakdown 1:49 (sub fades), groove 2:01, build 2:26, breakdown 2:40, groove 2:46 (the fake-out),
    # build 2:59, drop 3:19 (the only one), outro 4:03
    for t, want in [(3, "intro"), (10, "breakdown"), (40, "breakdown"), (53, "breakdown"), (62, "groove"), (90, "groove"),
                    (105, "groove"), (112, "breakdown"), (118, "breakdown"), (125, "groove"), (140, "groove"),
                    (152, "build"), (165, "breakdown"), (170, "groove"), (175, "groove"), (182, "build"), (192, "build"),
                    (200, "drop"), (230, "drop"), (250, "outro")]:
        assert kind_at(t) == want, (t, want, secs)
    starts = lambda k: [t0 + s.start_bar * bar for s in secs if s.kind == k]
    drops, builds = starts("drop"), starts("build")
    assert len(drops) == 1 and abs(drops[0] - 199) < bar, drops
    assert len(builds) == 2 and abs(builds[0] - 146) < 2 * bar and abs(builds[1] - 179) < 2 * bar, builds


def test_real_call_on_me():
    """Melodic dubstep (Seven Lions feat. Vancouver Sleep Clinic, 138 BPM). After drop 1 the kick and most of
    the sub stay in, but it's clearly quieter and darker than the groove: that's the breakdown (2:50 to 3:18),
    then a groove at the first groove's level (3:18 to 3:38), the build and drop 2."""
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.87, 1.742
    secs = label_sections(_load_bars("call_on_me.txt"))

    def kind_at(t):
        return next(s.kind for s in secs if t0 + s.start_bar * bar <= t < t0 + s.end_bar * bar)

    # user: intro 0:00, breakdown 0:14, groove 0:40, (build) drop 2:00, breakdown 2:50, groove 3:18,
    # (build 3:38) drop 3:45, outro at the end
    for t, want in [(5, "intro"), (25, "breakdown"), (45, "groove"), (100, "groove"), (125, "drop"), (165, "drop"),
                    (175, "breakdown"), (190, "breakdown"), (200, "groove"), (215, "groove"), (220, "build"),
                    (230, "drop"), (270, "drop"), (285, "outro")]:
        assert kind_at(t) == want, (t, want, secs)
    starts = lambda k: [t0 + s.start_bar * bar for s in secs if s.kind == k]
    drops = starts("drop")
    assert len(drops) == 2 and abs(drops[0] - 120.5) < bar and abs(drops[1] - 225.4) < bar, drops
    brk = [s for s in secs if s.kind == "breakdown"][-1]
    assert abs(t0 + brk.start_bar * bar - 170) < bar and abs(t0 + brk.end_bar * bar - 198) < bar, brk


def test_fakeout_needs_a_short_drop_and_a_brighter_one():
    """The fake-out rule must not touch ordinary drops: the 16-bar drops of Chicken Soup and the 12/16/20-bar
    drops of Not Even Love and Love Sosa keep every drop."""
    from jaylights.analysis.sections import label_sections

    for name, n_drops in [("chicken_soup.txt", 2), ("not_even_love.txt", 3), ("love_sosa.txt", 2)]:
        secs = label_sections(_load_bars(name))
        assert sum(s.kind == "drop" for s in secs) == n_drops, (name, secs)


def test_real_tracks_python_matches_js():
    import json
    import shutil
    import subprocess

    import pytest

    from jaylights.analysis.live_sections import simulate_live_bars
    from jaylights.analysis.sections import label_sections

    if not shutil.which("node"):
        pytest.skip("node not installed")
    root = _os.path.dirname(_os.path.dirname(__file__))
    out = subprocess.run(["node", _os.path.join(root, "tools", "real_tracks_js.js")], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        r = json.loads(line)
        py = [[s.kind, s.start_bar, s.end_bar] for s in label_sections(_load_bars(r["name"]))]
        assert py == r["sections"], (r["name"], py, r["sections"])
        # the causal live simulation (bar by bar, past only) must match too
        live = [[s.kind, s.start_bar, s.end_bar] for s in simulate_live_bars(_load_bars(r["name"]))]
        assert live == r["live"], (r["name"], live, r["live"])
        # build stage-2 bars: offline and causal, same in both ports
        m = _load_bars(r["name"])
        assert [s.stage2_bar for s in label_sections(m) if s.kind == "build"] == r["stage2"], r["name"]
        assert [s.stage2_bar for s in simulate_live_bars(m) if s.kind == "build"] == r["live_stage2"], r["name"]


# ---------------------------------------------------------------- build stage 2 (the 2nd, more intense build)
def _stage2_times(secs, t0, bar):
    """[(build start s, stage-2 s or None)] for every build."""
    return [(t0 + s.start_bar * bar, None if s.stage2_bar is None else t0 + s.stage2_bar * bar)
            for s in secs if s.kind == "build"]


def test_real_chicken_soup_build_stage2():
    from jaylights.analysis.live_sections import simulate_live_bars
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.05, 1.791
    m = _load_bars("chicken_soup.txt")
    # user: build 0:28, 2nd build 0:36; second half: build 1:33, same 2nd stage 36 bars later (1:40)
    for secs in (label_sections(m), simulate_live_bars(m)):
        got = _stage2_times(secs, t0, bar)
        assert len(got) == 2 and all(g[1] is not None for g in got), got
        assert abs(got[0][1] - 36) <= bar and abs(got[1][1] - 100.3) <= bar, got


def test_real_love_sosa_build_stage2():
    from jaylights.analysis.live_sections import simulate_live_bars
    from jaylights.analysis.sections import label_sections

    t0, bar = 1.34, 1.714
    m = _load_bars("love_sosa.txt")
    # user: build 0:41, 2nd build 0:55; build 2:10, 2nd build 2:37
    got = _stage2_times(label_sections(m), t0, bar)
    assert len(got) == 2 and abs(got[0][1] - 55) <= bar and abs(got[1][1] - 157) <= bar, got
    live = _stage2_times(simulate_live_bars(m), t0, bar)   # causal: it can only see the cut once the sub is gone
    assert len(live) == 2 and abs(live[0][1] - 55) <= bar and abs(live[1][1] - 157) <= bar, live


def test_real_not_even_love_build_stage2():
    from jaylights.analysis.live_sections import simulate_live_bars
    from jaylights.analysis.sections import label_sections

    t0, bar = 0.27, 1.846
    m = _load_bars("not_even_love.txt")
    for secs in (label_sections(m), simulate_live_bars(m)):
        for s in secs:   # short builds: no 2nd stage (at most the last 2 bars before the drop)
            if s.kind == "build" and s.stage2_bar is not None:
                assert s.end_bar - s.stage2_bar <= 2, (s, secs)


def test_timeline_build_stage_in_state_and_json(tmp_path):
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    b = next(s for s in tl.sections if s["kind"] == BUILD)
    assert "stage2_beat" in b
    b["stage2_beat"] = b["start_beat"] + 8     # pretend stage 2 starts two bars in
    t_stage1 = float(tl.beats[b["start_beat"] + 4]) + 0.01
    t_stage2 = float(tl.beats[b["start_beat"] + 9])
    assert tl.state_at(t_stage1).build_stage == 1 and tl.state_at(t_stage2).build_stage == 2
    assert tl.state_at(t_stage1).build_stage2_ahead and not tl.state_at(t_stage2).build_stage2_ahead
    assert tl.state_at(0.1).build_stage == 0 or tl.state_at(0.1).section == BUILD
    drop_t = next(s["start"] for s in tl.sections if s["kind"] == DROP)
    assert tl.state_at(drop_t + 0.5).build_stage == 0          # only builds have a stage
    path = tmp_path / "t.json"
    tl.save(str(path))
    from jaylights.analysis.offline import Timeline
    assert Timeline.load(str(path)).state_at(t_stage2).build_stage == 2


def test_live_analyzer_reports_build_stage():
    audio, _ = make_track(bpm=128)
    la = LiveAnalyzer(SR, (90.0, 190.0), 0.0)
    seen = set()
    for i in range(0, len(audio), 512):
        la.push(audio[i:i + 512])
        st = la.state
        assert (st.build_stage in (1, 2)) == (st.section == BUILD)
        seen.add(st.build_stage)
    assert 1 in seen


def _build_state(**kw):
    from jaylights.state import MusicState
    d = dict(section="build", section_index=3, section_progress=0.55, section_beats=20.0, bpm=140.0, build_stage=1,
             next_section=DROP, beats_to_next=20.0, energy=0.7, low=0.5, mid=0.5, high=0.7)
    d.update(kw)
    return MusicState(**d)


def _build_frames(stage, ctl, genre="trap", beats=8.0, **kw):
    """Render a build for `beats` beats at 30 fps through one engine; returns [(state, [FixtureState])]."""
    eng = ShowEngine(load_rig(None).fixtures, genre)
    out = []
    for k in range(int(beats / 140 * 60 * 30)):
        beat = 100 + k * 140 / 60 / 30
        st = _build_state(build_stage=stage, beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4), **kw)
        out.append((st, eng.render(st, ctl)))
    return out


def test_build_stage2_steps_up_with_strobes_on():
    ctl = Controls()
    kinds = [f.kind for f in load_rig(None).fixtures]
    s1, s2 = _build_frames(1, ctl), _build_frames(2, ctl)

    def stats(frames):
        pars = [[fs[i].intensity for i, k in enumerate(kinds) if k == "wash"] for _, fs in frames]
        white = [min(fs[i].r, fs[i].g, fs[i].b) for _, fs in frames for i, k in enumerate(kinds) if k == "wash"]
        return np.mean(pars), np.min(pars), np.mean(white)
    m1, lo1, w1 = stats(s1)
    m2, lo2, w2 = stats(s2)
    assert m2 > m1 + 0.15 and lo2 >= 0.55 and lo1 < 0.3, (m1, lo1, m2, lo2)   # pars: brighter and never dark
    assert w2 > w1 + 0.1 and w2 >= 0.69, (w1, w2)                             # colour: paler (never a white wall)
    mv = [i for i, k in enumerate(kinds) if k == "mover"]
    assert all(fs[i].intensity == 1.0 for _, fs in s2 for i in mv)
    assert all(fs[i].intensity == 0 for _, fs in s1 + s2 for i, k in enumerate(kinds) if k in ("strobe", "blinder"))   # no strobes in builds
    assert all(fs[i].strobe_hz <= ctl.max_strobe_hz for _, fs in s2 for i in range(len(kinds)))


def test_single_stage_build_keeps_the_full_ramp_and_two_stage_build_is_capped():
    from jaylights.show import BUILD_WHITE

    ctl = Controls()
    kinds = [f.kind for f in load_rig(None).fixtures]
    wash = [i for i, k in enumerate(kinds) if k == "wash"]

    def look(**kw):
        fr = _build_frames(1, ctl, section_progress=0.95, beats_to_next=20.0, beats=4.0, **kw)
        return (np.mean([min(fs[i].r, fs[i].g, fs[i].b) for _, fs in fr for i in wash]),
                np.mean([fs[i].intensity for _, fs in fr for i in wash]))
    w_single, i_single = look()                              # no stage 2 ahead: the original ramp at p = 0.95
    assert w_single == pytest.approx(BUILD_WHITE * 0.95 ** 1.5, abs=0.02)  # colour drains only part way to white
    # chase speed is limited by the strobe-rate cap (10 Hz at 140 BPM = 16ths, never 32nds): the washes still gate
    # dark between subdivisions and peak high, but never flash faster than the cap
    fr = _build_frames(1, ctl, section_progress=0.95, beats=4.0)
    vals = [fs[wash[0]].intensity for _, fs in fr]
    assert min(vals) < 0.1 and max(vals) > 0.9
    flashes = sum(1 for x, y in zip(vals, vals[1:]) if y > x + 0.3)   # rising edges
    assert flashes / (4.0 * 60 / 140) <= ctl.max_strobe_hz + 0.5, flashes
    w_cap, _ = look(build_stage2_ahead=True)                 # a stage 2 is coming: stage 1 tops out at 0.74
    assert w_cap == pytest.approx(BUILD_WHITE * 0.74 ** 1.5, abs=0.02) and w_cap < w_single - 0.1
    w2 = np.mean([min(fs[i].r, fs[i].g, fs[i].b) for _, fs in _build_frames(2, ctl, section_progress=0.95) for i in wash])
    assert w2 > w_single > w_cap + 0.1                       # stage 2 jumps past the capped stage 1


def test_build_stage2_with_strobes_off_has_no_strobe_output_but_still_steps_up():
    kinds = [f.kind for f in load_rig(None).fixtures]
    for ctl in (Controls(strobe_enabled=False), Controls(strobe_enabled=False, blinders=False)):
        s1, s2 = _build_frames(1, ctl), _build_frames(2, ctl)
        for _, fs in s2:
            for i, k in enumerate(kinds):
                assert fs[i].strobe_hz == 0
                if k == "strobe":
                    assert fs[i].intensity == 0, "no strobe output when strobes are off"
                if k == "blinder" and not ctl.blinders:
                    assert fs[i].intensity == 0
        # still obviously a step up from pars / movers / colour alone, and no fast wash flashing (cap 2 Hz)
        par = lambda frames: np.mean([fs[i].intensity for _, fs in frames for i, k in enumerate(kinds) if k == "wash"])
        white = lambda frames: np.mean([min(fs[i].r, fs[i].g, fs[i].b) for _, fs in frames for i, k in enumerate(kinds) if k == "wash"])
        assert par(s2) > par(s1) + 0.15 and white(s2) > white(s1) + 0.1
    # the blinders flag alone must not touch the washes' step: blinders stay dark through stage 2 anyway
    assert all(fs[i].intensity == 0 for _, fs in _build_frames(2, Controls(blinders=False)) for i, k in enumerate(kinds) if k == "blinder")


def test_build_stage2_fallback_blackout_and_flag_absent():
    ctl = Controls()
    eng = ShowEngine(load_rig(None).fixtures, "trap")
    # the breath before a KNOWN drop still goes fully dark, stage 2 or not
    st = _build_state(build_stage=2, beat=100.0, beats_to_next=0.5)
    assert all(s.intensity == 0 for s in eng.render(st, ctl))
    # flag absent (build_stage 0) + sub gone = stage 2; sub present = stage 1
    kinds = [f.kind for f in load_rig(None).fixtures]
    def par_mean(**kw):
        e = ShowEngine(load_rig(None).fixtures, "trap")
        fr = [e.render(_build_state(beat=100 + k * 0.1, beat_in_bar=(100 + k * 0.1) % 4, **kw), ctl) for k in range(40)]
        return np.mean([fs[i].intensity for fs in fr for i, k in enumerate(kinds) if k == "wash"])
    assert par_mean(build_stage=0, low=0.02) == pytest.approx(par_mean(build_stage=2, low=0.02))
    assert par_mean(build_stage=0, low=0.8) == pytest.approx(par_mean(build_stage=1, low=0.8))
    assert par_mean(build_stage=2) > par_mean(build_stage=1) + 0.1


def test_show_python_matches_js_on_builds(tmp_path):
    import json
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not installed")
    fixtures = load_rig(None).fixtures
    d = {"fixtures": [dict(kind=f.kind, index=f.index, group_size=f.group_size, x=f.x, pan_center=f.pan_center, tilt_center=f.tilt_center,
                           pan_span=f.pan_span, tilt_span=f.tilt_span, tilt_up=f.tilt_up) for f in fixtures], "genre": "trap"}
    states = []
    for stage, ahead in ((1, False), (1, True), (2, False), (0, False)):
        for k in range(60):
            beat = 100 + k * 0.2
            st = _build_state(build_stage=stage, beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4), low=0.05 if stage == 0 else 0.5,
                              beats_to_next=20.0 - k * 0.2, snare=0.3 if k % 5 == 0 else 0.0, kick=0.5,
                              build_stage2_ahead=ahead, section_progress=0.2 + k * 0.013)
            states.append(st)
    root = _os.path.dirname(_os.path.dirname(__file__))
    for ctl in (Controls(), Controls(strobe_enabled=False, blinders=False)):
        d["ctl"] = {"maxStrobe": ctl.max_strobe_hz, "strobeEnabled": ctl.strobe_enabled, "blinders": ctl.blinders, "dropStyle": "auto"}
        d["states"] = [s.to_dict() for s in states]
        path = tmp_path / "show.json"
        path.write_text(json.dumps(d))
        js = json.loads(subprocess.run(["node", _os.path.join(root, "tools", "show_js.js"), str(path)], capture_output=True, text=True, check=True).stdout)
        eng = ShowEngine(fixtures, "trap")
        for st, jf in zip(states, js):
            for fs, jv in zip(eng.render(st, ctl), jf):
                py = [fs.intensity, fs.r, fs.g, fs.b, fs.strobe_hz, fs.pan, fs.tilt]
                assert py == pytest.approx(jv, abs=1e-6), (st.build_stage, py, jv)


def test_load_bars_ignores_header_and_live_trace_lines(tmp_path):
    (tmp_path / "x.txt").write_text("# header: bpm 128\nkick: 10,20\nlow: 30,40\nlive_sec: G,B\nlive_low: 1,2\nlive_lock: 1,0\nnotes: n/a\n")
    m = _load_bars("x.txt", folder=str(tmp_path))
    assert sorted(m) == ["kick", "low"] and list(m["low"]) == [0.3, 0.4]


# ---------------------------------------------------------------- live (causal) on real tracks
def _live_secs(name, t0, bar):
    """Bar-by-bar causal sections as (kind, start s, end s, bars)."""
    from jaylights.analysis.live_sections import simulate_live_bars
    return [(s.kind, t0 + s.start_bar * bar, t0 + s.end_bar * bar, s.end_bar - s.start_bar)
            for s in simulate_live_bars(_load_bars(name))]


def _check_live(secs, bar, drops, builds, max_sections, extra_drops=()):
    """Shared live targets: every real drop called within a bar of its start, nothing else,
    no flicker, a build before every drop, no more than max_sections sections."""
    got = [a for k, a, b, n in secs if k == "drop"]
    for T in drops:
        assert any(-1.0 <= a - T <= bar for a in got), (T, got)
    others = [a for a in got if not any(-1.0 <= a - T <= bar for T in drops)]
    assert all(any(abs(a - X) <= bar for X in extra_drops) for a in others), ("false drops", others, secs)
    assert len(secs) <= max_sections, (len(secs), secs)
    for i, (k, a, b, n) in enumerate(secs):  # a section holds >= 2 bars, except the 1-bar run-up to a drop
        assert n >= 2 or (k == "build" and i + 1 < len(secs) and secs[i + 1][0] == "drop"), ("flicker", secs[i], secs)
    for D, B0 in zip(drops, builds):  # live can only call a build late, but it must call it before the drop
        assert any(k == "build" and a >= B0 - bar and b > B0 and b <= D + bar for k, a, b, n in secs), (B0, D, secs)


def _kind_at(secs, t):
    return next(k for k, a, b, n in secs if a <= t < b)


def test_real_not_even_love_live():
    t0, bar = 0.27, 1.846
    secs = _live_secs("not_even_love.txt", t0, bar)
    # user: build 1:08 -> drop 1:15; build 2:15 -> drop 2:29. (3:06 build -> 3:14 is the same pause + slam
    # pattern; the sub only dips 0.03 short of the cut threshold there, so live holds the drop through it.)
    _check_live(secs, bar, [75, 149], [68, 134], 10)
    for t in (110, 115, 120, 125, 130):  # 1:45 -> 2:15 stays groove: no drop, no breakdown
        assert _kind_at(secs, t) == "groove", (t, secs)


def test_real_chicken_soup_live():
    t0, bar = 0.05, 1.791
    secs = _live_secs("chicken_soup.txt", t0, bar)
    # user: build 0:28 (2nd build 0:36), pause 0:41, drop 0:43 -> 1:11, groove, build 1:33, drop ~1:47.5
    _check_live(secs, bar, [43, 107.5], [28, 93], 10)
    assert _kind_at(secs, 37.7) == "build"  # the 2nd, more intense build is not a drop
    assert _kind_at(secs, 41.5) == "build"


def test_real_love_sosa_live():
    t0, bar = 1.34, 1.714
    secs = _live_secs("love_sosa.txt", t0, bar)
    # user: groove 0:26, build 0:41 (2nd build 0:55), drop 1:01, vocal cut 1:15 stays drop, groove 1:29,
    # build 2:10 (2nd build 2:37), drop 2:51
    _check_live(secs, bar, [61, 171], [41, 130], 10)
    for t in (75.5, 76, 77):  # the vocal cut
        assert _kind_at(secs, t) == "drop", (t, secs)
    for t in (2 * 60 + 40, 2 * 60 + 45, 2 * 60 + 49):  # the sub comes back in the 2nd build, no drop yet
        assert _kind_at(secs, t) == "build", (t, secs)


def test_real_breathe_it_out_live():
    t0, bar = 0.03, 1.6
    secs = _live_secs("breathe_it_out.txt", t0, bar)
    # the real drop 3:19 is called within a bar. Live can't see ahead, so it may call the 2:46 fake-out and
    # the 3:12 build climax a drop, but only if it then drops back to build and calls 3:19 again.
    _check_live(secs, bar, [199], [179], 14, extra_drops=(166, 192))
    drops = [(a, b) for k, a, b, n in secs if k == "drop"]
    for a, b in drops:
        if abs(a - 199) > bar:  # a false-start drop must be cut by a build before the real one
            assert any(k == "build" and a < x < 199 for k, x, y, n in secs), (a, secs)
    # a sub that fades for 8 bars and comes back at the first groove's loudness (2:01) is the groove, not a drop;
    # the same goes for 0:20 and 0:45 (kick-running melody part)
    for t in (20, 45, 121, 125, 140):
        assert _kind_at(secs, t) != "drop", (t, secs)
    assert _kind_at(secs, 205) == "drop" and _kind_at(secs, 240) == "drop"


def test_live_bar_features_and_sections_python_matches_js(tmp_path):
    """The causal bar features (rolling-percentile normalisation) and the section machine on top of
    them must be the same in Python and in web/engine.js, bar for bar."""
    import json
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not installed")
    audio, _ = make_track(bpm=128)
    path = tmp_path / "t.f32"
    audio.astype("<f4").tofile(path)
    root = _os.path.dirname(_os.path.dirname(__file__))
    out = subprocess.run(["node", _os.path.join(root, "tools", "js_runner.js"), str(path), str(SR), "auto"],
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out)["live"]["bars"]
    la = LiveAnalyzer(SR, (90.0, 190.0), 0.0)
    for i in range(0, len(audio), 512):
        la.push(audio[i:i + 512])
    py = la.bar_trace
    assert len(py) == len(js) > 40
    # float32 (numpy) vs float64 (JS) feature maths makes a few bars drift a little, so: tight on average, close on most
    for k in ("kick", "low", "energy", "high", "tension", "density"):
        d = np.array([abs(a[k] - b[k]) for a, b in zip(py, js)])
        assert d.mean() < 0.02 and np.mean(d < 0.05) > 0.9, (k, d.mean(), np.mean(d < 0.05))
    same = np.mean([a["section"] == b["section"] for a, b in zip(py, js)])
    assert same > 0.9, same
    kinds = {a["section"] for a in py}
    assert DROP in kinds and BUILD in kinds  # the synthetic track's build + drop are heard live


def _mid_bar_track(bpm=128):
    """Synthetic track whose breakdown starts 2 beats into a bar (beat 162) and whose groove comes back
    2 beats before a bar line (beat 190); the drops stay on the bar line. Returns (audio, truth_s dict)."""
    base = [("intro", 8), ("groove", 8), ("build", 8)]
    tail = [("build", 8), ("drop", 16), ("outro", 8)]
    x, _ = make_track(bpm, base + [("drop", 16), ("breakdown", 8), ("groove", 8)] + tail)
    y, _ = make_track(bpm, base + [("drop", 24), ("breakdown", 8), ("groove", 8)] + tail)
    beat = 60.0 / bpm

    def B(k):
        return int(round(k * beat * SR))

    a = np.concatenate([y[:B(162)], x[B(164):B(192)], x[B(192):B(224)], x[B(200):B(202)], x[B(224):]])
    return a, {"breakdown": 162 * beat, "groove": 190 * beat, "bar_breakdown": 160 * beat, "bar_groove": 192 * beat}


def test_mid_bar_boundaries_are_refined_to_the_beat():
    import jaylights.analysis.offline as off

    a, truth = _mid_bar_track()
    beat = 60.0 / 128
    tl = analyze_audio(a, SR)
    starts = {s["kind"]: [] for s in tl.sections}
    for s in tl.sections:
        starts[s["kind"]].append(s["start"])
    bd = next(s for s in tl.sections if s["kind"] == "breakdown")
    gr = next(s for s in tl.sections[tl.sections.index(bd) + 1:] if s["kind"] == "groove")
    assert abs(bd["start"] - truth["breakdown"]) <= beat * 1.01, (bd, truth)
    assert abs(gr["start"] - truth["groove"]) <= beat * 1.01, (gr, truth)
    assert bd["start"] != pytest.approx(truth["bar_breakdown"], abs=0.2)  # it really moved off the bar line
    # sections stay contiguous, ordered, with the end of one == the start of the next (time and beat)
    for p, n in zip(tl.sections, tl.sections[1:]):
        assert p["end"] == n["start"] and p["end_beat"] == n["start_beat"] and p["start_beat"] < p["end_beat"]
    # drops stay exactly where the un-refined analysis put them (on the bar line)
    saved, off.refine_boundaries = off.refine_boundaries, (lambda *a, **k: None)
    try:
        raw = analyze_audio(a, SR)
    finally:
        off.refine_boundaries = saved
    assert [s["kind"] for s in raw.sections] == [s["kind"] for s in tl.sections]
    for r, s in zip(raw.sections, tl.sections):
        if s["kind"] == "drop":
            assert r["start_beat"] == s["start_beat"] and r["start"] == s["start"]
    # the pre-drop logic keeps working: one beat before a drop the state says drop is next, within 1 beat
    drop = next(s for s in tl.sections if s["kind"] == "drop")
    st = tl.state_at(drop["start"] - 0.5 * beat)
    assert st.next_section == DROP and 0 < st.beats_to_next <= 1.0


def test_mid_bar_refinement_python_matches_js(tmp_path):
    import json
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not installed")
    a, _ = _mid_bar_track()
    tl = analyze_audio(a, SR)
    path = tmp_path / "m.f32"
    a.astype("<f4").tofile(path)
    root = _os.path.dirname(_os.path.dirname(__file__))
    out = subprocess.run(["node", _os.path.join(root, "tools", "js_runner.js"), str(path), str(SR), "auto"],
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out)["sections"]
    assert [s["kind"] for s in js] == [s["kind"] for s in tl.sections]
    for p, j in zip(tl.sections, js):
        assert abs(p["start"] - j["start"]) < 0.03, (p, j)
        assert abs(p["end"] - j["end"]) < 0.03, (p, j)


def test_show_python_matches_js_on_every_look(tmp_path):
    """Every groove / breakdown look, the "fill" build and every drop style render the same in show.py and
    web/engine.js."""
    import json
    import shutil
    import subprocess

    from jaylights.show import GROOVE_LOOKS, LOOK_BEATS
    from jaylights.state import MusicState

    if not shutil.which("node"):
        pytest.skip("node not installed")
    fixtures = load_rig(None).fixtures
    root = _os.path.dirname(_os.path.dirname(__file__))
    fx = [dict(kind=f.kind, index=f.index, group_size=f.group_size, x=f.x, pan_center=f.pan_center, tilt_center=f.tilt_center,
               pan_span=f.pan_span, tilt_span=f.tilt_span, tilt_up=f.tilt_up) for f in fixtures]

    def frames(section, si, sb0, n=48, quiet=False, **kw):
        out = []
        for k in range(n):
            sb = sb0 + k * 0.37
            beat = 200 + sb
            out.append(MusicState(section=section, section_index=si, section_beats=sb, beat=beat, beat_in_bar=beat % 4,
                                  bar=int(beat // 4), bpm=128.0, kick=0.0 if quiet else max(0.0, 1 - (beat % 1) * 3), snare=0.8 if k % 7 == 3 else 0.0,
                                  hat=0.9 if k % 5 == 0 else 0.1, low=0.7, mid=0.5, high=0.6, energy=0.75, section_progress=k / 50, **kw))
        return out

    cases = []
    for si in range(len(GROOVE_LOOKS)):
        cases.append(("auto", frames("groove", si, 0.0)))
        cases.append(("auto", frames("intro", si, LOOK_BEATS)))
        cases.append(("auto", frames("groove", si, 0.0, quiet=True)))
    cases.append(("auto", frames("breakdown", 1, 0.0, next_section="build", beats_to_next=20.0)))
    cases.append(("auto", frames("breakdown", 2, 0.0)))
    for si in range(5):   # every build look (BUILD_LOOKS by section index)
        cases.append(("auto", frames("build", si, 0.0, build_stage=1, next_section=DROP, beats_to_next=30.0)))
    for style in DROP_STYLES:
        cases.append((style, frames("drop", 2, 4.0)))
    cases.append(("auto", frames("drop", 2, 4.0)))   # auto on the first drop: capped, strobes saved
    cases.append(("auto", frames("breakdown", 3, 0.0, quiet=True)))   # vocal breakdown: movers nearly frozen
    for style, states in cases:
        for ctl in (Controls(drop_style=style), Controls(drop_style=style, strobe_enabled=False, blinders=False)):
            pal = [[1.0, 0.0, 0.5], [0.0, 0.6, 1.0]]
            d = {"fixtures": fx, "genre": "dubstep", "states": [st.to_dict() for st in states], "palette": pal,
                 "ctl": {"maxStrobe": ctl.max_strobe_hz, "strobeEnabled": ctl.strobe_enabled, "blinders": ctl.blinders, "dropStyle": style}}
            path = tmp_path / "show.json"
            path.write_text(json.dumps(d))
            js = json.loads(subprocess.run(["node", _os.path.join(root, "tools", "show_js.js"), str(path)],
                                           capture_output=True, text=True, check=True).stdout)
            eng = ShowEngine(fixtures, "dubstep")
            eng._pick_palette = lambda kind, e=eng, p=pal: setattr(e, "palette", [tuple(c) for c in p])
            for st, jf in zip(states, js):
                for f, fs, jv in zip(fixtures, eng.render(st, ctl), jf):
                    py = [fs.intensity, fs.r, fs.g, fs.b, fs.strobe_hz, fs.pan, fs.tilt]
                    assert py == pytest.approx(jv, abs=1e-6), (st.section, st.section_index, style, f.name, py, jv)


def test_new_looks_light_up_and_vary():
    """Each new look actually puts light on the pars and isn't a static wash."""
    from jaylights.show import GROOVE_LOOKS
    from jaylights.state import MusicState

    fixtures = load_rig(None).fixtures
    pars = [i for i, f in enumerate(fixtures) if f.kind == "wash"]
    looks = [("groove", si, "auto") for si in range(len(GROOVE_LOOKS))] + [("breakdown", 1, "auto")]
    looks += [("drop", 1, s) for s in ("ripple", "color_bomb", "flyout", "ballyhoo")]
    for section, si, style in looks:
        eng = ShowEngine(fixtures, "house")
        seen = []
        for k in range(64):
            beat = 40 + k * 0.25
            st = MusicState(section=section, section_index=si, section_beats=4 + k * 0.25, beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4),
                            kick=max(0.0, 1 - (beat % 1) * 3), hat=0.8 if k % 3 == 0 else 0.0, energy=0.7, mid=0.5, section_progress=k / 64)
            out = eng.render(st, Controls(drop_style=style))
            seen.append([(round(out[i].intensity, 3), round(out[i].r, 2), round(out[i].g, 2), round(out[i].b, 2)) for i in pars])
        assert max(v[0] for fr in seen for v in fr) > 0.25, (section, si, style)
        assert len({tuple(fr) for fr in seen}) > 4, (section, si, style)


def test_lights_follow_the_music():
    """Adaptive: with no kick a groove look melts into a soft wave (no hard flashing), and a quiet breakdown is
    dimmer than a loud one. Breakdown sparkles only come with hi-hats."""
    from jaylights.state import MusicState

    fixtures = load_rig(None).fixtures
    pars = [i for i, f in enumerate(fixtures) if f.kind == "wash"]

    def run(section, kick_on, energy, hat=0.0, si=2):
        eng = ShowEngine(fixtures, "house")
        frames = []
        for k in range(400):
            beat = k * 0.05
            st = MusicState(section=section, section_index=si, section_beats=beat, beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4),
                            kick=max(0.0, 1 - (beat % 1) * 3) if kick_on else 0.0, hat=hat, energy=energy, mid=0.4)
            frames.append([eng.render(st, Controls())[i].intensity for i in pars])
        return np.array(frames[200:])   # after the envelopes settle

    hard, soft = run("groove", True, 0.8), run("groove", False, 0.8)
    swing = lambda a: np.abs(np.diff(a, axis=0)).max()
    assert swing(soft) < 0.1 < swing(hard), (swing(soft), swing(hard))
    assert run("breakdown", False, 0.2).mean() < run("breakdown", False, 0.8).mean() - 0.1
    assert run("breakdown", False, 0.5, hat=0.9).max() > run("breakdown", False, 0.5).max() + 0.2


def test_vibe_rules_color_lock_restraint_and_saved_drops():
    """LD research rules (Dec 2026): one base hue per song, breakdowns light only part of the rig, the first drop
    keeps the heaviest styles in reserve, later drops start their rotation somewhere new, outro fades."""
    import colorsys

    from jaylights.show import BIG_STYLES, DEFAULT_PAIR, PAIR_HUES
    from jaylights.state import MusicState

    fixtures = load_rig(None).fixtures
    pars = [i for i, f in enumerate(fixtures) if f.kind == "wash"]
    hue = lambda c: colorsys.rgb_to_hsv(*c)[0] * 360

    def st(section, si, sb=4.0, **kw):
        beat = 100 + sb
        return MusicState(section=section, section_index=si, section_beats=sb, beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4),
                          energy=0.7, kick=0.5, **kw)

    for genre in GENRES:
        eng = ShowEngine(fixtures, genre)
        pals = {}
        for si, sec in enumerate(("intro", "groove", "breakdown", "build", "drop")):
            eng.render(st(sec, si), Controls())
            pals[sec] = [hue(c) for c in eng.palette]
        base = pals["groove"][0]
        pair = PAIR_HUES.get(eng.drop_pal_name, DEFAULT_PAIR)[0]
        assert pals["drop"][0] == pytest.approx(base, abs=0.5)
        for sec in ("intro", "groove", "breakdown"):
            for h in pals[sec]:
                assert min(abs(h - base), 360 - abs(h - base)) <= max(40, pair + 1), (genre, sec, pals)
        # first drop: no heavy styles anywhere in its auto rotation; the second drop starts at a different look
        first = [eng.drop_style_at(sb) for sb in range(0, 32 * 12, 32)]
        assert not set(first) & set(BIG_STYLES), (genre, first)
        eng.render(st("groove", 5), Controls())
        eng.render(st("drop", 6), Controls())
        if len(DROP_ROTATION[genre]) > 3:
            assert eng.drop_style_at(0) != first[0], genre

    # breakdown restraint: on average well under half the pars are lit above half of the brightest one
    eng = ShowEngine(fixtures, "house")
    lit = []
    for k in range(200):
        out = eng.render(st("breakdown", 1, sb=k * 0.25), Controls())
        v = [out[i].intensity for i in pars]
        lit.append(sum(x > 0.5 * max(v) for x in v) / len(v))
    assert np.mean(lit) < 0.45, np.mean(lit)

    # outro fades out across the section
    eng = ShowEngine(fixtures, "house")
    lvl = lambda p: np.mean([eng.render(st("outro", 1, sb=k * 0.25, section_progress=p), Controls())[i].intensity
                             for k in range(16) for i in pars])
    assert lvl(0.95) < 0.5 * lvl(0.05)

    # first drop (auto) holds back: strobes dark after the impact, pars capped; a locked style is left alone
    def drop_frames(style, n_before):
        e = ShowEngine(fixtures, "dubstep")
        for si in range(n_before):
            e.render(st("drop" if si % 2 else "groove", si), Controls())
        return [e.render(st("drop", n_before + 1, sb=2 + k * 0.25, snare=0.9), Controls(drop_style=style)) for k in range(32)]
    strobes = [i for i, f in enumerate(fixtures) if f.kind == "strobe"]
    assert all(fr[i].intensity == 0 for fr in drop_frames("auto", 0) for i in strobes)
    assert max(fr[i].intensity for fr in drop_frames("auto", 0) for i in pars) <= 0.85 + 1e-9
    assert max(fr[i].intensity for fr in drop_frames("auto", 2) for i in strobes) > 0



def test_no_white_flash_or_strobes_around_the_drop():
    """Edward kept seeing "blinders" before the drop: the build's white wall + strobe ramp and the white impact.
    Builds never go past BUILD2_WHITE white, strobes/blinders stay dark through every build look and the impact,
    and the impact is in colour."""
    from jaylights.show import BUILD2_WHITE, BUILD_LOOKS
    from jaylights.state import MusicState

    fixtures = load_rig(None).fixtures
    for look in BUILD_LOOKS:
        eng = ShowEngine(fixtures, "melodic")
        for k in range(120):
            beat = 100 + k * 0.1
            st = MusicState(section="build" if k < 100 else "drop", section_index=3 if k < 100 else 4, section_beats=k * 0.1 if k < 100 else (k - 100) * 0.1,
                            beat=beat, beat_in_bar=beat % 4, bar=int(beat // 4), section_progress=min(1, k / 100), kick=0.6, snare=0.8 if k % 4 == 0 else 0,
                            next_section="drop", beats_to_next=max(0.0, 10 - k * 0.1), energy=0.8, build_stage=2 if k > 80 else 1)
            for f, fs in zip(fixtures, eng.render(st, Controls(build_style=look))):
                if f.kind in ("strobe", "blinder"):
                    assert fs.intensity == 0, (look, k, f.kind)
                if fs.intensity > 0.05:
                    assert min(fs.r, fs.g, fs.b) <= BUILD2_WHITE + 1e-6, (look, k, f.name, fs)


def test_icm_max_rig_loads_and_runs_a_show():
    """rigs/icm_max.toml (Island Creative rental stock: 6 MAC Aura XB + 14 COLORdash Par-Hex 12) parses cleanly,
    fits one universe, keeps the Aura shutter OPEN (0-19 = closed) and runs a whole show."""
    from jaylights.fixtures import FixtureState

    rig = load_rig(_os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "rigs", "icm_max.toml"))
    assert not rig.warnings and len(rig.fixtures) == 20
    assert max(f.address + f.profile.footprint - 1 for f in rig.fixtures) <= 512
    aura = next(f for f in rig.fixtures if f.profile.name == "mac_aura_xb_std")
    assert aura.render(FixtureState(intensity=1.0), 0)[0] == 22             # shutter open, dimmer does the work
    assert 25 <= aura.render(FixtureState(intensity=1.0, strobe_hz=10), 0)[0] <= 64
    audio, _ = make_track(bpm=128)
    tl = analyze_audio(audio, SR)
    eng = ShowEngine(rig.fixtures, "melodic")
    for t in np.arange(0, tl.duration, 0.1):
        for s in eng.render(tl.state_at(float(t)), Controls()):
            assert 0 <= s.intensity <= 1


def test_final_drop_with_long_outro_stays_drop():
    from jaylights.analysis.sections import label_sections

    # 8 intro + 8 build + 16 drop + 32 quiet outro (all "full" sub so they stay in one run)
    n = 64
    low = np.concatenate([np.full(16, 0.2), np.full(16, 0.9), np.full(32, 0.8)])
    energy = np.concatenate([np.full(8, 0.3), np.full(8, 0.5), np.full(16, 0.95), np.full(32, 0.35)])
    high = np.concatenate([np.full(8, 0.3), np.linspace(0.3, 0.8, 8), np.full(16, 0.9), np.full(32, 0.25)])
    tension = np.concatenate([np.full(8, 0.2), np.linspace(0.2, 0.9, 8), np.full(16, 0.6), np.full(32, 0.2)])
    density = np.concatenate([np.full(8, 0.2), np.linspace(0.2, 0.9, 8), np.full(16, 0.8), np.full(32, 0.2)])
    m = {"kick": low.copy(), "low": low, "energy": energy, "high": high, "tension": tension, "density": density}
    assert len(m["low"]) == n
    secs = label_sections(m)
    kinds = [s.kind for s in secs]
    assert "drop" in kinds and "build" in kinds and "outro" in kinds, secs
    drop = next(s for s in secs if s.kind == "drop")
    assert drop.start_bar == 16, secs


def test_live_false_alarm_drop_restores_db_score():
    la = LiveAnalyzer(SR)
    orig = np.array([1.0, 0.2, 0.4, 0.1])
    la._pre_drop = (BUILD, 8.0, 0, 13, orig.copy())
    la._db_score = orig.copy()
    la._db_score[13 % 4] += 3.0           # what the provisional drop does to the "1" evidence
    la.downbeat_offset = 1
    la.section = DROP
    la.sections.push = lambda row, slam=False: BUILD   # the section machine says it wasn't a drop
    la._on_bar({})
    assert la._pre_drop is None and la.section == BUILD and la.downbeat_offset == 0
    assert np.allclose(la._db_score, orig)


def test_mover_smoothing_is_framerate_independent():
    from jaylights.state import MusicState

    movers = [f for f in load_rig(None).fixtures if f.kind == "mover"]
    st = MusicState(section=DROP, section_index=1, section_beats=4.0, beat=4.0, beat_in_bar=0.0, bar=1, kick=1.0)
    ctl = Controls(drop_style="pump")

    eng30 = ShowEngine(movers, "house")
    eng60 = ShowEngine(movers, "house")
    # Prime both at the same initial position
    eng30.render(st, ctl, dt=1 / 30)
    eng60.render(st, ctl, dt=1 / 60)

    # Advance target to a different beat and compare 1 frame @ 30fps vs 2 frames @ 60fps
    st2 = MusicState(section=DROP, section_index=1, section_beats=5.0, beat=5.0, beat_in_bar=1.0, bar=1, kick=0.2)
    out30 = eng30.render(st2, ctl, dt=1 / 30)
    eng60.render(st2, ctl, dt=1 / 60)
    out60 = eng60.render(st2, ctl, dt=1 / 60)
    for a, b in zip(out30, out60):
        assert abs(a.pan - b.pan) < 1e-9
        assert abs(a.tilt - b.tilt) < 1e-9


def test_usb_output_warns_on_nonzero_universe():
    rig = parse_rig("""
[output]
type = "enttec_pro"
port = "COM3"
[[fixture]]
name = "Remote Par"
profile = "rgb_par_7ch"
address = 1
universe = 1
""")
    assert any("universe 1" in w for w in rig.warnings), rig.warnings


# ---------------------------------------------------------------- strobes off really means no fast flashing
ICM_RIG = _os.path.join(_os.path.dirname(__file__), "..", "rigs", "icm_max.toml")


def _flash_starts(x, jump=0.1):
    """Frames where brightness starts climbing by more than `jump` (= somebody would see a flash)."""
    out, low, low_i, high, up = [], x[0], 0, x[0], False
    for i, v in enumerate(x):
        if not up:
            if v <= low:
                low, low_i = v, i
            elif v - low >= jump:
                out.append(i)
                up, high = True, v
        elif v > high:
            high = v
        elif high - v >= jump:
            up, low, low_i = False, v, i
    return out


def _show_states(bpm, roll, fps=40):
    """8 beats of build into 12 beats of drop, with a snare roll (`roll` hits per beat) all the way through."""
    from jaylights.state import MusicState

    spb, states = 60 / bpm, []
    for i in range(int(20 * spb * fps)):
        b = i / fps / spb
        build = b < 8
        kick = 0.0 if build else math.exp(-(b % 1) * spb / 0.12)
        snare = math.exp(-((b * roll) % 1) * spb / roll / 0.09) if roll else math.exp(-((b + 1) % 2) * spb / 0.09)
        states.append(MusicState(
            t=i / fps, bpm=bpm, beat=b, beat_in_bar=b % 4, bar=int(b // 4), section=BUILD if build else DROP,
            section_index=1 if build else 2, section_beats=b if build else b - 8, section_progress=b / 8 if build else (b - 8) / 12,
            next_section=DROP if build else "outro", beats_to_next=8 - b if build else 20 - b,
            energy=0.8, low=0.5, mid=0.5, high=0.5, kick=kick, snare=snare, hat=snare, build_stage=1 if build else 0))
    return states


def _brightness(fixtures, states, ctl, fps=40):
    eng = ShowEngine(fixtures, "dubstep")
    return np.array([[f.effective(s, st.t)["i"] for f, s in zip(fixtures, eng.render(st, ctl, dt=1 / fps))] for st in states])


@pytest.mark.parametrize("rig_path", [None, ICM_RIG])
@pytest.mark.parametrize("bpm", [100, 126, 140, 174])
def test_no_strobe_never_flashes_faster_than_2_per_second(bpm, rig_path):
    from jaylights.show import BUILD_LOOKS

    fps = 40
    fixtures = load_rig(rig_path).fixtures
    for roll in (0, 4, 8):
        states = _show_states(bpm, roll, fps)
        for i, style in enumerate(DROP_STYLES):
            look = BUILD_LOOKS[i % len(BUILD_LOOKS)]
            a = _brightness(fixtures, states, Controls(strobe_enabled=False, drop_style=style, build_style=look), fps)
            for name, x in [(f.name, a[:, j]) for j, f in enumerate(fixtures)] + [("whole room", a.mean(axis=1))]:
                starts = _flash_starts(x)
                worst = max((sum(s <= q < s + fps for q in starts) for s in starts), default=0)
                assert worst <= 2, (bpm, roll, look, style, name, [s / fps for s in starts])
            hit = a[int(8 * 60 / bpm * fps) + 1:][:4].max()
            assert hit > 0.8, ("the drop still has to land", bpm, roll, style, hit)


def test_flash_limit_only_runs_with_strobes_off():
    """The normal show is untouched: a snare roll still flashes as fast as it's played."""
    fixtures = load_rig(None).fixtures
    a = _brightness(fixtures, _show_states(140, 4), Controls(drop_style="blackout_stabs"))
    pars = [j for j, f in enumerate(fixtures) if f.kind == "wash"]
    assert max(len(_flash_starts(a[:, j])) for j in pars) > 30


def test_no_strobe_python_matches_js(tmp_path):
    import json
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not installed")
    fixtures = load_rig(None).fixtures
    fx = [{k: getattr(f, k) for k in ("kind", "index", "group_size", "x", "pan_center", "tilt_center", "pan_span", "tilt_span", "tilt_up")}
          for f in fixtures]
    pal = [[1.0, 0.0, 0.5], [0.0, 0.6, 1.0]]
    root = _os.path.join(_os.path.dirname(__file__), "..")
    for style in ("pump", "ballyhoo", "blackout_stabs", "strobe_hell"):
        states = _show_states(128, 4, fps=30)
        path = tmp_path / "show.json"
        path.write_text(json.dumps({"fixtures": fx, "genre": "dubstep", "states": [st.to_dict() for st in states], "palette": pal,
                                    "ctl": {"maxStrobe": 10, "strobeEnabled": False, "dropStyle": style}}))
        js = json.loads(subprocess.run(["node", _os.path.join(root, "tools", "show_js.js"), str(path)],
                                       capture_output=True, text=True, check=True).stdout)
        eng = ShowEngine(fixtures, "dubstep")
        eng._pick_palette = lambda kind, e=eng: setattr(e, "palette", [tuple(c) for c in pal])
        for st, jf in zip(states, js):
            for f, fs, jv in zip(fixtures, eng.render(type(st)(**st.to_dict()), Controls(strobe_enabled=False, drop_style=style)), jf):
                assert [fs.intensity, fs.r, fs.g, fs.b] == pytest.approx(jv[:4], abs=1e-6), (style, st.beat, f.name)


# ---------------------------------------------------------------- saved analysis
def test_saved_analysis_is_redone_when_genre_or_code_changes(tmp_path, monkeypatch):
    import soundfile as sf

    from jaylights.analysis import offline

    path = str(tmp_path / "t.wav")
    audio, _ = make_track(bpm=140, halftime=True)
    sf.write(path, audio, SR)
    runs, real = [], offline.analyze_audio
    monkeypatch.setattr(offline, "analyze_audio", lambda *a, **k: runs.append(1) or real(*a, **k))

    wrong = offline.analyze_file(path, (80, 100))
    right = offline.analyze_file(path, GENRES["dubstep"][0])
    assert abs(wrong.bpm - 140) > 20 and abs(right.bpm - 140) < 0.5
    again = offline.analyze_file(path, GENRES["dubstep"][0])
    assert len(runs) == 2 and again.sections == right.sections, "same settings: use the saved result"
    monkeypatch.setattr(offline, "_code_id", lambda: "newer code")
    offline.analyze_file(path, GENRES["dubstep"][0])
    assert len(runs) == 3, "the analysis changed: redo it"


# ---------------------------------------------------------------- DMX dongle + rig checks
class _FakeDongle:
    """Stands in for pyserial's Serial. Unplug it by setting `plugged` to False."""
    plugged = True
    written: list = []

    def __init__(self, *a, **k):
        if not _FakeDongle.plugged:
            raise OSError("could not open port")

    def write(self, data):
        if not _FakeDongle.plugged:
            raise OSError("device not connected")
        _FakeDongle.written.append(bytes(data))

    def flush(self):
        pass

    def close(self):
        pass


@pytest.fixture
def dongle(monkeypatch):
    import sys
    import types

    from jaylights.dmx import SerialOutput

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_FakeDongle))
    monkeypatch.setattr(SerialOutput, "RETRY_S", 0.02)
    _FakeDongle.plugged, _FakeDongle.written = True, []
    return _FakeDongle


def _until(cond, timeout=3.0):
    import time

    end = time.time() + timeout
    while time.time() < end and not cond():
        time.sleep(0.005)
    assert cond()


@pytest.mark.parametrize("kind", ["enttec_pro", "open_dmx"])
def test_unplugged_dongle_speaks_up_and_recovers(dongle, kind, capsys):
    from jaylights.dmx import make_output

    out = make_output({"type": kind, "port": "COM7"})
    frame = {0: bytearray([200]) + bytearray(511)}
    out.send(frame)
    _until(lambda: dongle.written)
    assert out.problem is None
    dongle.plugged = False
    out.send(frame)
    _until(lambda: out.problem)
    assert "COM7" in out.problem
    dongle.plugged, dongle.written = True, []
    _until(lambda: out.problem is None and dongle.written)
    out.close()
    said = capsys.readouterr().out
    assert said.count("Lost the DMX dongle") == 1 and said.count("is back") == 1


@pytest.mark.parametrize("kind", ["enttec_pro", "open_dmx"])
def test_lights_off_always_gets_out_on_close(dongle, kind):
    from jaylights.dmx import make_output

    for _ in range(5):
        out = make_output({"type": kind, "port": "COM7"})
        out.send({0: bytearray([255] * 512)})
        _until(lambda: dongle.written)
        out.send({0: bytearray(512)})   # lights off, then close straight away (what test-rig does)
        out.close()
        assert 255 not in dongle.written[-1], "left the lights on"
        dongle.written.clear()


def test_test_rig_respects_safety(tmp_path, monkeypatch, capsys):
    from jaylights import cli, dmx

    frames = []

    class Recorder(dmx.DmxOutput):
        def send(self, universes):
            frames.append(bytes(universes[0]))

    monkeypatch.setattr(dmx, "make_output", lambda cfg: Recorder())
    rig = tmp_path / "rig.toml"
    rig.write_text('[safety]\nblinders = false\nmaster = 0.3\n'
                   '[[fixture]]\nname = "B"\nprofile = "blinder_1ch"\naddress = 1\n'
                   '[[fixture]]\nname = "P"\nprofile = "dimmer_1ch"\naddress = 2\n')
    cli.main(["test-rig", "--rig", str(rig)])
    assert max(f[0] for f in frames) == 0, "blinders are off"
    assert max(f[1] for f in frames) == round(0.3 * 255)
    assert "skipping B" in capsys.readouterr().out
    # nothing left to test: it ends instead of spinning
    rig.write_text('[safety]\nblinders = false\n[[fixture]]\nname = "B"\nprofile = "blinder_1ch"\naddress = 1\n')
    cli.main(["test-rig", "--rig", str(rig), "--loop"])


def test_rig_typos_get_a_warning():
    assert load_rig(None).warnings == [] and parse_rig(EXAMPLE_RIG).warnings == [] and load_rig(ICM_RIG).warnings == []
    rig = parse_rig("""
[safety]
strobes = false
[[fixture]]
name = "Zero"
profile = "rgb_par_7ch"
address = 0
[[fixture]]
name = "Far"
profile = "rgb_par_7ch"
address = 600
invert_pam = true
[[fixture]]
name = "Bar"
profile = "bar"
address = 9
[profile.bar]
kind = "moover"
channels = ["dimmer", "red", "bleu", "mode=0", "-"]
""")
    text = "\n".join(rig.warnings)
    for bit in ("did you mean 'strobe'?", "Zero: address 0", "Far: address 600", "did you mean 'invert_pan'?",
                "did you mean 'mover'?", "did you mean 'blue'?"):
        assert bit in text, (bit, rig.warnings)
    assert len(rig.warnings) == 6, rig.warnings
    with pytest.raises(ValueError, match="mode=x"):
        parse_rig('[profile.bar]\nchannels = ["dimmer", "mode=x"]\n')
