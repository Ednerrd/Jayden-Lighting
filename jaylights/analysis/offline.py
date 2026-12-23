"""Pre-analyzed mode: analyze a whole track once, save a timeline, then look up
the exact musical state at any moment during playback (so drops land perfectly)."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from ..state import BUILD, DROP, MusicState
from .beats import (estimate_tempo, find_downbeat_phase, fit_grid, onset_envelope, phase_envelope,
                    tempo_is_steady, track_beats)
from .features import FeatureExtractor, HOP, robust_norm
from .sections import Section, bar_features, label_sections

TIMELINE_VERSION = 2
ENV_DECIM = 4  # store energy curves at ~21 Hz


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load any file libsndfile can read (wav, flac, mp3, ogg, aiff) as mono float32."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def pick_onsets(x: np.ndarray, frame_rate: float, min_gap_s: float, k: float = 1.0) -> np.ndarray:
    """Peak picking with an adaptive threshold. Returns frame indices."""
    w = max(3, int(1.0 * frame_rate))
    kern = np.ones(w) / w
    mean = np.convolve(x, kern, mode="same")
    std = np.sqrt(np.maximum(np.convolve(x * x, kern, mode="same") - mean ** 2, 0))
    floor = 0.1 * np.percentile(x, 99)
    thr = np.maximum(mean + k * std, floor)
    is_peak = (x > thr) & (x >= np.roll(x, 1)) & (x >= np.roll(x, -1))
    idx = np.flatnonzero(is_peak)
    gap = int(min_gap_s * frame_rate)
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.asarray(out, np.int64)


@dataclass
class Timeline:
    duration: float
    bpm: float
    beats: np.ndarray            # beat times (s)
    downbeat_phase: int          # index of the first downbeat in `beats`
    sections: list[dict]         # {kind, start, end, start_beat, end_beat}
    env_rate: float              # samples per second of the curves below
    curves: dict[str, np.ndarray]  # energy, low, mid, high (0..1)
    onsets: dict[str, np.ndarray]  # kick, snare, hat times (s)
    source: str = ""
    made_with: str = ""          # analysis settings + code this came from (see analysis_id)
    beat_feat: dict | None = field(default=None, repr=False)  # per-beat energy/low/high (0..1), not saved
    _sec_starts: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self._sec_starts = np.array([s["start"] for s in self.sections]) if self.sections else np.zeros(1)

    # ---------- persistence ----------
    def to_json(self) -> dict:
        return {
            "version": TIMELINE_VERSION,
            "source": self.source,
            "made_with": self.made_with,
            "duration": round(self.duration, 3),
            "bpm": round(self.bpm, 3),
            "downbeat_phase": self.downbeat_phase,
            "beats": [round(float(b), 4) for b in self.beats],
            "sections": self.sections,
            "env_rate": self.env_rate,
            "curves": {k: [round(float(v), 3) for v in arr] for k, arr in self.curves.items()},
            "onsets": {k: [round(float(v), 4) for v in arr] for k, arr in self.onsets.items()},
        }

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_json(), f)

    @classmethod
    def load(cls, path: str) -> "Timeline":
        with open(path) as f:
            d = json.load(f)
        if d.get("version") != TIMELINE_VERSION:
            raise ValueError("old timeline format, re-analyze")
        return cls(
            duration=d["duration"], bpm=d["bpm"], beats=np.array(d["beats"]),
            downbeat_phase=d["downbeat_phase"], sections=d["sections"], env_rate=d["env_rate"],
            curves={k: np.array(v) for k, v in d["curves"].items()},
            onsets={k: np.array(v) for k, v in d["onsets"].items()}, source=d.get("source", ""),
            made_with=d.get("made_with", ""),
        )

    # ---------- lookup ----------
    def beat_at(self, t: float) -> float:
        """Continuous beat position at time t (extrapolates past the ends)."""
        b = self.beats
        if len(b) < 2:
            return t * self.bpm / 60
        if t <= b[0]:
            return (t - b[0]) / (b[1] - b[0])
        if t >= b[-1]:
            return len(b) - 1 + (t - b[-1]) / (b[-1] - b[-2])
        i = int(np.searchsorted(b, t, side="right")) - 1
        return i + (t - b[i]) / (b[i + 1] - b[i])

    def _env(self, name: str, t: float, tau: float) -> float:
        on = self.onsets.get(name)
        if on is None or len(on) == 0:
            return 0.0
        i = int(np.searchsorted(on, t, side="right")) - 1
        if i < 0:
            return 0.0
        return math.exp(-(t - on[i]) / tau)

    def _curve(self, name: str, t: float) -> float:
        arr = self.curves[name]
        x = t * self.env_rate
        i = int(x)
        if i < 0:
            return float(arr[0])
        if i >= len(arr) - 1:
            return float(arr[-1])
        f = x - i
        return float(arr[i] * (1 - f) + arr[i + 1] * f)

    def state_at(self, t: float) -> MusicState:
        beat = self.beat_at(t)
        rel = beat - self.downbeat_phase
        st = MusicState(t=t, beat=beat)
        st.beat_in_bar = rel % 4
        st.bar = int(math.floor(rel / 4))
        i = max(0, int(np.searchsorted(self.beats, t)) - 1)
        if 0 < i < len(self.beats) - 1:
            st.bpm = 60.0 / (self.beats[i + 1] - self.beats[i])
        else:
            st.bpm = self.bpm
        if self.sections:
            si = max(0, int(np.searchsorted(self._sec_starts, t, side="right")) - 1)
            sec = self.sections[si]
            st.section = sec["kind"]
            st.section_index = si
            st.section_beats = beat - sec["start_beat"]
            length = max(1e-6, sec["end_beat"] - sec["start_beat"])
            st.section_progress = float(np.clip(st.section_beats / length, 0, 1))
            if sec["kind"] == BUILD:
                s2 = sec.get("stage2_beat")
                st.build_stage = 2 if s2 is not None and beat >= s2 else 1
                st.build_stage2_ahead = s2 is not None and beat < s2
            if si + 1 < len(self.sections):
                st.next_section = self.sections[si + 1]["kind"]
                st.beats_to_next = sec["end_beat"] - beat
        for k in ("energy", "low", "mid", "high"):
            setattr(st, k, self._curve(k, t))
        st.kick = self._env("kick", t, 0.12)
        st.snare = self._env("snare", t, 0.09)
        st.hat = self._env("hat", t, 0.05)
        st.playing = 0 <= t <= self.duration
        return st

    def summary(self) -> str:
        lines = [f"BPM {self.bpm:.1f} | {len(self.beats)} beats | {self.duration / 60:.1f} min"]
        for s in self.sections:
            bars = (s["end_beat"] - s["start_beat"]) / 4
            m0, s0 = divmod(s["start"], 60)
            lines.append(f"  {int(m0):2d}:{s0:05.2f}  {s['kind']:<10} {bars:5.0f} bars")
        return "\n".join(lines)


# ---- beat-level boundary refinement ----
REFINE_SPAN = 4      # search +-4 beats (one bar) around the bar-line boundary
REFINE_WIN = 2       # before/after window (beats) for the step measure
REFINE_MARGIN = 0.15  # the sharpest beat must beat twice the bar-line beat's step plus this much (a bar line that
#                       already shows part of the change is a real boundary, not a missed one)
REFINE_MIN_STEP = 0.25  # ... and be a real change (combined energy/sub/high, 0..1)
REFINE_MIN_SIDE = 0.1  # the two sides of the boundary must differ by this much overall
REFINE_SIDE = 16     # beats each side used to decide whether the change is up or down


def beat_features(feats, beat_frames: np.ndarray) -> dict:
    """Mean energy / sub / high per beat, normalised like the bar features."""
    n = len(feats["rms"])
    series = {
        "energy": robust_norm(20 * np.log10(feats["rms"] + 1e-6)),
        "low": robust_norm(feats["kick_e"]),
        "high": robust_norm(feats["hat_e"] * 0.6 + feats["snare_e"] * 0.4),
    }
    ends = np.r_[beat_frames[1:], n]
    out = {}
    for k, x in series.items():
        out[k] = np.array([x[min(a, n - 1): max(min(b, n), min(a, n - 1) + 1)].mean() for a, b in zip(beat_frames, ends)])
    return out


def refine_boundaries(sections: list[dict], beat_times: np.ndarray, bf: dict, duration: float) -> None:
    """Move each non-drop section boundary from its bar line to the beat (within one bar) where the
    energy / sub / high level changes most sharply. Drop starts and all labels stay as they are."""
    nb = len(beat_times)
    if nb < 2 * REFINE_WIN + 2 or len(sections) < 2:
        return
    combo = (bf["energy"] + bf["low"] + bf["high"]) / 3.0
    W = REFINE_WIN

    def step(c):
        return float(combo[c:c + W].mean() - combo[c - W:c].mean())

    for i in range(1, len(sections)):
        cur, prev = sections[i], sections[i - 1]
        if cur["kind"] == DROP:
            continue
        B = cur["start_beat"]
        if B < W or B + W > nb:
            continue
        nxt_start = sections[i + 1]["start_beat"] if i + 1 < len(sections) else nb - 1
        lo = max(B - REFINE_SPAN, prev["start_beat"] + 2, W)
        hi = min(B + REFINE_SPAN, nxt_start - 2, nb - W)
        if hi <= lo:
            continue
        a0, b1 = max(prev["start_beat"], B - REFINE_SIDE), min(nxt_start, B + REFINE_SIDE)
        if b1 - B < 1 or B - a0 < 1:
            continue
        side = float(combo[B:b1].mean() - combo[a0:B].mean())
        if abs(side) < REFINE_MIN_SIDE:
            continue
        sign = 1.0 if side > 0 else -1.0
        base = sign * step(B)
        best, best_s = B, base
        for c in range(lo, hi + 1):
            sc = sign * step(c)
            if sc > best_s + 1e-9 or (abs(sc - best_s) < 1e-9 and abs(c - B) < abs(best - B)):
                best, best_s = c, sc
        if best == B or best_s < REFINE_MIN_STEP or best_s < 2 * max(base, 0.0) + REFINE_MARGIN:
            continue
        cur["start_beat"] = best
        cur["start"] = round(float(beat_times[best]), 4)
        prev["end_beat"] = best
        prev["end"] = round(float(beat_times[best]), 4)
        if prev["kind"] == BUILD and prev.get("stage2_beat") is not None:
            prev["stage2_beat"] = min(prev["stage2_beat"], max(best - 1, prev["start_beat"] + 1))
        if cur["kind"] == BUILD and cur.get("stage2_beat") is not None:
            cur["stage2_beat"] = max(cur["stage2_beat"], best + 1)
            if cur["stage2_beat"] >= cur["end_beat"]:
                cur["stage2_beat"] = None


def analyze_audio(audio: np.ndarray, sr: int, bpm_range=(90.0, 190.0), source: str = "") -> Timeline:
    fx = FeatureExtractor(sr)
    feats = fx.push(audio)
    fr = fx.frame_rate
    duration = len(audio) / sr

    env = onset_envelope(feats, fr)
    bpm = estimate_tempo(env, fr, bpm_range)
    if tempo_is_steady(env, fr, bpm, bpm_range):
        beat_frames, _ = fit_grid(env, fr, bpm, phase_env=phase_envelope(feats, fr))
    else:  # tempo changes (DJ mix, live recording): follow it beat by beat
        beat_frames = track_beats(env, fr, bpm)
    beat_frames = beat_frames[beat_frames < len(env)]
    beat_times = fx.frame_time(beat_frames)
    if len(beat_times) > 8:
        # least-squares fit of the beat grid: far more precise than one frame (11 ms)
        bpm = 60.0 / np.polyfit(np.arange(len(beat_times)), beat_times, 1)[0]
    phase = find_downbeat_phase(feats, beat_frames)

    onset_frames = {
        "kick": pick_onsets(feats["kick_flux"], fr, 0.15, 1.2),
        "snare": pick_onsets(feats["snare_flux"], fr, 0.06, 1.0),
        "hat": pick_onsets(feats["hat_flux"], fr, 0.05, 1.0),
    }

    bar_starts, m = bar_features(feats, beat_frames, phase, onset_frames)
    secs: list[Section] = label_sections(m)
    sections = []
    for s in secs:
        sb = int(bar_starts[s.start_bar]) if s.start_bar < len(bar_starts) else len(beat_times) - 1
        eb = int(bar_starts[s.end_bar]) if s.end_bar < len(bar_starts) else len(beat_times) - 1
        if s.start_bar == 0:
            sb = 0  # include any pickup beats in the first section
        stage2 = None  # BUILD only: where its 2nd, more intense stage starts (beat index, like start_beat)
        if s.stage2_bar is not None and s.stage2_bar < len(bar_starts):
            stage2 = int(bar_starts[s.stage2_bar])
        sections.append({
            "kind": s.kind,
            "start": round(float(beat_times[sb]) if sb > 0 else 0.0, 4),
            "end": round(float(beat_times[eb]) if eb < len(beat_times) - 1 else duration, 4),
            "start_beat": sb if sb > 0 else 0,
            "end_beat": eb,
            "stage2_beat": stage2,
        })

    beat_feat = beat_features(feats, beat_frames)
    refine_boundaries(sections, beat_times, beat_feat, duration)

    dec = slice(None, None, ENV_DECIM)
    curves = {
        "energy": robust_norm(20 * np.log10(feats["rms"] + 1e-6))[dec],
        "low": robust_norm(feats["kick_e"] * 0.6 + feats["bass_e"] * 0.4)[dec],
        "mid": robust_norm(feats["mid_e"])[dec],
        "high": robust_norm(feats["hat_e"] * 0.6 + feats["snare_e"] * 0.4)[dec],
    }
    env_rate = fr / ENV_DECIM
    return Timeline(
        duration=duration, bpm=float(bpm), beats=beat_times, downbeat_phase=phase,
        sections=sections, env_rate=env_rate, curves=curves,
        onsets={k: fx.frame_time(v) for k, v in onset_frames.items()}, source=os.path.basename(source),
        beat_feat=beat_feat,
    )


def cache_path(path: str) -> str:
    return path + ".jaylights.json"


@functools.lru_cache(maxsize=1)
def _code_id() -> str:
    """Fingerprint of the analysis code, so saved results go stale by themselves when the analysis changes."""
    h = hashlib.sha256()
    files = [f for f in resources.files(__package__).iterdir() if f.name.endswith(".py")]
    for f in sorted(files, key=lambda f: f.name):
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def analysis_id(bpm_range) -> str:
    lo, hi = bpm_range
    return f"{float(lo):g}-{float(hi):g} bpm, code {_code_id()}"


def analyze_file(path: str, bpm_range=(90.0, 190.0), use_cache=True) -> Timeline:
    """Analyze a track, reusing the result saved next to it if it was made with the same tempo range (--genre) and
    the same analysis code."""
    cp = cache_path(path)
    made_with = analysis_id(bpm_range)
    if use_cache and os.path.exists(cp) and os.path.getmtime(cp) >= os.path.getmtime(path):
        try:
            tl = Timeline.load(cp)
            if tl.made_with == made_with:
                return tl
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
    audio, sr = load_audio(path)
    tl = analyze_audio(audio, sr, bpm_range, source=path)
    tl.made_with = made_with
    try:
        tl.save(cp)
    except OSError:
        pass
    return tl


__all__ = ["Timeline", "analyze_audio", "analyze_file", "load_audio", "BUILD", "DROP", "HOP"]
