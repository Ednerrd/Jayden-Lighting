# Handoff: Jaylights

Context for the next session picking this project up.

## The project
Automatic EDM light shows for **Edward's home DJ setup**. Edward is the shop foreman at a production company, lives in SF and is on Windows. They play house, dubstep, trap, progressive and so on, for fun. The software listens to music, finds beats and sections (intro, groove, breakdown, build, **drop**, outro), and drives DMX lights.

- **Branch:** `claude/pensive-bell-h25ptc`. It merges `claude/trusting-cerf-txt84g` (the looks / real-track line) with the Dec 21 fixes that were only on the default branch `ccr-a9f2d96c-j8t85e`, then adds the bug fixes below. Start from this one. The default branch is still the OLD line until this is merged into it. No PR has been opened.
- **Browser test page:** https://claude.ai/artifact/TuE4DvjziUAr8DNTuH1uyE
  - It is published from the files in `web/` plus the demo assets built by `python web/build_demo.py <dir>`.
  - It has three demo tracks (clean house 126, plus realistic dubstep 140 and trap 140), and you can drop in your own track, which is analyzed in the browser.
  - It has pre-analyzed and live modes, a drop-style picker, a **build-style picker**, a Front (3D, from the dance floor, no audience) or Side view, a **Mark** button (M key) and a **Copy analysis** button.
  - It has a **small DJ booth** center stage in both views (scenery only, not a DMX fixture). Edward's rules: the DJ does NOT move (no nods or fist pumps), and the booth has no LED strip or glow of its own. The only light on it comes off the gear: two CDJ screens, jog rings in the room's most saturated colour, and mixer meters. `drawBooth3D` / `drawBoothSide` in index.html. The Front camera is at 1.35 m (a bit above the floor, Edward asked for it lower).
  - It shows the **ideal rig** (`idealRig()` in engine.js = `rigs/icm_max.toml`: 6 Auras with 2 on floor stands aiming up, 8 truss pars, 6 floor uplights, no strobes, no blinders). Python's `load_rig(None)` demo rig is unchanged (the tests use it).
  - Local preview: `python web/build_demo.py <dir>`, copy index.html + engine.js in, serve it over http, and drive it with Playwright (`seek(t)`, `audio`, `show` are page globals).
  - To republish: publish `web/index.html` with `engine.js` as a supporting file to that same URL (the mp3s and meta.json already on it stay).
- **Hardware:** no gear of their own yet. Edward can rent from work, Island Creative (catalog: island-creative.com/rentals; WebFetch DNS-fails, use Tavily extract). `rigs/icm_max.toml` is the "max" home rig built from that stock (see "Max rig").

## Layout
| Path | What |
|---|---|
| `jaylights/analysis/features.py` | Per-frame band features (kick/bass/mid/snare/hat, flux, centroid, flatness, coarse spectrum) |
| `jaylights/analysis/beats.py` | Tempo (ACF plus **bar-level ratio re-rank**), rigid beat grid, kick/snare-aware **downbeat** |
| `jaylights/analysis/sections.py` | Section labeling from per-bar features (see the rules below) |
| `jaylights/analysis/offline.py` | Pre-analyzed timeline, `state_at(t)` |
| `jaylights/analysis/live.py` | Live analyzer: tempo/phase fit, causal `BarFeatures` (rolling 180 s percentiles), level-crossing drop trigger (mid-bar, snaps the grid) |
| `jaylights/analysis/live_sections.py` | `LiveSections`: causal bar-by-bar section machine used by live mode; `simulate_live_bars(m)` replays pasted bars through it |
| `jaylights/show.py` | Show engine: groove/breakdown looks, 5 build looks, 14 drop styles, colour lock, adaptive envelopes, crowd aiming (blinders dark) |
| `jaylights/fixtures.py`, `rig.py`, `dmx.py` | Profiles, rig.toml, Enttec Pro / Open DMX / Art-Net |
| `web/engine.js` | **JS port of all of the above.** It must stay identical to the Python; `tools/eval_analysis.py` checks this. |
| `web/index.html` | Test page (Front 3D view, Side view, lanes, Copy analysis) |
| `tools/stress_synth.py`, `tools/eval_analysis.py` | 24-track realistic synthetic suite and harness. Run `python tools/eval_analysis.py --ranges auto --jobs 4` (about 4 minutes; `--no-live` is faster). |
| `rigs/icm_max.toml` | The max home rig (ICM rental stock), Art-Net, with custom profiles for the MAC Aura XB STD and COLORdash Par-Hex 12 8CH |
| `docs/RESEARCH_BRIEF_LIGHTING.md` | Research brief Edward pastes into Gemini; reports come back as pastes |
| `tests/` | pytest suite (144 tests; `-n 4` with pytest-xdist takes under a minute) plus `tests/real_tracks/`, which holds real songs pasted from Copy analysis (Not Even Love, Chicken Soup, Love Sosa) |

## Section rules (sections.py) that came from real tracks
- A bar is **full** if its sub level (kick band, 35–120 Hz) is above p90 − 0.15. The kick detector alone gets fooled by 808s, wobble bass and limiting.
- A full run right after an empty run is a **drop**, and the whole run stays a drop.
- A **short dip of 8 bars or less right before a drop is the build**, even when its last bar is a silent gap. This came from "Not Even Love", build 1:08 to 1:15.
- **Drops and grooves come in whole 8-bar phrases.** If a build would leave the previous drop or groove at 12 bars, 20 bars and so on, the build starts 4 bars earlier, with the kick still going. This came from "Not Even Love", build 2:15 to 2:29.
- **After a short dip (8 bars or less), a section at groove loudness is the groove again, not a drop.** Its loudness has to sit closer to the first groove than to the biggest drop. A short dip that keeps the kick going and leads back into the groove counts as groove too. After a long breakdown (16+ bars), the next full section is still a drop. This came from "Not Even Love", groove 1:45 to 2:15.
- **Bright drops (trap / bass house): a drop can have LESS sub than the groove.** It's an 8+ bar stretch with the kick pinned (kick 1.4 or more) and tension at least 0.08 above the first groove, with gaps of 2 bars or less bridged. It must start with 3 solid bars, come after the first groove, not be the run-up to a drop already found, have less sub than the groove, and not keep climbing (a slope of tension + 0.5 × density above 0.015 means a kick build). Its build runs back to the last 1-bar energy gap. This lives in `_bright_drops` / `brightDrops`. It came from "Chicken Soup" (Skrillex & Habstrakt, Part Native Remix): build 0:28, a 2nd more intense build 0:36 (still build, NOT a drop), the beat pauses at the peak 0:41, drop 0:43 to 1:11, groove 1:11 to 1:33, build 1:33 (pause ~1:45.7), drop ~1:47.5 to 2:15, outro. The second half repeats the first exactly, 36 bars later.
- **Pause before the drop:** the pause is the bar where the sub *just* cut out after a heavy build bar, and the drop hits the bar after it. If the sub was already out the bar before, that bar was the pause and this one IS the drop: some drops open on a sub-less bar (Chicken Soup 0:43). Two-stage builds (slow, then more intense with the kick and sub in) are one build.
- **Hook vs drop (trap):** the hook can be as loud as the drop (Love Sosa, RL Grime Remix / Acyan Flip: vocal + hi-hat rolls). The real drops land after a big build, a 6+ bar stretch with the sub cut. A "drop" that only follows a 1-2 bar dip, isn't louder than those and is busier by 0.25+ density is the hook = groove. Once the hook ends, everything up to the drop is the build (`_hook_builds`), starting on the first phrase line where no bar is as loud as the hook. Love Sosa: intro to 0:26, groove 0:26, build 0:41 (2nd build 0:55), drop 1:01 to 1:29, groove 1:29 to 2:10, build 2:10 (2nd build 2:37), drop 2:51 to 3:20, outro.
- **Vocal cut inside a drop:** a 1-2 bar hole between two alike drop halves stays drop, unless the half before it was still climbing (that was a kick build and the hole is the pre-drop silence).
- **Kick slams back after the sub cut = the drop**, even if the sub swells in for that first bar (Love Sosa 1:01).
- **Phrase grid snap:** when every drop starts on the same bar mod 4, any other boundary 1 bar off that grid snaps onto it (`_phrase_grid`, `_snap_to_grid`). All of Edward's timestamps sit on that grid.
- **Breakdown with the kick still in, straight off a drop:** a full 8+ bar piece right after a drop (a gap of 2 bars or less) that is POST_DROP_QUIETER (0.12) quieter than the first groove (power = energy + low/2 + high/2) and POST_DROP_DARKER (0.04) darker (tension) is a breakdown. This came from "Call On Me" (Seven Lions feat. Vancouver Sleep Clinic, 138 BPM): intro 0:00, breakdown 0:14, groove 0:40, build ~1:54, drop 2:00 to 2:50, **breakdown 2:50 to 3:18** (power 1.33 vs the groove's 1.54), groove 3:18 to 3:38, build 3:38, drop 3:45, outro. Edward said everything else on it was perfect. Live wasn't reviewed on it yet.
- Real tracks are checked Python against JS by `tools/real_tracks_js.js` (in a test).

## Breathe It Out Slowly (Seven Lions & Fiora), what it taught
- Fake-out: a "drop" under 12 bars, leading within 16 bars into a 12+ bar drop at least 0.1 brighter (tension), is groove, and the bars up to the real drop are the build (2:46 fake, 3:19 real).
- A short dip where the sub really leaves (2-bar mean 0.5+ under p90) or the top end collapses is a breakdown, not a groove dip (1:49).
- `_riser_builds`: a groove ending in a climbing riser, then losing its sub, gets a build over the riser (2:26).
- A first section longer than 20 bars with the kick running (starting by bar 2-8) = short intro + breakdown (0:06 to 0:56).
- Live: after a 4-8 bar dip, groove loudness = groove (no drop at 2:01); "false start" drop cut back to build on its 4th bar (3:12 → 3:18); a build inside a long drop (relax, then climb); no builds in silence. Live tempo: 2:3 / 3:4 ratio jumps now need a DROP with the sub full (the user's phone showed 150 → 100 slips); not reproducible without the audio.
- Known live misses: 0:06 breakdown (called groove), build 1 at 2:26, a drop flash at 3:12 that's cut 4 bars later.

## Lighting looks (show.py / ShowEngine in engine.js)
- **Adaptive (Edward: "more adaptive, passive", the looks clashed with breakdowns).** The engine follows the music with two smoothed envelopes, kept in beats so they act the same at any frame rate (`_follow` / `follow`): `level` (loudness, ~1 beat) and `drive` (how steady the kick is, ~2 beats).
- **Grooves** still rotate GROOVE_LOOKS (pulse, wave, ping_pong, center_out) every 16 bars, but `_adapt` blends each par from a soft colour wave (no kick) to the look (steady kick) and scales it by the level. Strobes and mover brightness need the drive too.
- **Breakdowns** have ONE calm look, with no timer switching: colour waves breathing with the level, a gentle pulse only while the kick is still in, white sparkles only on real hi-hats (`_hash01` picks which pars, integer-only so Python = JS), and a warm-up toward white over the last third when a build follows.
- Builds with an odd `section_index` use "fill" (pars light from the outside in) instead of the chase. The strobe-rate cap still applies.
- **Drops:** `ripple` and `color_bomb` were added to the styles, the rotations and the page picker.
- **Blinders stay DARK all show** (Edward asked, Dec 2026): no pre-drop swell, no drop-impact hit, no snare / downbeat hits. The fixture kind, colour and flag stay so they can come back as an opt-in. Ask before relighting them.
- **Vibe rules from LD research (Dec 2026, Edward approved items 1-5 and declined the safety limiter).** Research brief for more research (Gemini): `docs/RESEARCH_BRIEF_LIGHTING.md`.
  1. Restraint: intro/outro at 0.5, intro rises and outro fades with progress. Pulse/wave grooves feature half the pars (`FEATURE_BEATS` 32, the others at `UNFEATURED` 0.45). Ping-pong and center-out floors are lower. Breakdowns have a drifting spotlight (`wave^3`), so about a quarter of the pars are bright.
  2. Colour lock: `_pick_palette` builds every section palette from ONE song hue: groove base+35, breakdown base-20/+25 softer, drop base + complementary accent. `rainbow_chase` and `color_bomb` now use the palette (names kept). The song hue resets when `section_index` goes down (new song).
  3. Builds start at one chase step per bar (div 0.25 → 8). The beat before a known drop dips to `PRE_DROP_GLOW` 0.06 on the pars (movers and strobes dark), not pitch black.
  4. Movers are slower: ping-pong sweeps instead of snapping every bar; center-out fans every 2 bars.
  5. Saved tricks: `BIG_STYLES` (color_bomb, strobe_hell, blackout_stabs) are skipped on the 1st drop of a song in auto. Drop n starts its rotation `(n-1)*DROP_OFFSET` further on.
  `test_vibe_rules_color_lock_restraint_and_saved_drops` covers these.
- **Gemini research pass (Dec 2026)** (Edward pasted a sourced report, answering `docs/RESEARCH_BRIEF_LIGHTING.md`). Applied:
  - intro at `INTRO_LEVEL` 0.35
  - builds ramp 10% → 100%
  - drop 1 in auto style is capped at `DROP1_CAP` 0.85 after the impact, with strobes dark (saved for drop 2+)
  - breakdown movers nearly freeze with no kick (vocal breakdown)
  - odds/evens +0.3 on the snare (drum breakdown)
  - hat sparkles ≤ 0.25
  - outro goes to dark over its last 20%

  Follow-up (Edward said yes):
  - **pitch-black** pre-drop beat is back (`PRE_DROP_GLOW` 0)
  - new genre **melodic** (bpm 128–156, cyan→magenta palettes, `PAIR_HUES` 120° pair/accent instead of 35°/180°; page option "Melodic bass")
  - new drop styles **flyout** (movers snap on aimed down, sweep up and out over 2 beats fading to warm white, reset dark) and **ballyhoo** (figure-8s, 2 bars a lap; pars ride a dimmer wave left → right each beat), in the auto/house/progressive/trance/melodic rotations and the page picker

  Still not applied: the safety limiter (Edward declined).
- **"Blinders before the drop" (Edward, 3rd time).** The blinder FIXTURES were already dark. What Edward saw was:
  - the build's near-white wall (92% white at full)
  - strobes ramping and ticking in builds
  - the drop impact going pure white on everything, strobes included

  Fixed:
  - builds drain only to `BUILD_WHITE` 0.55 (stage 2: `BUILD2_WHITE` 0.7)
  - NO strobes/blinders in any build
  - the drop impact is pars + movers in the drop's two colours, with no strobes and no white

  `test_no_white_flash_or_strobes_around_the_drop` guards it. Don't bring white flashes back near drops without asking.
- **Build looks** (`BUILD_LOOKS`, one per build by section_index, or `Controls.build_style` / the page's "Build style" picker):
  - chase
  - fill (outside in)
  - stack (pars join bar by bar, hashed order)
  - split (halves trade, movers flip an X)
  - unison (whole rig breathes, colours roll, movers circle tighter and faster)
- `test_show_python_matches_js_on_every_look` checks every look and style Python against JS, with a pinned palette (`tools/show_js.js` takes an optional `palette`). `test_lights_follow_the_music` checks the adaptive behaviour.

## Max rig (Island Creative rental stock)
`rigs/icm_max.toml` is one Art-Net universe (196 channels):
- 6× Martin MAC Aura XB in STD 14ch. Shutter ch1: 0–19 = CLOSED, 22 = open, 25–64 = strobe fast..slow → `strobe_off` 22, `strobe_range` [64, 25].
- 14× Chauvet COLORdash Par-Hex 12 in 8CH (dim, R, G, B, A, W, UV, strobe): 8 on the truss ("front" group), 6 floor uplights.

Aura ch 9–12 (virtual wheel = 0, R, G, B) are inferred: white is ch 13 and CTC is ch 14, per the Martin manual. Confirm them with `test-rig` on the real fixtures. Power is about 3.5 kW, so spread it over 2–3 × 20 A circuits. Haze runs by hand (Radiance, not DMX yet). The ICM catalog is at island-creative.com/rentals; WebFetch DNS-fails here, so use Tavily extract. `test_icm_max_rig_loads_and_runs_a_show` covers the rig.

## Beat-level boundary refinement
`refine_boundaries` (offline.py / `refineBoundaries` in engine.js) moves NON-drop section starts up to 1 bar either way onto the beat with the sharpest step in mean(energy, sub, high). It needs a step of 0.25+ and at least 2x the bar line's step + 0.15. Drop starts never move. Copy analysis now has `beat_t0`, `beat_energy`, `beat_low` and `beat_high` lines. Breathe It Out boundaries 2:39 / 2:45 / 2:58 (user says ours are ~1 s late) are untested on the real audio; check them with the next paste's beat lines.

## Bug fixes, Dec 23 2026 (Edward: "Fix all five bugs")
- **`--no-strobe` really caps flashing at 2 Hz** (`_calm_flashes` / `calmFlashes`). Before, only the chase was capped; kicks and snare rolls got through (up to 19 flashes a second). All lights share one flash clock, hits in between are skipped, and the known drop's impact is protected. It ONLY runs with strobes off: Edward declined an always-on limiter, so don't extend it to the normal show.
- **Saved analysis** (`track.mp3.jaylights.json`) remembers its tempo range and a fingerprint of `jaylights/analysis/*.py`, so a new `--genre` or new analysis code redoes it. No version number to bump.
- **`test-rig`** obeys `[safety]` `master` and `blinders`, and always gets "lights off" out before closing (closing used to be able to drop the last frame).
- **DMX trouble is reported** (`DmxOutput.problem`: terminal + visualizer banner), and USB dongles reconnect. Tested with a fake dongle only, not on real hardware.
- **rig.toml typos warn** (`_typo_warnings`): settings, kinds, channels, addresses.

## Known gap (Edward decided to leave it)
The web page's Strobes toggle only dims strobe fixtures at draw time, so pars still flash with Strobes off. Edward said no to fixing it (Nov 2026). engine.js can do it now (`strobeEnabled: false` runs the same 2 Hz clock as Python), but the page doesn't pass it. Don't change the page behaviour without asking.

## Scores (stress suite, auto range)
- **Offline, Python = JS:** tempo 100%, beat F 0.99, downbeat 1.00, drop recall 100%, 0.12 false drops per track, build recall 82%.
- **Live (Python):** tempo 100%, beat F 0.92, downbeat 0.59, drop recall 78%, 0.25 false drops per track, build recall 84%, 0.12 false builds per track.
- **Live on real tracks (bar sim):** all 6 heard drops called within a bar, no false drops, 8-9 sections per track. Builds come late (live can't see ahead). Known miss: Not Even Love's 3rd drop (3:14), its sub only dips to 0.45 vs the 0.46 cut.

## ▶ NEXT TASK

The last few sessions were all about the **look** of the show. Analysis work has been on hold. Start by asking Edward what they want; the queue is below. Edward's last message just asked for this handoff.

**A. Get Edward's verdict on the new looks.** Nothing below has been eyeballed by Edward yet:
- 5 build looks
- colour impact, no white wall or strobes around drops
- melodic genre
- flyout and ballyhoo
- ideal rig on the page

Suggest Call On Me with genre **Melodic bass**. If they still see "blinders"/flashes near a drop, have them hit **Mark** on it and paste Copy analysis; the marks line gives the exact time. Then look at what fires there.

**B. Max rig on real gear** (`rigs/icm_max.toml`) when Edward rents it:
- Run `jaylights.bat test-rig --rig rigs/icm_max.toml`.
- Confirm Aura ch 9–12 (inferred: virtual wheel = 0, R, G, B).
- Fix aiming per fixture (`tilt_up`, `invert_pan`/`invert_tilt`, `pan_center`/`tilt_center`).
- Check the Art-Net node is reachable (broadcast 255.255.255.255, universe 0).

Nice follow-ups:
- a **hazer** fixture kind: low all show, a bump before builds (Le Maitre Radiance; DMX chart needed)
- Aura **zoom** driven by the show (tight in drops, wide in breakdowns)

**C. Analysis backlog (paused):**
- **Palm of My Hands** (Odd Mob Remix): paste in `tests/real_tracks/palm_of_my_hands.txt`, 132 BPM, bar 1.818 s. Needs Edward's timestamps.
  - Opus's read: opening groove from 0:00 with 2-beat mutes at 0:02.8 and 0:31.9; the sub fades from 0:40; drop 1 at 1:01.9; breakdown 2:14.7; build ~2:29; drop 2 at 2:43.7; end 3:20.
  - Suspected offline bugs: each 2-beat mute becomes a fake build → drop (a build needs more than a 1-bar mute); the opening groove is called a drop.
  - Suspected live bugs: drop 2 fires ~1.3 s late; the 2nd breakdown is called at 2:21 (should be ~2:14); no build before drop 2.
- **Call On Me live mode** was never reviewed. The paste's live lane looked off (a drop called at 0:12). Ask Edward to run Live before Copy analysis.
- **Not Even Love drop timing**: settle it with Mark (see Other open items 1).
- **More real tracks**, each with Copy analysis (run in Live mode first), Edward's timestamps and the genre. Wanted:
  - a fake-out drop
  - DnB 170+
  - melodic/progressive with a long breakdown
  - soft-drop tech house
  - half-time dubstep

  Workflow for each:
  1. Save to `tests/real_tracks/<name>.txt`.
  2. Map times to bars (time = first bar + bar × bar length).
  3. Fix, then add a `test_real_<name>` test.
  4. Run `python tools/eval_analysis.py --ranges auto --jobs 4`. Scores must not drop.
  5. Check Python = JS, then republish.

**Ground rules from Edward this round (don't undo without asking):**
- **No white flashes near drops**: no white wall in builds (`BUILD_WHITE` 0.55 / `BUILD2_WHITE` 0.7), no strobes in builds, a colour impact, and blinders dark all show. `test_no_white_flash_or_strobes_around_the_drop` guards it.
- The pre-drop beat is **pitch black** (`PRE_DROP_GLOW` 0, Edward's pick).
- Edward **declined the safety limiter** (a global 3 Hz/red-flash filter). Don't push it again; a one-line reminder about the Strobes toggle around Jayden is fine.
- Every look change goes in BOTH `show.py` and `engine.js`. `test_show_python_matches_js_on_every_look` and `..._on_builds` must stay green. Pin the palette in parity tests (the RNGs differ).

### Done earlier (history)
- **Live mode on real tracks**: the causal `LiveSections` machine (`live_sections.py`) plus `simulate_live_bars`. All 6 heard drops on 3 real tracks are called within a bar. Copy analysis dumps `live_*` lines. Known miss: Not Even Love's 3rd drop (3:14). Live builds come late (no lookahead).
- **Build stage 2**: `Section.stage2_bar` → `MusicState.build_stage`/`build_stage2_ahead`, and `Show._build2` steps up. Stage 1 is capped at `STAGE1_TOP` when a stage 2 is coming. The chase flash rate ALWAYS obeys `max_strobe_hz` (2 Hz with strobes off). Detected: Chicken Soup 0:35.9 / 1:40.3, Love Sosa 0:54.5 / 2:37.3.
- **Call On Me** and **Breathe It Out Slowly**: their section rules are above.

## Other open items
1. "Not Even Love" drop lands ~1 s late (75.96 s vs "1:15", 149.80 s vs "2:29"). **Probably not a real bug:** the page clock floors to whole seconds, so 75.96 s *shows* as 1:15, and the bar before each drop has `low` = 0.30 (about half the build), which fits a 2-beat pause before a drop on the grid downbeat. The other possibility is the downbeat being 2 beats off (0.92 s), and whole-second times can't tell them apart. **To settle it:** the page now has a **Mark** button (or the M key). Edward taps it on each drop, and Copy analysis prints a `marks:` line with 0.01 s times and the offset to the nearest pre-analyzed section. Taps run about 0.2 s late, so a gap within ±0.3 s means the grid is fine, and about −0.9 s means the downbeat is 2 beats off. `pre:` and `live:` times are now to 0.01 s as well.
2. Live downbeat is only 0.55 (part of task 1).
3. Hardware: `rigs/icm_max.toml` exists (ICM rental stock). Run `test-rig` on the real fixtures when Edward rents them (task B).
4. Ideas: hazer kind, Aura zoom, Rekordbox/Serato sync, sACN, pixel bars, user-saved looks.

## Working style Edward likes
Be a homie: casual, funny, roast a little, but keep the technical side real. Edward is on their phone a lot (Claude app), so keep replies tight and use tables for timelines. The test page has no audience any more (Edward asked). Their son Jayden was born Dec 6 2024 (turning 2; birthday party the weekend of Dec 6 2026), so keep a light touch on strobe safety (the Strobes toggle, `--no-strobe`) without nagging. Edward usually asks for research via a subagent or Gemini and then pastes the reports; turn them into code-checkable rules and say which ones got applied.
