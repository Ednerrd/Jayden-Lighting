# Research brief: EDM lighting looks for Jaylights

Paste this whole file into Gemini (Deep Research mode if you have it). Ask it to return the report in the
"Output format" section at the bottom, then paste that report back to Claude.

---

## Who this is for

Jaylights is home software that runs an automatic EDM DJ light show from the music. It's built for a home
or small party setup. A **toddler may be in the room**, so flashing and strobe safety matters.

The software already knows, live and ahead of time:
- **Sections**: intro, groove (the main beat), breakdown (calm, often no kick), build (riser), drop, outro
- **Timing**: BPM, beat, bar, the position inside the current section (0–1), and beats until the next section
- **Levels**: overall energy, low/mid/high bands, plus kick, snare and hi-hat hits

It drives these DMX fixtures, laid out left to right:
- RGB / RGBW / RGBWAUV wash PARs and pixel-bar segments
- Moving heads (pan, tilt, color, dimmer)
- Strobes
- Plain dimmer channels
- Audience blinders. **The owner wants these off all show.**

## The problem

The owner says the lights don't have a real EDM-show vibe yet. Sometimes the looks don't match the music,
especially in breakdowns. We want it to feel like a festival lighting designer is running it live:
musical, restrained and building energy, not a random sound-to-light box.

## What a first pass already found (verify, deepen, add numbers)

- Pros build intensity in waves and save their big tricks for later drops (Ed Warren's Skrillex /
  Fred again MSG show, TicketFairy blog).
- Breakdowns should be darker and emptier so the drop feels bigger. A short dip toward dark before
  the drop works well.
- Raw sound-to-light looks cheap. Pros run a steady base look with music-driven accents on top.
- SoundSwitch and Rekordbox Lighting are phrase-driven and often mislabel sections.
- Safety: WCAG 2.3.1 allows at most 3 flashes per second, and saturated red flashes are worse.

**Gap:** we have almost no hard numbers from real lighting designers, so most of our values are guesses.
That's the main thing to fix.

## Research questions

Prefer primary sources: LD interviews (festival and EDM tour LDs, Insomniac, Excision, Seven Lions,
Illenium, Rezz, Fisher shows), grandMA / Avolites / ChamSys busking guides, SoundSwitch and Rekordbox
Lighting manuals, ControlBooth, r/lightingdesign, PLSN, Live Design magazine, and YouTube busking
tutorials (summarize them).

1. **Per-section recipes.** For each section (intro, groove, breakdown, build, drop, outro), give:
   - colors, and how many at once
   - intensity, as a % of full
   - how many fixtures are lit, as a % of the rig
   - chase type and step speed, in beats
   - moving-head positions, patterns and speed (seconds or bars per sweep)
   - strobe use
2. **Energy pacing across a song and a set.** How do LDs keep headroom so drop 2 beats drop 1?
   What do they hold back, and when?
3. **Color.** Palettes by genre: melodic bass / Seven Lions-style, future bass, dubstep, house,
   techno, trance, drum and bass. Cover how many hues per song, analogous vs. complementary,
   when to use white, and how often colors change (per phrase, every 8 or 16 bars?). UV and amber use.
4. **What follows what.** Which fixtures follow the kick, snare, hi-hats, bass and melody/vocals?
   How do LDs light a vocal or melodic breakdown differently from a drum breakdown?
5. **Chase speeds.** Typical step lengths in beats for each section, and when to go half-time or
   double-time.
6. **Moving heads.** Named positions (fan, ballyhoo, crowd, ceiling, cross) and the shapes and
   speeds used per section. What hits on the first beat of the drop?
7. **Builds.** Concrete ramp recipes: intensity curve, chase acceleration, color draining to white,
   strobe ramp, and the last-beat blackout. Does that blackout last 1 beat, half a beat, or a full bar?
8. **Drop looks.** A catalog of named drop looks LDs use (for example "stabs", "pump", "fan blast",
   "crowd sweep"), with when each one fits the music (heavy vs. melodic drops).
9. **Auto-show tools.** What SoundSwitch Autoscript, Rekordbox Lighting, Engine Lighting and
   MaestroDMX do for each phrase type, and what pros dislike about them.
10. **Toddler-safe show.** Flash-rate and area limits, red-flash rules, a safe strobe Hz range, and
    minimum ambient light. Cite Harding / WCAG / ITU / Epilepsy Foundation where possible.

## Output format (please follow exactly)

1. **Per-section recipe table**, one row per section. Columns: color, intensity %, % of fixtures lit,
   chase step (beats), mover pattern + speed, strobe, notes.
2. **Genre palette table**: genre, typical hues (degrees or names), white use, change rate.
3. **Top 15 rules**, each written as something code can check. Example: "Groove chase step ≥ 1 beat,
   default 2 beats." Mark each rule **(S)** if a source backs it or **(H)** if it's a heuristic.
4. **Drop look catalog**: name, description, fixtures used, best-fit music.
5. **What to avoid**: a bullet list.
6. **Safety limits**, with numbers.
7. **Sources**: a URL for every (S) claim.

Be concrete and numeric. Skip generic advice like "match the mood of the music".
