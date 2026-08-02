# Music Melody Fusion Pipeline

Extracts the melody from a **source** track and reconstructs it inside the
scale and character of a **second, user-supplied theme** — e.g. take the
"Game of Thrones" main theme and rework it in the style of traditional
Iranian music (a Persian *dastgah*).

```
source track  ──▶  [1] extract melody  ──▶  notes (pitch, rhythm)
                                                    │
style track/preset ─▶ [2] derive/select scale ──▶  target scale
                                                    │
                        [3] fuse: quantize pitches to scale + ornament
                                                    │
                        [4] reconstruct  ──▶  output.mid + output.wav
```

## Install

```bash
pip install -r music_pipeline/requirements.txt
```

## Usage

You supply your own source file (audio `.wav/.mp3/...` or `.mid/.midi`) —
this pipeline does not fetch or include any copyrighted commercial music.

**Fuse a source track with a built-in Persian dastgah preset:**

```bash
python -m music_pipeline.pipeline \
    --source path/to/game_of_thrones_theme.mid \
    --style-preset shur \
    --tonic 57 \
    --out output/got_x_shur
```

**Fuse with a second real track instead of a preset** (its scale is
estimated automatically from a duration-weighted pitch histogram):

```bash
python -m music_pipeline.pipeline \
    --source path/to/game_of_thrones_theme.mid \
    --style path/to/traditional_iranian_santoor.wav \
    --out output/fusion
```

**Try it with no external files**, using the bundled original demo motif:

```bash
python -m music_pipeline.examples.generate_demo_input
python -m music_pipeline.pipeline \
    --source music_pipeline/examples/demo_epic_theme.mid \
    --style-preset shur \
    --out output/demo_fusion
```

Each run writes `<out>.mid` (standard MIDI, microtonal pitches approximated
via pitch-bend) and `<out>.wav` (rendered directly with a built-in pluck
synth, so it plays true microtonal pitch — no soundfont needed).

## CLI options

| Flag | Description |
|---|---|
| `--source` | Audio or MIDI file to extract the melody from (required) |
| `--style` | Second audio/MIDI file; its scale is estimated and used as the fusion target |
| `--style-preset` | Built-in scale instead of `--style`: `major`, `minor`, `shur`, `mahur`, `homayun`, `segah`, `chahargah`, `dashti` |
| `--tonic` | MIDI tonic note the target scale is built on (default `60` = C4) |
| `--source-instrument` | Instrument index to use if `--source` is a multi-track MIDI file |
| `--no-ornament` | Disable grace-note ornamentation |
| `--out` | Output path prefix (default `output/fusion`) |

## How each stage works

1. **Extraction** (`melody.py`) — Audio input uses `librosa.pyin` monophonic
   pitch tracking, collapsing the frame-wise pitch contour into discrete
   notes. MIDI input reduces polyphony to a single lead line via a
   highest-pitch-wins sweep.
2. **Scale selection** (`scales.py`) — Either a named preset or a scale
   estimated from a style track's duration-weighted pitch-class histogram.
   Presets include a few Persian dastgahs expressed as simplified 7-degree
   scales with quarter-tone-ish "neutral" steps (~150 cents) in place of the
   plain major/minor 2nd or 3rd.
3. **Fusion** (`fusion.py`) — Every source note's pitch is snapped to the
   nearest degree of the target scale (preserving its original octave and
   rhythm/contour). Degrees flagged as ornament-prone get a short quarter-
   tone neighbor grace note prepended, loosely modeling Persian vocal
   *tahrir* ornamentation.
4. **Reconstruction** (`synth.py`) — Renders the fused notes to a MIDI file
   (pitch-bend approximates fractional/microtonal pitches, assuming a
   monophonic melody) and directly to a WAV file via a small additive pluck
   synth that supports true microtonal frequencies.

## Honest limitations

- The dastgah scales are simplified pedagogical approximations (fixed
  7-degree scales with representative cent offsets), not a model of the
  full *radif* — real performance moves through multiple gushehs and uses
  melodic cadential formulas (forud) that a fixed scale can't capture.
- MIDI pitch-bend export assumes a monophonic melody line (bends apply
  per-channel); overlapping/polyphonic output isn't supported.
- This tool does not download or include any copyrighted music — bring
  your own legally obtained source/style files, or use the bundled demo
  generator (`examples/generate_demo_input.py`), which produces an
  original placeholder motif, not a transcription of any real song.
