"""Generates a short, original placeholder MIDI motif so the fusion
pipeline can be exercised end-to-end without needing a copyrighted
source track. This is NOT a transcription of any existing song — just a
generic minor-key "epic theme" shape (slow rising arpeggio, held peak,
descending resolution) to demo the mechanics of the pipeline.

Usage:
    python -m music_pipeline.examples.generate_demo_input
"""
from __future__ import annotations

from pathlib import Path

# (pitch, start, duration, velocity)
DEMO_MOTIF = [
    (50, 0.0, 0.6, 90),   # D3
    (57, 0.6, 0.6, 90),   # A3
    (62, 1.2, 0.6, 95),   # D4
    (65, 1.8, 0.6, 95),   # F4
    (69, 2.4, 1.2, 105),  # A4 (held)
    (65, 3.6, 0.6, 90),   # F4
    (62, 4.2, 0.6, 90),   # D4
    (57, 4.8, 0.6, 85),   # A3
    (50, 5.4, 1.8, 100),  # D3 (resolution, held)
]


def generate(out_path: str = "music_pipeline/examples/demo_epic_theme.mid") -> str:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=90)
    inst = pretty_midi.Instrument(program=48, name="demo_theme")  # strings
    for pitch, start, dur, vel in DEMO_MOTIF:
        inst.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=start + dur)
        )
    pm.instruments.append(inst)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pm.write(out_path)
    return out_path


if __name__ == "__main__":
    path = generate()
    print(f"Wrote demo source theme to {path}")
