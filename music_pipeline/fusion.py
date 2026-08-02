"""Stage 3: fusion — quantize the source melody's contour and rhythm
onto the target scale, adding idiomatic grace-note ornamentation
("tahrir"-style) on scale degrees flagged as ornament-prone.
"""
from __future__ import annotations

import math
import random
from typing import List

from .melody import Note
from .scales import Scale


def _circular_dist(a: float, b: float, period: float = 1200.0) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def quantize_pitch(pitch: float, tonic_midi: float, degrees_cents: List[float]):
    """Snap ``pitch`` (MIDI note number) to the nearest degree of the
    target scale, preserving its octave relative to the tonic. Returns
    (new_pitch, degree_index)."""
    semitones_from_tonic = pitch - tonic_midi
    octave = math.floor(semitones_from_tonic / 12.0)
    cents_in_octave = (semitones_from_tonic - octave * 12.0) * 100.0
    idx = min(
        range(len(degrees_cents)),
        key=lambda i: _circular_dist(cents_in_octave, degrees_cents[i]),
    )
    new_pitch = tonic_midi + octave * 12.0 + degrees_cents[idx] / 100.0
    return new_pitch, idx


def fuse_melody(
    source_notes: List[Note],
    scale: Scale,
    tonic_midi: float = 60.0,
    ornament: bool = True,
    ornament_prob: float = 0.5,
    seed: int = 42,
) -> List[Note]:
    """Reconstruct ``source_notes`` inside ``scale``: same rhythm and
    melodic contour, but every pitch is retuned to the nearest degree of
    the target scale. On degrees marked as ornament-prone, optionally
    prepend a short quarter-tone neighbor grace note.
    """
    rng = random.Random(seed)
    ornament_degrees = set(scale.ornament_degrees or [])
    fused: List[Note] = []

    for note in source_notes:
        new_pitch, idx = quantize_pitch(note.pitch, tonic_midi, scale.degrees_cents)
        start, duration, velocity = note.start, note.duration, note.velocity

        if ornament and idx in ornament_degrees and duration > 0.25 and rng.random() < ornament_prob:
            grace_dur = min(0.12, duration * 0.25)
            grace_pitch = new_pitch + rng.choice([-0.5, 0.5])
            fused.append(
                Note(pitch=grace_pitch, start=start, duration=grace_dur, velocity=max(1, velocity - 15))
            )
            start += grace_dur
            duration -= grace_dur

        fused.append(Note(pitch=new_pitch, start=start, duration=duration, velocity=velocity))

    return fused
