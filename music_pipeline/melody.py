"""Stage 1: melody extraction.

Turns an audio file (via monophonic pitch tracking) or a MIDI file (via
polyphony reduction) into a flat list of ``Note`` events representing the
main melodic line.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Note:
    """A single melody event. ``pitch`` is a MIDI note number and may be
    fractional (e.g. 61.5) to represent microtonal / quarter-tone pitches."""

    pitch: float
    start: float
    duration: float
    velocity: int = 100


def extract_melody_from_audio(
    path: str,
    sr: int = 22050,
    fmin_note: str = "C2",
    fmax_note: str = "C7",
    frame_length: int = 2048,
    hop_length: int = 512,
    min_note_dur: float = 0.08,
) -> List[Note]:
    """Extract a monophonic melody line from an audio file using pYIN
    pitch tracking, then collapse the frame-wise pitch contour into notes.
    """
    import librosa

    y, sr = librosa.load(path, sr=sr, mono=True)
    f0, _voiced_flag, _voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz(fmin_note),
        fmax=librosa.note_to_hz(fmax_note),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    midi = np.array(
        [librosa.hz_to_midi(f) if f is not None and not np.isnan(f) else np.nan for f in f0]
    )
    return _frames_to_notes(midi, times, min_note_dur=min_note_dur)


def _frames_to_notes(midi: np.ndarray, times: np.ndarray, min_note_dur: float) -> List[Note]:
    notes: List[Note] = []
    cur_pitches: List[float] = []
    cur_start: Optional[float] = None
    prev_rounded: Optional[int] = None

    def flush(end_time: float) -> None:
        nonlocal cur_pitches, cur_start
        if cur_pitches and cur_start is not None:
            dur = end_time - cur_start
            if dur >= min_note_dur:
                notes.append(Note(pitch=float(np.median(cur_pitches)), start=cur_start, duration=dur))
        cur_pitches = []
        cur_start = None

    for t, m in zip(times, midi):
        if np.isnan(m):
            flush(t)
            prev_rounded = None
            continue
        rounded = int(round(m))
        if prev_rounded is None:
            cur_start = t
            cur_pitches = [m]
        elif rounded == prev_rounded:
            cur_pitches.append(m)
        else:
            flush(t)
            cur_start = t
            cur_pitches = [m]
        prev_rounded = rounded

    if len(times):
        flush(times[-1])
    return notes


def extract_melody_from_midi(path: str, instrument_index: Optional[int] = None) -> List[Note]:
    """Load a MIDI file and reduce it to a single monophonic melody line
    (highest-pitch-wins voice reduction, a common lead-line heuristic)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(path)
    instruments = [inst for inst in pm.instruments if not inst.is_drum]
    if not instruments:
        raise ValueError(f"No non-drum instruments found in {path}")
    if instrument_index is not None:
        instruments = [instruments[instrument_index]]

    all_notes = [n for inst in instruments for n in inst.notes]
    melody = _reduce_to_monophonic(all_notes)
    return [
        Note(pitch=float(n.pitch), start=n.start, duration=n.end - n.start, velocity=n.velocity)
        for n in melody
    ]


def _reduce_to_monophonic(notes):
    """Sweep overlapping notes and keep the highest pitch active at any
    instant, trimming the previous note where a higher one begins."""
    import pretty_midi

    if not notes:
        return []
    events = sorted(notes, key=lambda n: (n.start, -n.pitch))
    result: List[pretty_midi.Note] = []
    for n in events:
        if result and n.start < result[-1].end:
            if n.pitch >= result[-1].pitch:
                result[-1].end = n.start
                if result[-1].end <= result[-1].start:
                    result.pop()
                result.append(n)
            # else: lower note buried under the current one, drop it
        else:
            result.append(n)
    result.sort(key=lambda n: n.start)
    return [n for n in result if n.end > n.start]
