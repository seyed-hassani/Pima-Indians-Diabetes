"""Stage 4: reconstruction — render the fused melody back out as a
standard MIDI file (using pitch-bend to approximate microtonal pitches)
and as a WAV file (a small additive/pluck synth, so no soundfont or
external synthesizer is required).
"""
from __future__ import annotations

from typing import List

import numpy as np

from .melody import Note


def notes_to_midi(
    notes: List[Note],
    out_path: str,
    program: int = 104,
    tempo: float = 120.0,
) -> str:
    """Write ``notes`` to a MIDI file. Fractional MIDI pitches are
    approximated with a pitch-bend event at each note's onset (assumes a
    monophonic melody line, and a default +/-2 semitone bend range).

    program=104 (Sitar) is the closest General MIDI instrument to a
    plucked Persian string instrument (santoor/tar/setar).
    """
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=program, name="fused_melody")

    for n in notes:
        base = int(round(n.pitch))
        base = max(0, min(127, base))
        frac_semitones = n.pitch - base  # in [-0.5, 0.5]
        bend_value = int(np.clip(frac_semitones / 2.0 * 8192, -8192, 8191))

        inst.pitch_bends.append(pretty_midi.PitchBend(pitch=bend_value, time=n.start))
        inst.pitch_bends.append(pretty_midi.PitchBend(pitch=0, time=n.start + n.duration))
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(n.velocity, 1, 127)),
                pitch=base,
                start=n.start,
                end=n.start + n.duration,
            )
        )

    pm.instruments.append(inst)
    pm.write(out_path)
    return out_path


def notes_to_wav(
    notes: List[Note],
    out_path: str,
    sr: int = 44100,
    harmonics=(1.0, 0.55, 0.3, 0.15, 0.08),
    decay: float = 5.5,
) -> str:
    """Render ``notes`` directly to a WAV file with a small additive
    pluck synth (fast attack, exponential decay) — true microtonal
    frequencies, no MIDI/soundfont rounding involved.
    """
    from scipy.io import wavfile

    if not notes:
        raise ValueError("No notes to render")

    total_dur = max(n.start + n.duration for n in notes) + 0.5
    audio = np.zeros(int(total_dur * sr) + 1)

    for n in notes:
        freq = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))
        n_samples = max(1, int(n.duration * sr))
        t = np.arange(n_samples) / sr
        tone = np.zeros(n_samples)
        for h_idx, amp in enumerate(harmonics, start=1):
            tone += amp * np.sin(2 * np.pi * freq * h_idx * t)
        envelope = np.exp(-decay * t) * np.minimum(1.0, t * 200.0)
        tone *= envelope

        start_sample = int(n.start * sr)
        end_sample = start_sample + n_samples
        if end_sample > len(audio):
            audio = np.pad(audio, (0, end_sample - len(audio)))
        audio[start_sample:end_sample] += tone * (n.velocity / 127.0)

    peak = np.max(np.abs(audio)) or 1.0
    audio = audio / peak * 0.9
    wavfile.write(out_path, sr, (audio * 32767).astype(np.int16))
    return out_path
