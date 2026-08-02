"""Stage 2: target scale — either a built-in preset (including
approximate Persian dastgah scales) or a scale estimated from a second,
user-supplied "style" track.

The dastgah cent values below are simplified pedagogical approximations
of each dastgah's core tetrachord/pentachord, expressed as a fixed
24-tone-ish scale. Real Persian classical music is far richer than a
fixed scale: performance moves through multiple gushehs, uses melodic
cadential formulas (forud), and treats microtonal steps flexibly. This
module captures enough of the flavor (neutral 2nds/3rds/6ths) to give a
recognizable Iranian character to a fused melody, not a full model of
the radif.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .melody import Note


@dataclass
class Scale:
    name: str
    # Scale-degree offsets from the tonic, in cents, within one octave [0, 1200).
    degrees_cents: List[float]
    # Indices into degrees_cents that traditionally carry ornamentation
    # (e.g. the neutral 2nd/6th "tahrir" targets in Shur-family dastgahs).
    ornament_degrees: List[int] = field(default_factory=list)


PRESETS: Dict[str, Scale] = {
    "major": Scale("Western Major", [0, 200, 400, 500, 700, 900, 1100]),
    "minor": Scale("Western Natural Minor", [0, 200, 300, 500, 700, 800, 1000]),
    "shur": Scale(
        "Dastgah-e Shur",
        [0, 150, 300, 500, 700, 800, 1000],
        ornament_degrees=[1, 5],
    ),
    "mahur": Scale("Dastgah-e Mahur", [0, 200, 400, 500, 700, 900, 1100]),
    "homayun": Scale(
        "Dastgah-e Homayun",
        [0, 100, 400, 500, 700, 800, 1100],
        ornament_degrees=[1, 5],
    ),
    "segah": Scale(
        "Dastgah-e Segah",
        [0, 150, 350, 500, 700, 850, 1050],
        ornament_degrees=[1, 2, 5],
    ),
    "chahargah": Scale(
        "Dastgah-e Chahargah",
        [0, 100, 400, 500, 700, 800, 1100],
        ornament_degrees=[1, 5],
    ),
    "dashti": Scale(
        "Avaz-e Dashti",
        [0, 150, 300, 500, 700, 800, 1000],
        ornament_degrees=[1, 5],
    ),
}


def derive_scale_from_notes(
    notes: List[Note],
    tonic_midi: float,
    n_degrees: int = 7,
    bin_cents: float = 50.0,
) -> Scale:
    """Estimate a scale from a style/target track by building a
    duration-weighted pitch-class histogram (relative to ``tonic_midi``)
    and keeping the ``n_degrees`` strongest bins, always including the
    tonic itself (0 cents).
    """
    n_bins = int(round(1200 / bin_cents))
    hist = np.zeros(n_bins)
    for n in notes:
        cents = ((n.pitch - tonic_midi) * 100.0) % 1200.0
        b = int(cents // bin_cents) % n_bins
        hist[b] += max(n.duration, 1e-6)

    if not hist.any():
        return PRESETS["major"]

    ranked = np.argsort(hist)[::-1]
    degrees = {0.0}
    for b in ranked:
        if len(degrees) >= n_degrees:
            break
        degrees.add(round(float(b) * bin_cents, 1))
    return Scale(name="derived-from-style-track", degrees_cents=sorted(degrees))


def get_preset(name: str) -> Optional[Scale]:
    return PRESETS.get(name.lower())
