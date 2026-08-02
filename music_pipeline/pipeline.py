"""End-to-end CLI: extract a melody from a source track and reconstruct
it inside the scale/character of a second theme.

Example
-------
    python -m music_pipeline.pipeline \\
        --source got_theme.mid \\
        --style-preset shur \\
        --tonic 57 \\
        --out output/got_x_shur
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import fusion, melody, scales, synth

MIDI_EXTS = {".mid", ".midi"}


def load_notes(path: str, instrument_index: int | None = None):
    ext = Path(path).suffix.lower()
    if ext in MIDI_EXTS:
        return melody.extract_melody_from_midi(path, instrument_index)
    return melody.extract_melody_from_audio(path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a melody from a source track and reconstruct it in the "
            "scale/character of a second theme (e.g. a Game of Thrones theme "
            "fused with a Persian dastgah)."
        )
    )
    parser.add_argument(
        "--source", required=True, help="Audio or MIDI file to extract the melody from."
    )
    parser.add_argument(
        "--style",
        help="Second audio/MIDI file: its scale is estimated and used as the fusion target.",
    )
    parser.add_argument(
        "--style-preset",
        choices=sorted(scales.PRESETS),
        help="Or use a built-in scale preset instead of --style, e.g. shur, mahur, homayun.",
    )
    parser.add_argument(
        "--tonic",
        type=int,
        default=60,
        help="MIDI tonic note the target scale is built on (default 60 = C4).",
    )
    parser.add_argument(
        "--source-instrument",
        type=int,
        default=None,
        help="If --source is a multi-instrument MIDI file, pick this instrument index.",
    )
    parser.add_argument(
        "--no-ornament",
        action="store_true",
        help="Disable grace-note ornamentation on ornament-prone scale degrees.",
    )
    parser.add_argument(
        "--out",
        default="output/fusion",
        help="Output path prefix; writes <out>.mid and <out>.wav.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    if not args.style and not args.style_preset:
        raise SystemExit("Provide either --style <file> or --style-preset <name>.")

    print(f"[1/4] Extracting melody from source: {args.source}")
    source_notes = load_notes(args.source, args.source_instrument)
    print(f"      -> {len(source_notes)} notes extracted")

    if args.style:
        print(f"[2/4] Deriving target scale from style track: {args.style}")
        style_notes = load_notes(args.style)
        scale = scales.derive_scale_from_notes(style_notes, args.tonic)
    else:
        print(f"[2/4] Using scale preset: {args.style_preset}")
        scale = scales.PRESETS[args.style_preset]
    print(f"      -> target scale '{scale.name}', degrees (cents): {scale.degrees_cents}")

    print("[3/4] Fusing melody into target scale...")
    fused_notes = fusion.fuse_melody(
        source_notes,
        scale,
        tonic_midi=args.tonic,
        ornament=not args.no_ornament,
    )
    print(f"      -> {len(fused_notes)} notes after fusion (incl. ornaments)")

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    print("[4/4] Reconstructing output (MIDI + WAV)...")
    midi_path = synth.notes_to_midi(fused_notes, out_path=str(out_prefix) + ".mid")
    wav_path = synth.notes_to_wav(fused_notes, out_path=str(out_prefix) + ".wav")
    print(f"      -> wrote {midi_path}")
    print(f"      -> wrote {wav_path}")


def main() -> None:
    parser = build_arg_parser()
    run(parser.parse_args())


if __name__ == "__main__":
    main()
