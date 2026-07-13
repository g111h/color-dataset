from __future__ import annotations

import argparse
import json

from color_mix.spectrum_lab import recompute_lab_table_from_spectra, spectrum_file_to_lab


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert a reflectance spectrum table to CIE Lab.")
    parser.add_argument("spectrum_file", nargs="?", help="CSV/XLS/XLSX file. Defaults to first column=wavelength, second=reflectance.")
    parser.add_argument("--wavelength-column", default=None)
    parser.add_argument("--reflectance-column", default=None)
    parser.add_argument("--illuminant", default="D65")
    parser.add_argument("--observer", default="CIE 1931 2 Degree Standard Observer")
    parser.add_argument("--smooth", action="store_true", help="Apply Savitzky-Golay smoothing before conversion.")
    parser.add_argument("--lab-table", nargs="*", default=None, help="Recompute L/a/b for one or more wide Lab tables and write *_2.csv outputs.")
    parser.add_argument("--output", nargs="*", default=None, help="Output path(s) for --lab-table. Defaults to input stem + _2.csv.")
    parser.add_argument("--no-baseline", action="store_true", help="Use raw *_reflectance columns instead of reflectance / baseline * 100 for --lab-table.")
    parser.add_argument("--wavelength-min", type=float, default=None)
    parser.add_argument("--wavelength-max", type=float, default=None)
    parser.add_argument("--wavelength-step", type=float, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.lab_table is not None:
        if not args.lab_table:
            parser.error("--lab-table requires at least one input CSV")
        outputs = args.output or [None] * len(args.lab_table)
        if len(outputs) != len(args.lab_table):
            parser.error("--output must provide the same number of paths as --lab-table")

        written = []
        for input_path, output_path in zip(args.lab_table, outputs):
            written_path = recompute_lab_table_from_spectra(
                input_path,
                output_csv=output_path,
                illuminant=args.illuminant,
                observer=args.observer,
                smooth=args.smooth,
                use_baseline=not args.no_baseline,
                wavelength_min=args.wavelength_min,
                wavelength_max=args.wavelength_max,
                wavelength_step=args.wavelength_step,
            )
            written.append(str(written_path))
        print(json.dumps({"written": written}, ensure_ascii=False, indent=2))
        return

    if not args.spectrum_file:
        parser.error("spectrum_file is required unless --lab-table is used")

    lab = spectrum_file_to_lab(
        args.spectrum_file,
        wavelength_column=args.wavelength_column,
        reflectance_column=args.reflectance_column,
        illuminant=args.illuminant,
        observer=args.observer,
        smooth=args.smooth,
    )
    print(json.dumps({"L": float(lab[0]), "a": float(lab[1]), "b": float(lab[2])}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
