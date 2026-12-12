"""Run molecular similarity screening and target enrichment with local input data."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=root / "inputs",
        help="Directory with local compound tables, embeddings, settings, pathways and encoder checks.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New or empty directory for the analysis tables.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device. Defaults to cuda:0 when available, otherwise cpu.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=80,
        help="Number of queries scored per batch (default: 80).",
    )
    args = parser.parse_args()
    inputs, out = args.inputs.resolve(), args.out.resolve()
    if args.batch < 1 or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error("Choose a positive batch size and an empty output directory.")
    if not inputs.is_dir():
        parser.error("Supply the local data directory with --inputs.")

    from src.library import FILES

    required = [
        "kzg_structures.csv",
        "batman_compound_targets.csv",
        "chembl36_active_compounds.csv",
        "herb_ordered.csv",
        "reference_keys.csv",
        "np_scores.csv",
        "embeddings/compound_id_smiles.csv",
        "settings/fisher_modules.json",
        "settings/null_axes.json",
        "settings/reverse_display.json",
        "pathways/candidate_memberships.csv.gz",
        "pathways/candidate_symbols.txt",
    ]
    for pair in FILES.values():
        required.extend(f"embeddings/{name}" for name in pair)
    for method in ("ecfp4", "molformer", "unimol"):
        required.append(f"encoder_check/KZG13_{method}.npz")
        required.append(f"encoder_check/KZG13_{method}.failures.json")
    missing = [path for path in required if not (inputs / path).is_file()]
    if missing:
        parser.error("Missing local inputs: " + ", ".join(missing))

    def run(script, options):
        subprocess.run(
            [
                sys.executable,
                str(root / "src" / script),
                "--inputs",
                str(inputs),
                *options,
            ],
            check=True,
        )

    compute = ["--batch", str(args.batch)]
    if args.device:
        compute.extend(["--device", args.device])
    run("analysis.py", ["--out", str(out / "ai"), *compute])
    run(
        "analysis.py",
        [
            "--out",
            str(out / "null_archived_identity"),
            "--stages",
            "nulls",
            "--null-identity",
            "archived-row",
            *compute,
        ],
    )
    run("pathways.py", ["--results", str(out), "--out", str(out / "pathways")])
    run("check_study.py", ["--results", str(out)])


if __name__ == "__main__":
    main()
