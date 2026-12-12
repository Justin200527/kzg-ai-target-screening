"""Test enrichment of the principal KZG target panel in KEGG, GO Biological Process and Reactome."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import false_discovery_control, hypergeom


def terms_from_gmt(file):
    terms = {}
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            name, _, *values = line.rstrip("\r\n").split("\t")
            terms.setdefault(name, set()).update(
                value.split(",")[0] for value in values if value
            )
    return terms


def full_memberships(folder, snapshots, genes):
    rows = []
    for library, meta in snapshots.items():
        path = folder / (library + ".gmt")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(
                    f"The library snapshot differs from the study version: {library}"
                )
        for name, members in terms_from_gmt(path).items():
            rows.append(
                [library, name, len(members), ";".join(sorted(genes & members))]
            )
    return pd.DataFrame(
        rows, columns=["library", "term", "term_size", "candidate_genes"]
    )


def main(inputs, results, out, library_dir=None):
    files = inputs / "pathways"
    target = pd.read_csv(results / "ai/target_sources.csv")
    genes = set(target.loc[target.principal_panel.eq(1), "gene"])
    if library_dir:
        snapshots = json.loads((files / "library_sources.json").read_text())
        memberships = full_memberships(library_dir, snapshots, genes)
    else:
        scope = set((files / "candidate_symbols.txt").read_text().splitlines())
        if not genes <= scope:
            raise ValueError(
                "The target panel contains genes outside the study inputs. Supply the full libraries with --library-dir."
            )
        memberships = pd.read_csv(
            files / "candidate_memberships.csv.gz", keep_default_na=False
        )
    profiles = []
    for library, terms in memberships.groupby("library", sort=False):
        rows = []
        for row in terms.itertuples():
            hits = sorted(genes.intersection(row.candidate_genes.split(";")))
            pvalue = hypergeom.sf(len(hits) - 1, 20000, row.term_size, len(genes))
            rows.append(
                [
                    library,
                    row.term,
                    row.term_size,
                    len(genes),
                    len(hits),
                    ";".join(hits),
                    pvalue,
                ]
            )
        table = pd.DataFrame(
            rows,
            columns=[
                "library",
                "term",
                "term_size",
                "panel_size",
                "hits",
                "genes",
                "p",
            ],
        )
        table["q_bh_library"] = false_discovery_control(table.p, method="bh")
        profiles.append(table.sort_values("p"))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(profiles).to_csv(out / "pathway_profile.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--inputs", type=Path, default=root / "inputs")
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--library-dir", type=Path, help="Directory of the three original .gmt files"
    )
    args = parser.parse_args()
    main(args.inputs, args.results, args.out, args.library_dir)
