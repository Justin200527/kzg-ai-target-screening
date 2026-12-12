"""Rank targets across constituents and compare independent molecular encodings."""

import argparse
import json
from pathlib import Path

import pandas as pd

from encoding_check import check as check_encodings


def main(inputs, results):
    scores = pd.read_csv(results / "ai/reverse_matrix.csv", index_col="gene").mean(
        axis=1
    )
    selection = json.loads((inputs / "settings/reverse_display.json").read_text())
    displayed = [symbol for _, group in selection for symbol, _ in group]
    # Calculate ranks for the selected genes and for all eligible targets separately.
    ranks = pd.DataFrame(
        {
            "revision_mean": scores,
            "revision_rank_all": scores.rank(ascending=False, method="min"),
            "revision_display_rank": scores.loc[displayed].rank(
                ascending=False, method="min"
            ),
        }
    )
    checks = results / "checks"
    checks.mkdir(parents=True, exist_ok=True)
    ranks.sort_values("revision_rank_all").to_csv(checks / "reverse_target_ranks.csv")
    comparison = check_encodings(inputs)
    if (
        not comparison.loc[comparison.encoder.eq("ecfp4"), "identical_array"].all()
        or comparison.l2_difference.max() > 1e-4
    ):
        raise ValueError(
            "The study encodings differ from their archived representations."
        )
    comparison.to_csv(results / "encoder_recheck_KZG13.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    main(args.inputs, args.results)
