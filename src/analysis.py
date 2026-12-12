"""Transfer ChEMBL target annotations and evaluate retrieval, enrichment and target rankings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import false_discovery_control, hypergeom

from library import FILES, Library, nearest

SEED, TOP, NDRAW, GENOME = 42, 200, 1000, 20000
KS = [20, 50, 100, 200]


def primary(lib, inp, out):
    """Collect genes from each constituent's neighbours and test the principal target panel."""
    sources = {}
    neighbours, transferred = [], []
    for name in FILES:
        neighbour_rows, neighbour_scores = nearest(lib.scores(name, lib.kzg))
        all_hits = set()
        for query_row, indices, values in zip(
            lib.kzg, neighbour_rows, neighbour_scores
        ):
            target_genes = lib.unpack(lib.packed_genes(indices))
            all_hits.update(target_genes)
            for rank, (reference_row, score) in enumerate(zip(indices, values), 1):
                neighbours.append(
                    [
                        lib.ids[query_row],
                        name,
                        rank,
                        lib.ids[reference_row],
                        score,
                        lib.keys[query_row] == lib.keys[reference_row],
                    ]
                )
            transferred.extend(
                [lib.ids[query_row], name, g] for g in sorted(target_genes)
            )
        sources[name] = all_hits
    pd.DataFrame(
        neighbours,
        columns=[
            "compound",
            "encoder",
            "rank",
            "chembl_id",
            "similarity",
            "identical_key",
        ],
    ).to_csv(out / "kzg_neighbours.csv", index=False)
    pd.DataFrame(transferred, columns=["compound", "encoder", "gene"]).to_csv(
        out / "kzg_transferred.csv", index=False
    )
    sources["BATMAN"] = set(
        pd.read_csv(inp / "batman_compound_targets.csv").target_symbol.dropna()
    )
    panel = sources["BATMAN"] | sources["MoLFormer"] | sources["Uni-Mol"]
    genes = sorted(panel | sources["ECFP4"])
    source_table = pd.DataFrame(
        {
            source: [int(g in target_genes) for g in genes]
            for source, target_genes in sources.items()
        },
        index=genes,
    )
    source_table.index.name = "gene"
    source_table["principal_panel"] = (
        source_table[["BATMAN", "MoLFormer", "Uni-Mol"]].any(axis=1).astype(int)
    )
    source_table.to_csv(out / "target_sources.csv")
    module_genes = json.loads((inp / "settings/fisher_modules.json").read_text())
    result = []
    for module, members in module_genes.items():
        hits = panel.intersection(members)
        p = hypergeom.sf(len(hits) - 1, GENOME, len(members), len(panel))
        result.append(
            [
                module,
                len(members),
                len(panel),
                len(hits),
                ",".join(sorted(hits)),
                len(hits) * GENOME / (len(members) * len(panel)),
                p,
            ]
        )
    enrichment = pd.DataFrame(
        result,
        columns=[
            "module",
            "module_size",
            "panel_size",
            "hits",
            "overlap_genes",
            "fold",
            "p",
        ],
    )
    enrichment["q_bh"] = false_discovery_control(enrichment.p, method="bh")
    enrichment.sort_values(["p", "module"]).to_csv(
        out / "fisher_modules.csv", index=False
    )
    print("Target transfer and module enrichment completed", flush=True)


def auc(scores, positive):
    """Return the probability that a positive ranks above a negative, counting ties as half."""
    positive_scores = scores[positive]
    negative_scores = np.sort(scores[~positive])
    if not len(positive_scores) or not len(negative_scores):
        return np.nan
    left = np.searchsorted(negative_scores, positive_scores, side="left").sum(
        dtype=np.int64
    )
    right = np.searchsorted(negative_scores, positive_scores, side="right").sum(
        dtype=np.int64
    )
    return (left + right) / (2.0 * len(positive_scores) * len(negative_scores))


def benchmark(lib, out, batch):
    """Test whether a ChEMBL query retrieves other compounds with a shared annotated target."""
    eligible = np.flatnonzero(lib.annotated)
    query_rows = np.random.default_rng(SEED).choice(eligible, 2000, replace=False)
    eligible_index = np.full(lib.n, -1, dtype=int)
    eligible_index[eligible] = np.arange(len(eligible))
    eligible_tensor = torch.as_tensor(eligible, device=lib.device)
    rows = []

    def summarize(q, sim, top):
        positive = np.zeros(len(eligible), dtype=bool)
        for g in lib.gsets[q]:
            positive[eligible_index[lib.grows[g]]] = True
        query_index = eligible_index[q]
        keep = np.ones(len(sim), dtype=bool)
        keep[query_index] = False
        labels = positive[keep]
        auroc = auc(sim[keep], labels)
        return [
            lib.ids[q],
            int(labels.sum()),
            int(len(labels) - labels.sum()),
            auroc,
            labels.mean(),
            *[positive[top[:k]].mean() for k in KS],
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for name in FILES:
            for start in range(0, len(query_rows), batch):
                query_batch = query_rows[start : start + batch]
                sim = lib.scores(name, query_batch)[:, eligible_tensor]
                sim[
                    torch.arange(len(query_batch), device=lib.device),
                    torch.as_tensor(eligible_index[query_batch], device=lib.device),
                ] = -torch.inf
                neighbour_indices, _ = nearest(sim)
                score_rows = sim.cpu().numpy()
                rows.extend(
                    [
                        [name] + r
                        for r in pool.map(
                            summarize, query_batch, score_rows, neighbour_indices
                        )
                    ]
                )
            print("Completed co-target retrieval", name, flush=True)
    df = pd.DataFrame(
        rows,
        columns=[
            "encoder",
            "query",
            "positives",
            "negatives",
            "auroc",
            "random_precision",
            *[f"p{k}" for k in KS],
        ],
    )
    df.to_csv(out / "retrieval_per_query.csv.gz", index=False)
    summary = []
    for name, group in df.groupby("encoder", sort=False):
        for metric in ["auroc", *[f"p{k}" for k in KS]]:
            values = group[metric].dropna()
            summary.append(
                [
                    name,
                    metric,
                    len(group),
                    len(values),
                    values.mean(),
                    values.std(ddof=1) / np.sqrt(len(values)),
                    0.5 if metric == "auroc" else group.random_precision.mean(),
                ]
            )
    pd.DataFrame(
        summary,
        columns=[
            "encoder",
            "metric",
            "sampled",
            "evaluable",
            "mean",
            "sem",
            "baseline",
        ],
    ).to_csv(out / "retrieval_summary.csv", index=False)


def nulls(lib, inp, out, batch, identity_policy):
    """Compare KZG with equal-sized panels drawn from each chemical background."""
    axes = json.loads((inp / "settings/null_axes.json").read_text())
    names = list(axes)
    gene_pos = {g: i for i, g in enumerate(lib.genes)}
    axis_masks = [
        sum(1 << gene_pos[g] for g in axes[a]["genes"] if g in gene_pos) for a in names
    ]
    axis_sizes = np.asarray([len(axes[a]["genes"]) for a in names])
    pools = {
        "ChEMBL": np.arange(lib.n),
        "NP": np.flatnonzero(lib.np_scores >= 0.75),
        "HERB": lib.herb,
    }
    draws = {}
    draw_records = []
    for background, pool in pools.items():
        rng = np.random.default_rng(SEED)
        draws[background] = np.stack(
            [rng.choice(pool, len(lib.kzg), replace=False) for _ in range(NDRAW)]
        )
        for i, d in enumerate(draws[background], 1):
            draw_records.extend(
                (
                    background,
                    i,
                    j,
                    lib.ids[query_row],
                    (
                        len(lib.same.get(lib.keys[query_row], ()))
                        if identity_policy == "full-key"
                        else int(query_row < lib.n)
                    ),
                )
                for j, query_row in enumerate(d, 1)
            )
    pd.DataFrame(
        draw_records,
        columns=[
            "background",
            "draw",
            "position",
            "compound",
            "excluded_identical_reference_records",
        ],
    ).to_csv(out / "null_draw_members.csv.gz", index=False)
    unique_queries = np.unique(
        np.concatenate([lib.kzg, *[v.ravel() for v in draws.values()]])
    )
    targets_by_query = {}
    for start in range(0, len(unique_queries), batch):
        query_rows = unique_queries[start : start + batch]
        target_masks = [0] * len(query_rows)
        for name in FILES:
            sim = lib.scores(name, query_rows)
            if identity_policy == "full-key":
                lib.mask_identity(sim, query_rows)
            else:
                chembl_positions = np.flatnonzero(query_rows < lib.n)
                if len(chembl_positions):
                    sim[chembl_positions, query_rows[chembl_positions]] = -torch.inf
            neighbour_rows, _ = nearest(sim)
            for r, neighbours in enumerate(neighbour_rows):
                target_masks[r] |= lib.packed_genes(neighbours)
        targets_by_query.update(zip(query_rows, target_masks))
        if start % (batch * 40) == 0:
            print("Null queries", start, "/", len(unique_queries), flush=True)

    def overlaps(rows):
        panel = reduce(or_, (targets_by_query[k] for k in rows))
        return panel.bit_count(), [(panel & mask).bit_count() for mask in axis_masks]

    kzg_panel_size, kzg_hits = overlaps(lib.kzg)
    kzg_p = hypergeom.sf(np.asarray(kzg_hits) - 1, GENOME, axis_sizes, kzg_panel_size)
    detail, summary = [], []
    for background, groups in draws.items():
        draw_overlaps = [overlaps(d) for d in groups]
        draw_panel_sizes = np.array([t[0] for t in draw_overlaps])
        draw_hits = np.array([t[1] for t in draw_overlaps])
        draw_p = hypergeom.sf(
            draw_hits - 1, GENOME, axis_sizes[None, :], draw_panel_sizes[:, None]
        )
        # Count draws with enrichment at least as strong as the query panel.
        extreme_counts = (draw_p <= kzg_p).sum(axis=0)
        empirical_fraction = extreme_counts / NDRAW
        monte_carlo_p = (extreme_counts + 1) / (NDRAW + 1)
        adjusted_p = false_discovery_control(monte_carlo_p, method="bh")
        for i, axis in enumerate(names):
            detail.extend(
                zip(
                    [background] * NDRAW,
                    range(1, NDRAW + 1),
                    [axis] * NDRAW,
                    draw_panel_sizes,
                    draw_hits[:, i],
                    draw_p[:, i],
                )
            )
            summary.append(
                [
                    background,
                    axis,
                    axes[axis]["theme"],
                    axis_sizes[i],
                    kzg_panel_size,
                    kzg_hits[i],
                    kzg_p[i],
                    NDRAW,
                    extreme_counts[i],
                    empirical_fraction[i],
                    monte_carlo_p[i],
                    adjusted_p[i],
                ]
            )
    pd.DataFrame(
        detail,
        columns=[
            "background",
            "draw",
            "axis",
            "panel_size",
            "overlap",
            "p_overrepresentation",
        ],
    ).to_csv(out / "null_draw_overlaps.csv.gz", index=False)
    pd.DataFrame(
        summary,
        columns=[
            "background",
            "axis",
            "theme",
            "axis_size",
            "kzg_panel_size",
            "kzg_hits",
            "kzg_p",
            "draws",
            "as_or_more_extreme",
            "empirical_fraction",
            "p_monte_carlo",
            "q_bh_mc",
        ],
    ).to_csv(out / "null_comparisons.csv", index=False)


def reverse(lib, out, batch):
    """Standardize similarity to each target's ten nearest ligands against ChEMBL background queries."""
    background_rows = np.random.default_rng(SEED).choice(
        np.arange(lib.n), 1000, replace=False
    )
    pd.DataFrame({"compound": lib.ids[background_rows]}).to_csv(
        out / "reverse_background.csv", index=False
    )
    queries = np.r_[lib.kzg, background_rows]
    genes = sorted(g for g in lib.grows if len(lib.grows[g]) >= 10)
    ligand_rows = [torch.as_tensor(lib.grows[g], device=lib.device) for g in genes]
    standardized = []
    components = []
    for name in FILES:
        top10_means = np.empty((len(queries), len(genes)), np.float32)
        for start in range(0, len(queries), batch):
            query_batch = queries[start : start + batch]
            sim = lib.scores(name, query_batch)
            batch_means = torch.stack(
                [
                    torch.topk(sim.index_select(1, ix), 10, dim=1).values.mean(1)
                    for ix in ligand_rows
                ],
                dim=1,
            )
            top10_means[start : start + len(query_batch)] = batch_means.cpu().numpy()
        n_kzg = len(lib.kzg)
        background_scores = top10_means[n_kzg:].astype(np.float64)
        background_mean, background_sd = background_scores.mean(
            axis=0
        ), background_scores.std(axis=0)
        if np.any(background_sd <= 0):
            raise ValueError("A target has zero background variance")
        z_scores = (top10_means[:n_kzg] - background_mean) / background_sd
        standardized.append(z_scores)
        for i, compound_id in enumerate(lib.ids[lib.kzg]):
            components.extend(
                zip(
                    [name] * len(genes),
                    [compound_id] * len(genes),
                    genes,
                    [len(b) for b in ligand_rows],
                    top10_means[i],
                    background_mean,
                    background_sd,
                    z_scores[i],
                )
            )
        print("Completed reverse profile", name, len(genes), flush=True)
    pd.DataFrame(
        components,
        columns=[
            "encoder",
            "compound",
            "gene",
            "n_binders",
            "top10_mean",
            "background_mean",
            "background_sd",
            "z",
        ],
    ).to_csv(out / "reverse_components.csv.gz", index=False)
    matrix = pd.DataFrame(
        np.sum(standardized, axis=0).T / np.sqrt(3),
        index=genes,
        columns=lib.ids[lib.kzg],
    )
    matrix.index.name = "gene"
    matrix.to_csv(out / "reverse_matrix.csv")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=root / "inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--null-identity",
        choices=["full-key", "archived-row"],
        default="full-key",
        help="Exclude all ChEMBL rows with the query's full InChIKey (full-key) or only the query's own ChEMBL row (archived-row).",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["primary", "benchmark", "reverse", "nulls"],
        default=["primary", "benchmark", "reverse", "nulls"],
    )
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Choose an empty output directory to preserve existing results")
    lib = Library(args.inputs, args.out, args.device)
    for stage in args.stages:
        if stage == "primary":
            primary(lib, args.inputs, args.out)
        elif stage == "benchmark":
            benchmark(lib, args.out, args.batch)
        elif stage == "reverse":
            reverse(lib, args.out, args.batch)
        else:
            nulls(lib, args.inputs, args.out, args.batch, args.null_identity)
    (args.out / "completed.json").write_text(
        json.dumps(
            {
                "stages": args.stages,
                "batch": args.batch,
                "seed": SEED,
                "null_identity_policy": args.null_identity,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
