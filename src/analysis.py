"""Reproduce the manuscript's computational panels from the archived molecular vectors."""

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
    sources = {}
    neighbours, transferred = [], []
    for name in FILES:
        ix, vals = nearest(lib.scores(name, lib.kzg))
        all_hits = set()
        for q, indices, values in zip(lib.kzg, ix, vals):
            gs = lib.unpack(lib.packed_genes(indices))
            all_hits.update(gs)
            for rank, (j, score) in enumerate(zip(indices, values), 1):
                neighbours.append(
                    [
                        lib.ids[q],
                        name,
                        rank,
                        lib.ids[j],
                        score,
                        lib.keys[q] == lib.keys[j],
                    ]
                )
            transferred.extend([lib.ids[q], name, g] for g in sorted(gs))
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
    frame = pd.DataFrame(
        {s: [int(g in gs) for g in genes] for s, gs in sources.items()}, index=genes
    )
    frame.index.name = "gene"
    frame["principal_panel"] = (
        frame[["BATMAN", "MoLFormer", "Uni-Mol"]].any(axis=1).astype(int)
    )
    frame.to_csv(out / "target_sources.csv")
    defs = json.loads((inp / "settings/fisher_modules.json").read_text())
    result = []
    for module, members in defs.items():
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
    df = pd.DataFrame(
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
    df["q_bh"] = false_discovery_control(df.p, method="bh")
    df.sort_values(["p", "module"]).to_csv(out / "fisher_modules.csv", index=False)
    print("Principal KZG target transfer and 29 modules completed", flush=True)


def auc(scores, positive):
    """Mann–Whitney probability with half credit for equal positive/negative scores."""
    p = scores[positive]
    n = np.sort(scores[~positive])
    if not len(p) or not len(n):
        return np.nan
    left = np.searchsorted(n, p, side="left").sum(dtype=np.int64)
    right = np.searchsorted(n, p, side="right").sum(dtype=np.int64)
    return (left + right) / (2.0 * len(p) * len(n))


def benchmark(lib, out, batch):
    eligible = np.flatnonzero(lib.annotated)
    qrows = np.random.default_rng(SEED).choice(eligible, 2000, replace=False)
    local = np.full(lib.n, -1, dtype=int)
    local[eligible] = np.arange(len(eligible))
    eligible_tensor = torch.as_tensor(eligible, device=lib.device)
    rows = []

    def summarize(q, sim, top):
        positive = np.zeros(len(eligible), dtype=bool)
        for g in lib.gsets[q]:
            positive[local[lib.grows[g]]] = True
        qloc = local[q]
        keep = np.ones(len(sim), dtype=bool)
        keep[qloc] = False
        y = positive[keep]
        au = auc(sim[keep], y)
        return [
            lib.ids[q],
            int(y.sum()),
            int(len(y) - y.sum()),
            au,
            y.mean(),
            *[positive[top[:k]].mean() for k in KS],
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for name in FILES:
            for s in range(0, len(qrows), batch):
                qb = qrows[s : s + batch]
                sim = lib.scores(name, qb)[:, eligible_tensor]
                sim[
                    torch.arange(len(qb), device=lib.device),
                    torch.as_tensor(local[qb], device=lib.device),
                ] = -torch.inf
                idx, _ = nearest(sim)
                sims = sim.cpu().numpy()
                rows.extend([[name] + r for r in pool.map(summarize, qb, sims, idx)])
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
            v = group[metric].dropna()
            summary.append(
                [
                    name,
                    metric,
                    len(group),
                    len(v),
                    v.mean(),
                    v.std(ddof=1) / np.sqrt(len(v)),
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
    axes = json.loads((inp / "settings/null_axes.json").read_text())
    names = list(axes)
    gene_pos = {g: i for i, g in enumerate(lib.genes)}
    masks = [
        sum(1 << gene_pos[g] for g in axes[a]["genes"] if g in gene_pos) for a in names
    ]
    sizes = np.asarray([len(axes[a]["genes"]) for a in names])
    pools = {
        "ChEMBL": np.arange(lib.n),
        "NP": np.flatnonzero(lib.np_scores >= 0.75),
        "HERB": lib.herb,
    }
    draws = {}
    draw_records = []
    for bg, pool in pools.items():
        rng = np.random.default_rng(SEED)
        draws[bg] = np.stack(
            [rng.choice(pool, len(lib.kzg), replace=False) for _ in range(NDRAW)]
        )
        for i, d in enumerate(draws[bg], 1):
            draw_records.extend(
                (
                    bg,
                    i,
                    j,
                    lib.ids[q],
                    (
                        len(lib.same.get(lib.keys[q], ()))
                        if identity_policy == "full-key"
                        else int(q < lib.n)
                    ),
                )
                for j, q in enumerate(d, 1)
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
    unique = np.unique(np.concatenate([lib.kzg, *[v.ravel() for v in draws.values()]]))
    union = {}
    for s in range(0, len(unique), batch):
        qrows = unique[s : s + batch]
        hitsets = [0] * len(qrows)
        for name in FILES:
            sim = lib.scores(name, qrows)
            if identity_policy == "full-key":
                lib.mask_identity(sim, qrows)
            else:
                chem = np.flatnonzero(qrows < lib.n)
                if len(chem):
                    sim[chem, qrows[chem]] = -torch.inf
            idx, _ = nearest(sim)
            for r, neighbours in enumerate(idx):
                hitsets[r] |= lib.packed_genes(neighbours)
        union.update(zip(qrows, hitsets))
        if s % (batch * 40) == 0:
            print("Null queries", s, "/", len(unique), flush=True)

    def overlaps(rows):
        panel = reduce(or_, (union[k] for k in rows))
        return panel.bit_count(), [(panel & mask).bit_count() for mask in masks]

    nk, khits = overlaps(lib.kzg)
    kp = hypergeom.sf(np.asarray(khits) - 1, GENOME, sizes, nk)
    detail, summary = [], []
    for bg, groups in draws.items():
        panel_hit = [overlaps(d) for d in groups]
        n = np.array([t[0] for t in panel_hit])
        scores = np.array([t[1] for t in panel_hit])
        pv = hypergeom.sf(scores - 1, GENOME, sizes[None, :], n[:, None])
        events = (pv <= kp).sum(axis=0)
        phat = events / NDRAW
        p_mc = (events + 1) / (NDRAW + 1)
        q = false_discovery_control(p_mc, method="bh")
        for i, ax in enumerate(names):
            detail.extend(
                zip(
                    [bg] * NDRAW,
                    range(1, NDRAW + 1),
                    [ax] * NDRAW,
                    n,
                    scores[:, i],
                    pv[:, i],
                )
            )
            summary.append(
                [
                    bg,
                    ax,
                    axes[ax]["theme"],
                    sizes[i],
                    nk,
                    khits[i],
                    kp[i],
                    NDRAW,
                    events[i],
                    phat[i],
                    p_mc[i],
                    q[i],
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
    # All annotated records enter equally for KZG and background queries. This
    # score describes chemical similarity to the recorded target ligand pool.
    bg = np.random.default_rng(SEED).choice(np.arange(lib.n), 1000, replace=False)
    pd.DataFrame({"compound": lib.ids[bg]}).to_csv(
        out / "reverse_background.csv", index=False
    )
    queries = np.r_[lib.kzg, bg]
    genes = sorted(g for g in lib.grows if len(lib.grows[g]) >= 10)
    binders = [torch.as_tensor(lib.grows[g], device=lib.device) for g in genes]
    standardized = []
    components = []
    for name in FILES:
        vals = np.empty((len(queries), len(genes)), np.float32)
        for start in range(0, len(queries), batch):
            qb = queries[start : start + batch]
            sim = lib.scores(name, qb)
            subset = torch.stack(
                [
                    torch.topk(sim.index_select(1, ix), 10, dim=1).values.mean(1)
                    for ix in binders
                ],
                dim=1,
            )
            vals[start : start + len(qb)] = subset.cpu().numpy()
        k = len(lib.kzg)
        ref = vals[k:].astype(np.float64)
        mu, sd = ref.mean(axis=0), ref.std(axis=0)
        if np.any(sd <= 0):
            raise ValueError("A target has zero background variance")
        z = (vals[:k] - mu) / sd
        standardized.append(z)
        for i, c in enumerate(lib.ids[lib.kzg]):
            components.extend(
                zip(
                    [name] * len(genes),
                    [c] * len(genes),
                    genes,
                    [len(b) for b in binders],
                    vals[i],
                    mu,
                    sd,
                    z[i],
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
        help="The archived-row setting is a sensitivity analysis using the same valid vectors, axes and draw IDs.",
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
