"""Align the molecular representations and score queries against the ChEMBL reference."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FILES = {
    "MoLFormer": ("emb_molformer.raw.npz", "emb_tcm_molformer.npz"),
    "Uni-Mol": ("emb_unimol_full.raw.npz", "emb_tcm_unimol.npz"),
    "ECFP4": ("emb_ecfp4.npz", "emb_tcm_ecfp4.npz"),
}


def load_vector(file, ids, sources, dim):
    with np.load(file, allow_pickle=False) as data:
        if not np.array_equal(data["ids"], ids) or not np.array_equal(
            data["sources"], sources
        ):
            raise ValueError(f"Row identities or sources are misaligned in {file}")
        matrix = data["emb"]
    if matrix.shape != (len(ids), dim):
        raise ValueError(f"Unexpected dimensions in {file}: {matrix.shape}")
    return matrix


def vector_status(matrix, fingerprint):
    valid = np.empty(len(matrix), dtype=bool)
    for first in range(0, len(matrix), 8192):
        block = matrix[first : first + 8192]
        if fingerprint:
            if not ((block == 0) | (block == 1)).all():
                raise ValueError("Expected binary Morgan fingerprints")
            ok = (block != 0).any(axis=1)
        else:
            norms = np.linalg.norm(block, axis=1)
            ok = np.isfinite(norms) & (norms > 1.0e-8)
            if np.any(np.abs(norms[ok] - 1) > 0.003):
                raise ValueError("Expected archived, unit-scaled pre-centering vectors")
        valid[first : first + len(block)] = ok
    return valid


class Library:
    """Store ChEMBL, KZG and HERB rows in that order. Only ChEMBL rows supply target annotations."""

    def __init__(self, inputs: Path, output: Path, device):
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        order = pd.read_csv(
            inputs / "embeddings/compound_id_smiles.csv", keep_default_na=False
        )
        herb = pd.read_csv(inputs / "herb_ordered.csv", keep_default_na=False)
        if (
            not order.id.is_unique
            or not herb.ik.str[:14].is_unique
            or (order.smiles == "").any()
        ):
            raise ValueError("Duplicate identities or missing input structures")
        kzg = pd.read_csv(inputs / "kzg_structures.csv").set_index("name")
        reference_keys = (
            pd.read_csv(inputs / "reference_keys.csv").set_index("id").inchikey
        )
        keys = order.id.map(reference_keys).where(
            order.source.eq("ChEMBL"), order.id.map(kzg.inchikey)
        )
        if keys.isna().any() or set(herb.ik.str[:14]) & set(kzg.inchikey.str[:14]):
            raise ValueError(
                "A structure identity is missing or a KZG connectivity block is in HERB"
            )
        self.ids = np.concatenate([order.id.to_numpy(), herb.ik.to_numpy()])
        sources = np.concatenate(
            [order.source.to_numpy(), np.repeat("HERB", len(herb))]
        )
        self.keys = np.concatenate([keys.to_numpy(), herb.ik.to_numpy()])
        matrices, flags = {}, {}
        for name, (ref, tcm) in FILES.items():
            dim = {"MoLFormer": 768, "Uni-Mol": 512, "ECFP4": 2048}[name]
            emb = inputs / "embeddings"
            chembl_kzg_vectors = load_vector(emb / ref, order.id, order.source, dim)
            herb_vectors = load_vector(
                emb / tcm, herb.ik, np.repeat("TCM", len(herb)), dim
            )
            if name == "ECFP4":
                # HERB fingerprints are stored as floats. Check their values before casting.
                vector_status(herb_vectors, True)
                herb_vectors = herb_vectors.astype(np.uint8)
            matrices[name] = np.concatenate([chembl_kzg_vectors, herb_vectors])
            flags[name] = vector_status(matrices[name], name == "ECFP4")
            del chembl_kzg_vectors, herb_vectors
        valid = np.logical_and.reduce(list(flags.values()))
        rejected = pd.DataFrame({"compound_id": self.ids, "source": sources, **flags})
        rejected.loc[~valid].to_csv(output / "excluded_vectors.csv", index=False)
        positions = np.concatenate(
            [
                np.flatnonzero((sources == group) & valid)
                for group in ["ChEMBL", "KZG", "HERB"]
            ]
        )
        self.ids, self.keys = self.ids[positions], self.keys[positions]
        self.n = int(((sources == "ChEMBL") & valid).sum())
        self.kzg = np.flatnonzero(sources[positions] == "KZG")
        self.herb = np.flatnonzero(sources[positions] == "HERB")
        if len(self.kzg) != 13:
            raise ValueError("Expected 13 valid KZG query structures")
        self.matrix = {}
        means = {}
        for name in FILES:
            matrix = matrices.pop(name)[positions]
            if name == "ECFP4":
                # FP16 gives exact integer intersections for these 2048-bit inputs.
                dtype = torch.float16 if self.device.type == "cuda" else torch.float32
                arr = torch.as_tensor(matrix, device=self.device, dtype=dtype)
                self.pop = arr.sum(dim=1, dtype=torch.float32)
            else:
                mean = (
                    matrix[: self.n].mean(axis=0, dtype=np.float64).astype(np.float32)
                )
                means[name] = mean
                matrix -= mean
                for first in range(0, len(matrix), 8192):
                    block = matrix[first : first + 8192]
                    norm = np.linalg.norm(block, axis=1, keepdims=True)
                    if np.any(norm <= 1.0e-8):
                        raise ValueError("Zero vector after reference centering")
                    block /= norm
                arr = torch.as_tensor(matrix, device=self.device, dtype=torch.float32)
            self.matrix[name] = arr
            del matrix
        np.savez(output / "reference_means.npz", **means)
        activities = pd.read_csv(
            inputs / "chembl36_active_compounds.csv",
            usecols=["compound_id", "gene_symbol"],
        ).dropna()
        genes = (
            activities.groupby("compound_id", sort=False)
            .gene_symbol.agg(frozenset)
            .to_dict()
        )
        self.gsets = [genes.get(c, frozenset()) for c in self.ids[: self.n]]
        self.genes = sorted(set().union(*self.gsets))
        gene_ix = {g: i for i, g in enumerate(self.genes)}
        # One bit per gene lets overlapping ligand annotations be counted once.
        self.bits = [sum(1 << gene_ix[g] for g in s) for s in self.gsets]
        groups = defaultdict(list)
        rows_by_key = defaultdict(list)
        for i, (targets, key) in enumerate(zip(self.gsets, self.keys[: self.n])):
            rows_by_key[key].append(i)
            for g in targets:
                groups[g].append(i)
        self.grows = {g: np.asarray(v, dtype=int) for g, v in groups.items()}
        self.same = dict(rows_by_key)
        self.annotated = np.fromiter((bool(g) for g in self.gsets), dtype=bool)
        self.np_scores = (
            pd.read_csv(inputs / "np_scores.csv")
            .set_index("compound_id")
            .np_score.reindex(self.ids[: self.n])
            .to_numpy()
        )
        meta = {
            "inputs": {g: int((sources == g).sum()) for g in ["ChEMBL", "KZG", "HERB"]},
            "eligible": {
                g: int(((sources == g) & valid).sum())
                for g in ["ChEMBL", "KZG", "HERB"]
            },
            "eligible_annotated_chEMBL": int(self.annotated.sum()),
            "np_pool": int((self.np_scores >= 0.75).sum()),
            "kept_kzg": self.ids[self.kzg].tolist(),
            "reference_gene_symbols": len(self.genes),
            "seed": 42,
            "device": str(self.device),
            "torch_version": str(torch.__version__),
        }
        (output / "library.json").write_text(json.dumps(meta, indent=2) + "\n")

    def scores(self, name, rows):
        """Return Tanimoto similarity for ECFP4 or cosine similarity for the centered embeddings."""
        tensor = self.matrix[name]
        rows = torch.as_tensor(rows, device=self.device)
        sim = tensor[rows] @ tensor[: self.n].T
        if name == "ECFP4":
            sim = sim.float()
            sim = sim / (self.pop[rows, None] + self.pop[None, : self.n] - sim)
        return sim

    def mask_identity(self, sim, rows):
        query_indices, reference_indices = [], []
        for i, query_row in enumerate(rows):
            matches = self.same.get(self.keys[query_row], ())
            query_indices.extend([i] * len(matches))
            reference_indices.extend(matches)
        if reference_indices:
            sim[query_indices, reference_indices] = -torch.inf

    def packed_genes(self, indices):
        result = 0
        for j in indices:
            result |= self.bits[j]
        return result

    def unpack(self, bits):
        return {g for i, g in enumerate(self.genes) if (bits >> i) & 1}


def nearest(sim, k=200):
    """Return the top k neighbours. Break score ties by ascending reference row."""
    cutoff = torch.topk(sim, k, dim=1).values[:, -1]
    if not bool(torch.isfinite(cutoff).all()):
        raise ValueError("Too few eligible comparison rows")
    query_rows, reference_rows = torch.where(sim >= cutoff[:, None])
    values = sim[query_rows, reference_rows].cpu().numpy()
    query_rows, reference_rows = query_rows.cpu().numpy(), reference_rows.cpu().numpy()
    offsets = np.r_[0, np.cumsum(np.bincount(query_rows, minlength=len(sim)))]
    indices, ordered = [], []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        rows, scores = reference_rows[start:stop], values[start:stop]
        order = np.lexsort((rows, -scores))[:k]
        indices.append(rows[order])
        ordered.append(scores[order])
    return np.stack(indices), np.stack(ordered)
