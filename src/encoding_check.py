"""Compare three independently regenerated KZG encodings against the archived arrays."""

import json
import zipfile
import numpy as np
import pandas as pd


def leading_vectors(path, ids):
    with np.load(path, allow_pickle=False) as data:
        sources = data["sources"]
        ix = np.flatnonzero(sources == "KZG")
        if len(ix) != len(ids) or not np.array_equal(data["ids"][ix], ids):
            raise ValueError(f"Misaligned KZG identities in {path}")
        if not np.array_equal(ix, np.arange(len(ids))):
            return data["emb"][ix]
    with zipfile.ZipFile(path) as z, z.open("emb.npy") as f:
        version = np.lib.format.read_magic(f)
        reader = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, fortran, dtype = reader(f)
        if fortran:
            raise ValueError("Unexpected Fortran-order molecular archive")
        count = len(ids) * shape[1]
        return np.frombuffer(
            f.read(count * dtype.itemsize), dtype=dtype, count=count
        ).reshape(len(ids), shape[1])


def check(inputs):
    rows = []
    for name, raw in [
        ("ecfp4", "emb_ecfp4"),
        ("molformer", "emb_molformer.raw"),
        ("unimol", "emb_unimol_full.raw"),
    ]:
        folder = inputs / "encoder_check"
        if json.loads((folder / f"KZG13_{name}.failures.json").read_text()):
            raise ValueError(f"Failed KZG encodings for {name}")
        with np.load(folder / f"KZG13_{name}.npz", allow_pickle=False) as z:
            ids = z["ids"]
            query = z["emb"].astype(float)
        archived = leading_vectors(inputs / "embeddings" / (raw + ".npz"), ids).astype(
            float
        )
        for cid, one, two in zip(ids, query, archived):
            equal = np.array_equal(one, two)
            norm = np.linalg.norm(one) * np.linalg.norm(two)
            if norm == 0:
                raise ValueError(f"Zero KZG vector {cid}, {name}")
            rows.append([cid, name, equal, np.linalg.norm(one - two), one @ two / norm])
    return pd.DataFrame(
        rows,
        columns=["compound", "encoder", "identical_array", "l2_difference", "cosine"],
    )
