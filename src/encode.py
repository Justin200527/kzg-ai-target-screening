"""Encode an ordered SMILES table as ECFP4 fingerprints or unit-length molecular embeddings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "7b12d946c181a37f6012b9dc3b002275de070314"


def encode(table, method, batch, device, model):
    invalid = []
    if method == "ECFP4":
        from rdkit import Chem, DataStructs
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

        generator = GetMorganGenerator(radius=2, fpSize=2048)
        result = np.zeros((len(table), 2048), np.uint8)
        for i, smiles in enumerate(table.smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                invalid.append([str(table.id.iloc[i]), "unparseable SMILES"])
            else:
                DataStructs.ConvertToNumpyArray(
                    generator.GetFingerprint(mol), result[i]
                )
        return result, invalid
    if method == "MoLFormer":
        import torch
        from transformers import AutoTokenizer, AutoModel

        checkpoint = str(model) if model else "ibm/MoLFormer-XL-both-10pct"
        model_options = {"trust_remote_code": True}
        if model is None:
            model_options["revision"] = COMMIT
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, **model_options)
        encoder = (
            AutoModel.from_pretrained(
                checkpoint, deterministic_eval=True, **model_options
            )
            .eval()
            .to(device)
        )

        def infer(smiles):
            tokens = tokenizer(
                smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=202,
            ).to(device)
            with torch.inference_mode():
                mask = tokens.attention_mask.unsqueeze(-1)
                hidden_states = encoder(**tokens).last_hidden_state
                return ((hidden_states * mask).sum(1) / mask.sum(1)).cpu().numpy()

        dim = 768
    else:
        from unimol_tools import UniMolRepr

        encoder = UniMolRepr(
            data_type="molecule",
            model_name="unimolv1",
            remove_hs=False,
            use_gpu=device.startswith("cuda"),
        )

        def infer(smiles):
            value = encoder.get_repr(smiles)
            return np.asarray(
                value["cls_repr"] if isinstance(value, dict) else value,
                dtype=np.float32,
            )

        dim = 512
    vectors = np.zeros((len(table), dim), dtype=np.float32)
    for start in range(0, len(table), batch):
        block = table.iloc[start : start + batch]
        try:
            embeddings = np.asarray(infer(block.smiles.tolist()), dtype=np.float32)
        except Exception as ex:
            # A failed batch keeps its row positions as zero vectors and its IDs in the failure log.
            invalid.extend([str(cid), f"{type(ex).__name__}: {ex}"] for cid in block.id)
            continue
        if embeddings.shape != (len(block), dim):
            raise ValueError(
                f"Unexpected encoder shape {embeddings.shape} for {len(block)} compounds"
            )
        norms = np.linalg.norm(embeddings, axis=1)
        valid = np.isfinite(norms) & (norms > 1.0e-8)
        vectors[start : start + len(block)][valid] = (
            embeddings[valid] / norms[valid, None]
        )
        invalid.extend(
            [str(cid), "nonfinite or zero representation"] for cid in block.id[~valid]
        )
    return vectors, invalid


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("method", choices=["ECFP4", "MoLFormer", "Uni-Mol"])
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--molformer-snapshot", type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output path")
    tab = pd.read_csv(a.table, keep_default_na=False)
    herb = "ik" in tab
    if herb:
        tab = tab.rename(columns={"ik": "id"}).assign(source="TCM")
    if not tab.id.is_unique or tab.smiles.eq("").any():
        raise ValueError("Duplicate IDs or missing structures")
    batch = a.batch or (
        {
            "MoLFormer": 256 if herb else 512,
            "Uni-Mol": 1 if herb else 256,
            "ECFP4": 1,
        }[a.method]
    )
    vectors, failures = encode(tab, a.method, batch, a.device, a.molformer_snapshot)
    np.savez_compressed(
        a.out,
        ids=tab.id.to_numpy(dtype=str),
        sources=tab.source.to_numpy(dtype=str),
        emb=vectors,
    )
    a.out.with_suffix(".failures.json").write_text(
        json.dumps(failures, indent=2) + "\n"
    )
    if len(failures) == len(tab):
        raise RuntimeError(
            "The encoder produced no valid molecular vectors. Inspect failures.json"
        )
