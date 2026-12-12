"""Build the ChEMBL activity, BATMAN-TCM target, HERB structure and natural-product score tables."""

import argparse
import gzip
import re
import sqlite3
from pathlib import Path

import pandas as pd
from rdkit import Chem


def activity(db, out):
    query = Path(__file__).with_name("chembl36.sql").read_text()
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        records = pd.read_sql_query(query, conn).drop_duplicates(
            ["compound_id", "target_chembl_id", "standard_type", "pchembl_value"]
        )
        # ChEMBL records gene symbols as component synonyms linked to UniProt accessions.
        mapping = dict(
            conn.execute(
                """SELECT s.accession, y.component_synonym
            FROM component_sequences s JOIN component_synonyms y ON s.component_id=y.component_id
            WHERE y.syn_type='GENE_SYMBOL' AND s.accession IS NOT NULL AND y.component_synonym IS NOT NULL"""
            )
        )
    records["gene_symbol"] = records.uniprot_acc.map(mapping)
    columns = [
        "compound_id",
        "canonical_smiles",
        "target_chembl_id",
        "target_name",
        "uniprot_acc",
        "gene_symbol",
        "standard_type",
        "standard_value",
        "standard_units",
        "pchembl_value",
        "confidence_score",
    ]
    records[columns].to_csv(out, index=False, encoding="utf-8-sig")


def batman(kzg, known, predicted, geneinfo, out):
    drugs = pd.read_csv(kzg).set_index("pubchem_cid").name.to_dict()
    genes = pd.read_csv(
        geneinfo, sep="\t", usecols=["GeneID", "Symbol", "Synonyms"]
    ).dropna(subset=["GeneID"])
    entrez = dict(zip(genes.GeneID, genes.Symbol))
    aliases = {}
    for r in genes.itertuples():
        aliases[r.Symbol.upper()] = r.Symbol
        if isinstance(r.Synonyms, str):
            for g in r.Synonyms.split("|"):
                if g != "-":
                    aliases.setdefault(g.strip().upper(), r.Symbol)
    pairs = []
    source = pd.read_csv(known, sep="\t")
    for r in source[source.PubChem_CID.isin(drugs)].itertuples():
        for t in str(r.known_target_proteins).split("|"):
            t = t.strip()
            if t and t != "nan":
                pairs.append(
                    [r.PubChem_CID, aliases.get(t.upper(), t), 1.0, "L1_known"]
                )
    with gzip.open(predicted, "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            fields = line.strip().split()
            if (
                len(fields) < 2
                or not fields[0].isdigit()
                or int(fields[0]) not in drugs
            ):
                continue
            for gid, prob in re.findall(r"(\d+)\(([01]\.\d+)\)", fields[-1]):
                g = entrez.get(int(gid))
                if g and float(prob) >= 0.6:
                    pairs.append([int(fields[0]), g, float(prob), "L2_predicted"])
    table = pd.DataFrame(
        pairs, columns=["pubchem_cid", "target_symbol", "prob", "source"]
    )
    final = table.groupby(["pubchem_cid", "target_symbol"], as_index=False).agg(
        best_prob=("prob", "max"),
        sources=("source", lambda s: ";".join(sorted(set(s)))),
    )
    final["compound_name"] = final.pubchem_cid.map(drugs)
    final.to_csv(out, index=False, encoding="utf-8-sig")


def herb(kzg, source, out):
    excluded = set(pd.read_csv(kzg).inchikey.str[:14])
    table = pd.read_csv(
        source, sep="\t", usecols=["Canonical_smiles"], low_memory=False
    )
    rows = []
    for smi in table.Canonical_smiles.dropna().astype(str):
        if smi in {"nan", "NA"} or len(smi) <= 3:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        key = Chem.MolToInchiKey(mol)
        if key[:14] not in excluded:
            rows.append([key, Chem.MolToSmiles(mol)])
            excluded.add(key[:14])
    pd.DataFrame(rows, columns=["ik", "smiles"]).to_csv(out, index=False)


def natural_products(order, out):
    from rdkit.Contrib.NP_Score import npscorer

    model = npscorer.readNPModel()
    rows = []
    for r in pd.read_csv(order).itertuples():
        mol = Chem.MolFromSmiles(r.smiles)
        if mol is not None:
            rows.append([r.id, r.source, npscorer.scoreMol(mol, model)])
    pd.DataFrame(rows, columns=["compound_id", "source", "np_score"]).to_csv(
        out, index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    spec = {
        "activity": (activity, ["db", "out"]),
        "batman": (batman, ["kzg", "known", "predicted", "geneinfo", "out"]),
        "herb": (herb, ["kzg", "source", "out"]),
        "np": (natural_products, ["order", "out"]),
    }
    for stage, (_, names) in spec.items():
        sub = subs.add_parser(stage)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new destination for a database rebuild")
    func, names = spec[args.stage]
    func(*(getattr(args, n) for n in names))
