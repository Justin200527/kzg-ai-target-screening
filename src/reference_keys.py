"""Read standard InChIKeys from ChEMBL 36 chemreps or SQLite in the study's reference order."""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def build(db, order, out):
    rows = pd.read_csv(order)
    rows = rows.loc[rows.source.eq("ChEMBL"), ["id"]]
    if not rows.id.is_unique:
        raise ValueError("Duplicate ChEMBL compound IDs")
    if db.name.endswith(".txt.gz"):
        chunks = pd.read_csv(
            db, sep="\t", usecols=["chembl_id", "standard_inchi_key"], chunksize=120000
        )
        wanted = set(rows.id)
        keys = pd.concat(
            [d[d.chembl_id.isin(wanted)] for d in chunks], ignore_index=True
        )
        keys = keys.rename(
            columns={"chembl_id": "id", "standard_inchi_key": "inchikey"}
        )
    else:
        keys = sqlite_keys(db, rows)
    rows = rows.merge(keys, how="left", on="id", validate="one_to_one")
    if (
        not rows.inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
        .fillna(False)
        .all()
    ):
        raise ValueError("Missing or invalid ChEMBL standard InChIKey")
    rows.to_csv(out, index=False)


def sqlite_keys(db, rows):
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.execute("CREATE TEMP TABLE query_ids (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO query_ids VALUES (?)", ((c,) for c in rows.id))
        keys = pd.read_sql_query(
            """SELECT q.id, c.standard_inchi_key AS inchikey
            FROM query_ids q JOIN molecule_dictionary m ON m.chembl_id=q.id
            JOIN compound_structures c ON c.molregno=m.molregno""",
            conn,
        )
    return keys


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["db", "order", "out"]:
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(args.db, args.order, args.out)
