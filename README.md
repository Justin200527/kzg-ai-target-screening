# Kangzao Granules · AI-assisted target screening

Version 1.0 accompanies the AI target-screening analysis in *Kangzao Granules target IRE1α to restore endoplasmic reticulum homeostasis and delay sexual development in the context of central precocious puberty*. It starts from compound structures assigned to constituents detected in hypothalamic tissue and traces each predicted target to its ChEMBL neighbors or its BATMAN-TCM annotation. The code then tests pathway enrichment, evaluates co-target retrieval, compares chemical backgrounds and ranks candidate targets.

## Running the analysis

Use Python 3.11. Download the two version 1.0 data files into the repository root. The first supplies the MoLFormer representations. The second supplies Uni-Mol representations, ECFP4 fingerprints, ordered reference identities, the filtered ChEMBL activity table and natural-product scores. Each archive extracts into `inputs/`.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c RELEASE_ASSETS.sha256
unzip -q KZG-v1.0-MoLFormer.zip
unzip -q KZG-v1.0-UniMol-ECFP4-reference.zip
sha256sum -c DATA_SHA256SUMS
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python run_ai.py --out reproduction --device cuda:0 --batch 80
```

Use an empty output directory. The reference run used PyTorch 2.11.0 with CUDA 12.8. The script accepts `--device cpu` and a configurable query batch size. The deposited results can be read directly without downloading the reference vectors. [Software and checkpoint versions](inputs/settings/software.json)

## From compound structures to target rankings

| Analysis | What the code does | Study outputs |
| --- | --- | --- |
| Molecular representation | Encodes tissue-annotated constituent structures with MoLFormer-XL and Uni-Mol and calculates ECFP4 fingerprints. Aligns every reference vector to its compound ID and filters invalid representations. | [Constituent structures](inputs/kzg_structures.csv) · [Identification levels](inputs/constituent_annotations.csv) · [Reference counts](results/ai/library.json) · [Excluded vectors](results/ai/excluded_vectors.csv) · [Re-encoding check](results/encoder_recheck_KZG13.csv) |
| Retrieval and target transfer | Each representation retrieves 200 ChEMBL neighbors per constituent. The two learned representations use cosine similarity. ECFP4 uses Tanimoto similarity. Rank determines inclusion without a further similarity cutoff. Targets transfer from the qualifying activity annotations of retrieved compounds. | [Neighbors and scores](results/ai/kzg_neighbours.csv) · [Transferred genes](results/ai/kzg_transferred.csv) · [BATMAN-TCM and representation-specific target sources](results/ai/target_sources.csv) |
| Enrichment | Builds the principal panel from BATMAN-TCM, MoLFormer and Uni-Mol. Tests the 29 curated modules in Fig. 8B and profiles the principal panel against KEGG, GO Biological Process and Reactome. | [Module definitions](inputs/settings/fisher_modules.json) · [All module tests](results/ai/fisher_modules.csv) · [Whole pathway profile](results/pathways/pathway_profile.csv.gz) |
| Chemical-background comparisons | Tests the 18 Fig. 8C axes against ChEMBL, its natural-product-like subset and HERB. Uses 1,000 panels per background with seed 42. Draw-level files retain panel membership and overlaps. Summary tables report empirical fractions and within-background BH adjustments for every axis. | [All comparisons](results/ai/null_comparisons.csv) · [Draw members](results/ai/null_draw_members.csv.gz) · [Draw overlaps](results/ai/null_draw_overlaps.csv.gz) · [Identity-rule sensitivity](results/null_archived_identity/null_comparisons.csv) |
| Retrieval benchmark | Tests whether annotated ChEMBL query molecules retrieve compounds sharing a recorded target. Removes the query itself and evaluates all three representations against the query-specific random baseline for precision. | [Per-query results](results/ai/retrieval_per_query.csv.gz) · [AUROC, precision and standard errors](results/ai/retrieval_summary.csv) |
| Reverse pharmacology | Compares each constituent with the ten closest reference ligands for each eligible target and standardizes scores against background molecules. Reports ranks across all eligible targets and within the Fig. 8E subset. | [Scores by representation](results/ai/reverse_components.csv.gz) · [Full score matrix](results/ai/reverse_matrix.csv) · [Full and displayed ranks](results/checks/reverse_target_ranks.csv) |

Target assignments and rankings are computational predictions. Experimental binding measurements are reported in the manuscript. The input table retains the recorded identification level for each constituent, including the level-2 annotation associated with CID 500181. <!--prov:inputs/constituent_annotations.csv#cid-->

The ChEMBL release-36 query selects human assays with a single-protein target, confidence score ≥7 and pChEMBL ≥6 for IC50, Ki, EC50 or Kd. The primary analysis flags retrieved structures identical to the query. The chemical-background comparison removes every reference entry sharing the query’s full InChIKey. A sensitivity analysis applies the archived identity rule to the same draw members. [ChEMBL SQL](src/chembl36.sql) · [Reference construction](src/library.py) · [Analysis implementation](src/analysis.py)

The named pathway libraries are represented by the size of every term and its membership among study candidate genes. These inputs allow the pathway profile to be recalculated offline. To run it from the complete upstream libraries, save the three named GMT files into a directory and run `python src/pathways.py --library-dir DIRECTORY --out work/pathways`. The script verifies the original snapshot hashes. [Pathway snapshots](inputs/pathways/library_sources.json) · [Study memberships](inputs/pathways/candidate_memberships.csv.gz) · [Mechanism-axis definitions](inputs/settings/null_axes.json)

## Rebuild inputs from provider files

The main analysis uses the deposited vectors and fingerprints. The following commands reconstruct source tables from the original database distributions. The HERB command restores SMILES for fresh encoding in the required row order.

```bash
mkdir -p work
python src/prepare_sources.py activity chembl_36.db work/chembl36_active_compounds.csv
python src/reference_keys.py chembl_36_chemreps.txt.gz inputs/embeddings/compound_id_smiles.csv work/reference_keys.csv
python src/prepare_sources.py batman inputs/kzg_structures.csv known_browse_by_ingredients.txt.gz predicted_browse_by_ingredients.txt.gz Homo_sapiens.gene_info.gz work/batman_compound_targets.csv
python src/prepare_sources.py herb inputs/kzg_structures.csv HERB_ingredient_info_v2.txt work/herb_ordered.csv
python src/prepare_sources.py np inputs/embeddings/compound_id_smiles.csv work/np_scores.csv
```

For fresh encoding, use Transformers 4.40.2 for MoLFormer and Uni-Mol Tools 0.1.5 with the all-hydrogen v1 molecular checkpoint for Uni-Mol. The encoder records failures with compound IDs. The 13 study inputs were independently encoded again during revision. The ChEMBL and HERB representations are those used in the archived analysis. [Encoder code](src/encode.py) · [Constituent-level comparisons](results/encoder_recheck_KZG13.csv)

```bash
python src/encode.py inputs/embeddings/compound_id_smiles.csv ECFP4 work/emb_ecfp4.npz
python src/encode.py inputs/embeddings/compound_id_smiles.csv MoLFormer work/emb_molformer.raw.npz
python src/encode.py inputs/embeddings/compound_id_smiles.csv Uni-Mol work/emb_unimol_full.raw.npz
python src/encode.py work/herb_ordered.csv ECFP4 work/emb_tcm_ecfp4.npz
python src/encode.py work/herb_ordered.csv MoLFormer work/emb_tcm_molformer.npz
python src/encode.py work/herb_ordered.csv Uni-Mol work/emb_tcm_unimol.npz
```

## Data and model credits

The molecular identity and activity tables derive from EMBL-EBI ChEMBL release 36. The activity table is a filtered extract with gene-symbol annotations. ChEMBL-derived database material retains the ChEMBL CC BY-SA 3.0 license. The study workflow calculated the fingerprints and molecular vectors. [ChEMBL release 36](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

The learned representations use IBM MoLFormer-XL and Uni-Mol v1. BATMAN-TCM 2.0 supplies the baseline constituent–target annotations. HERB supplies the medicinal-plant chemical background and Enrichr the named pathway libraries. [IBM MoLFormer checkpoint](https://huggingface.co/ibm/MoLFormer-XL-both-10pct/tree/7b12d946c181a37f6012b9dc3b002275de070314) · [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) · [BATMAN-TCM](https://bionet.ncpsb.org.cn/batman-tcm/) · [HERB](https://herb.ac.cn/) · [Enrichr](https://maayanlab.cloud/Enrichr/#libraries)
