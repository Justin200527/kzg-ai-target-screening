-- The species filter applies to the assay record.
SELECT
    md.chembl_id AS compound_id,
    cs.canonical_smiles,
    td.chembl_id AS target_chembl_id,
    td.pref_name AS target_name,
    cseq.accession AS uniprot_acc,
    a.standard_type,
    a.standard_value,
    a.standard_units,
    a.pchembl_value,
    ay.confidence_score
FROM activities a
JOIN molecule_dictionary md ON a.molregno = md.molregno
JOIN compound_structures cs ON a.molregno = cs.molregno
JOIN assays ay ON a.assay_id = ay.assay_id
JOIN target_dictionary td ON ay.tid = td.tid
JOIN target_components tc ON td.tid = tc.tid
JOIN component_sequences cseq ON tc.component_id = cseq.component_id
WHERE a.pchembl_value >= 6
  AND ay.assay_organism = 'Homo sapiens'
  AND td.target_type = 'SINGLE PROTEIN'
  AND a.standard_type IN ('IC50', 'Ki', 'EC50', 'Kd')
  AND ay.confidence_score >= 7
  AND cs.canonical_smiles IS NOT NULL
