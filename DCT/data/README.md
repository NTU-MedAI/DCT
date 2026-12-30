# LM-PROTAC Wnt3a screening data

These files connect the Wnt3a case study in *LM-PROTAC: a language model-driven PROTAC generation pipeline with dual constraints of structure and property* to the structures chosen for synthesis. Each molecule file has one row per complete PROTAC. The interaction file has one row per warhead–protein segment pair.

## Files

| File | Rows | Contents | Manuscript |
| --- | ---: | --- | --- |
| [generated_9802.csv](generated_9802.csv) | 9,802 | Valid structures in the initial random sample; 150 distinct warheads | Figure 2, Table 4, Table S5 |
| [mdam_filtered_798.csv](mdam_filtered_798.csv) | 798 | Structures retained by MDAM screening; 119 distinct warheads | Figure 2, Table 4, Table S5 |
| [rdkit_filtered_372.csv](rdkit_filtered_372.csv) | 372 | Structures retained by the whole-molecule filter; 87 distinct warheads | Figure 2, Table 4, Table S5 |
| [fotf_cpi_450.csv](fotf_cpi_450.csv) | 450 | FOTF-CPI scores for 150 warheads paired with three Wnt3a segments | Table 3, Table S7 |
| [shortlisted_12.csv](shortlisted_12.csv) | 12 | Complete molecules shortlisted after synthetic feasibility review | Table 4 |
| [synthesized_3.csv](synthesized_3.csv) | 3 | Synthesized compounds in Figure 4 order | Figures 4 and 5, Figure S4 |

## How to trace a compound

Use `Molecule_ID` to join the five molecule files. Use `Warhead_ID` to retrieve the three associated predictions from the interaction file. To keep one row per complete molecule, filter that file to `Is_Best_Segment = 1` before joining. Multiple molecules can share a warhead.

For example, compound **C1** has `Molecule_ID = P00145`. Its warhead ranks ninth. The highest score is 6.154370422 for residues 180–212, displayed as 6.154 in Table 3. The following code uses only the Python standard library and runs from the repository root.

```python
import csv
from pathlib import Path

def rows(name):
    with (Path("DCT") / "data" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

best = {r["Warhead_ID"]: r for r in rows("fotf_cpi_450.csv")
        if r["Is_Best_Segment"] == "1"}
for compound in rows("synthesized_3.csv"):
    hit = best[compound["Warhead_ID"]]
    print(compound["Candidate_ID"], compound["Molecule_ID"],
          hit["Warhead_Rank"], hit["Residue_Range"], hit["CPI_Score"])
```

## Fields and provenance

Files use UTF-8, comma separators, a header row and a decimal point. Import SMILES, identifiers and residue ranges as text. Preserve case, stereochemical symbols and bond notation.

| Field | Meaning |
| --- | --- |
| `Molecule_ID` | Stable key within this release. P followed by the five-digit row number in the initial valid list, excluding its header. This is not a rank. |
| `PROTAC_SMILES` | Complete structure as recorded in the screening lists. |
| `Warhead_ID` | W001–W150, assigned in lexicographic order of canonical isomeric warhead SMILES. This is not a rank. |
| `Warhead_SMILES` | Proposed target-facing group, represented as a separate molecule. |
| `Linker_SMILES`, `E3_Ligand_SMILES` | Linker and ligase recruiter as recorded. These can represent precursors rather than literal substrings of the product SMILES. |
| `Candidate_ID` | R01–R09 identify other shortlisted structures. C1–C3 correspond to compounds 1–3 in Figure 4. |
| `Protein_Sequence`, `Sequence_Length` | One-letter amino acid sequence and its length in residues. |
| `Residue_Range`, `Best_Wnt3a_Segment` | Inclusive, one-based positions in full-length [human Wnt3a, UniProt P56704](https://www.uniprot.org/uniprotkb/P56704/entry). The latter identifies the highest-scoring segment. |
| `CPI_Score` | Numerical prediction from the FOTF-CPI export, used for ranking. The source column was labeled `预测_pKd`. Values were copied without rescaling or rounding. These are model scores, not experimental binding measurements. |
| `Best_CPI_Score` | Maximum of the three scores for the same warhead. |
| `Is_Best_Segment` | 1 for the highest-scoring segment of a warhead and 0 otherwise. |
| `Warhead_Rank` | Rank among 150 distinct warheads in descending order of the maximum score, before rounding. Rank 1 is highest. |

The three screening lists originally recorded the complete molecule, recruiter and linker. We assigned identifiers and reconstructed the warhead column for this release using RDKit 2023.09.6. We matched the recruiter and linker as nonoverlapping connected parts of each molecule and compared the remaining target-facing structure with the 150 scored warheads using canonical isomeric SMILES. For the six records with a carboxylic acid recruiter and the linker `NCCCCCC(=O)O`, the substructure match omitted the acid hydroxyls absent from the coupled product. The CSV files retain the recorded precursor strings. For R05, two possible decompositions described the same complete molecule. The deposited assignment matches the linker recorded in the screening lists.

## Screening and ranking

1. **Validity.** Of 10,000 outputs sampled across generation batches, 9,802 passed the validity check (98.02%). An additional 198 valid outputs brought the property-screening library to 10,000 valid structures. The initial valid list excludes those additions. This release does not contain the invalid attempts or the separate set of 198 additions. The 798 molecules selected by MDAM are a subset of the initial 9,802 valid structures.
2. **MDAM.** The first screen used thresholds for predicted blood–brain barrier permeability, LogS, LogP and toxicity, favoring higher predicted permeability. The file records the retained structures, not per-molecule predictions or numerical thresholds. The benchmark metrics in Table 2 are not selection cutoffs.
3. **Whole-molecule filter.** Using RDKit 2023.09.6 on each complete PROTAC, require molecular weight ≤ 1,500 Da and calculated LogP > 1. Allow at most one violation of these three limits: hydrogen bond donors ≤ 6, hydrogen bond acceptors ≤ 15 and calculated LogP ≤ 5. The functions are `Descriptors.MolWt`, `Crippen.MolLogP`, `Lipinski.NumHDonors` and `Lipinski.NumHAcceptors`. Of the 798 molecules selected by MDAM, 372 passed this filter and advanced to synthetic feasibility review. QED and SAS were not selection criteria.
4. **CPI ranking.** Each warhead has one score for each of residues 68–132, 155–179 and 180–212. To reconstruct Table 3, filter the interaction file to the best segment per warhead, sort numerically by rank and retain ranks 1–10. Table S7 includes all three scores at those ranks. The ten warheads map to 13 complete molecules in the 372-entry set. The top ten illustrate the ranking and were not a selection cutoff.
5. **Selection.** Synthetic chemists reviewed complete molecules in warhead rank order, considering reagent availability, route length and estimated cost. Twelve were shortlisted. Three were selected without structural redesign or recombination. The shortlist is ordered by warhead rank, while the synthesized set is ordered by compound number.

## Software and citation

See the [repository README](../../README.md) for the DCT implementation and the [original FOTF-CPI repository](https://github.com/NTU-MedAI/FOTF-CPI) for interaction modeling. CPI ranking is distinct from DCT structure-loss ranking. When citing these data, identify the LM-PROTAC study and the repository revision used.
