"""Prepare the public ZINC250K and PROTAC-DB 2.0 snapshots as DCT inputs."""

import argparse
import csv
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

ZINC_URL = "https://github.com/the-matter-lab/chemical_vae/blob/main/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
PROTAC_URL = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/protac_10_06_24.csv"
LOGP_SOURCE = f"RDKit {rdBase.rdkitVersion} Crippen MolLogP"
LOGS_SOURCE = "Delaney ESOL with RDKit descriptors, log10 mol/L, estimated"


def prepare_record(record):
    source_id, smiles = record
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles.strip(), params)
        if mol is None or not mol.GetNumHeavyAtoms():
            return source_id, None
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        logp = Crippen.MolLogP(mol)
        aromatic_fraction = sum(atom.GetIsAromatic() for atom in mol.GetAtoms()) / mol.GetNumHeavyAtoms()
        logs = (0.16 - 0.63 * logp - 0.0062 * Descriptors.MolWt(mol)
                + 0.066 * rdMolDescriptors.CalcNumRotatableBonds(mol) - 0.74 * aromatic_fraction)
        return source_id, (canonical, logp, logs)
    except (RuntimeError, ValueError):
        return source_id, None


def prepare_table(output, records, pool):
    seen = set()
    duplicates = 0
    invalid = []
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["smiles", "logp", "logs", "source_id"])
        for source_id, result in pool.imap(prepare_record, records, chunksize=256):
            if result is None:
                invalid.append(source_id)
            elif result[0] in seen:
                duplicates += 1
            else:
                seen.add(result[0])
                writer.writerow([*result, source_id])
    return {"included_unique_smiles": len(seen), "canonical_duplicates": duplicates,
            "invalid_source_ids": invalid, "invalid_count": len(invalid)}


def main(args):
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    with args.zinc.open(encoding="utf-8-sig", newline="") as stream:
        zinc = [(str(index), row["smiles"]) for index, row in enumerate(csv.DictReader(stream), start=1)]
    if len(zinc) != 249455:
        raise ValueError(f"Unexpected Chemical VAE ZINC250K row count: {len(zinc)}")
    with args.protac.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    protac = {}
    for row in rows:
        source_id, smiles = row["Compound ID"], row["Smiles"].strip()
        if source_id in protac and protac[source_id] != smiles:
            raise ValueError(f"Conflicting structures for public Compound ID {source_id}")
        protac[source_id] = smiles
    if len(rows) != 5388 or len(protac) != 3270:
        raise ValueError(f"Unexpected PROTAC-DB 2.0 counts: {len(rows)} records, {len(protac)} IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    with Pool(args.workers) as pool:
        zinc_result = prepare_table(args.out / "zinc250k.csv", zinc, pool)
        protac_result = prepare_table(args.out / "protacdb2.csv", sorted(protac.items()), pool)
    manifest = {
        "zinc250k": dict(zinc_result, url=ZINC_URL, source_rows=len(zinc),
                        source_sha256=hashlib.sha256(args.zinc.read_bytes()).hexdigest()),
        "protac_db_2": dict(protac_result, url=PROTAC_URL, source_rows=len(rows), source_ids=len(protac),
                          source_sha256=hashlib.sha256(args.protac.read_bytes()).hexdigest()),
        "logp_source": LOGP_SOURCE, "logs_source": LOGS_SOURCE,
        "logs_reference": "https://doi.org/10.1021/ci034243x",
    }
    (args.out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zinc", type=Path, required=True)
    parser.add_argument("--protac", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
