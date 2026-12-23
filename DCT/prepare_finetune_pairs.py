"""Build full PROTAC-DB splits and check the printed DCT formula's domain."""

import argparse
import csv
import math
import random
from pathlib import Path

import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import BRICS
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence

from dct_data import (
    PAD, encode, load_checkpoint, load_molecules, make_splits, parse_smiles, select_device, write_json,
)
from dct_model import ConditionalTransformer, StructureObjective, formula_domain, model_precision, validate_precision


def fragment_library(molecules, tokenizer, max_length, size, seed):
    dummy_atom = Chem.MolFromSmarts("[#0]")
    fragments = set()
    for candidate in molecules:
        mol = parse_smiles(candidate.smiles)
        with rdBase.BlockLogs():
            for entry in BRICS.BRICSDecompose(mol):
                fragment = Chem.MolFromSmiles(entry)
                if fragment is None:
                    continue
                fragment = Chem.DeleteSubstructs(fragment, dummy_atom)
                if Chem.SanitizeMol(fragment, catchErrors=True):
                    continue
                if not 5 <= fragment.GetNumHeavyAtoms() <= 25 or len(Chem.GetMolFrags(fragment)) != 1:
                    continue
                smiles = Chem.MolToSmiles(fragment, isomericSmiles=True)
                if len(encode(tokenizer, smiles)) <= max_length:
                    fragments.add(smiles)
    options = sorted(fragments)
    random.Random(seed).shuffle(options)
    if not options:
        raise ValueError("No usable BRICS fragments from the PROTAC training structures")
    return {f"db2_brics_{i:05d}": smiles for i, smiles in enumerate(options[:size], start=1)}


@torch.no_grad()
def embed(model, encoded, device, precision):
    chunks = []
    with model_precision(precision):
        for offset in range(0, len(encoded), 8):
            ids = pad_sequence(encoded[offset:offset + 8], batch_first=True, padding_value=PAD)
            chunks.append(model.molecule_embedding(ids.to(device)).float())
    return torch.cat(chunks)


def build_pairs(model, tokenizer, eligible_train, fragments, device, precision, a):
    objective = StructureObjective(fragments, tokenizer, model.max_length)
    keys = list(fragments)
    fragment_vecs = embed(model, [objective.token_ids[key] for key in keys], device, precision)
    fragment_fps = [objective.fingerprints[key] for key in keys]
    pairs, unmatched = [], []
    for offset in range(0, len(eligible_train), 64):
        group = eligible_train[offset:offset + 64]
        candidate_vecs = embed(model, [ids for _, ids in group], device, precision)
        distance = torch.cdist(candidate_vecs, fragment_vecs, compute_mode="donot_use_mm_for_euclid_dist").cpu()
        similarity = torch.tensor([
            DataStructs.BulkTanimotoSimilarity(objective.scaffold_fingerprint(parse_smiles(mol.smiles)), fragment_fps)
            for mol, _ in group
        ], dtype=torch.float32)
        ds = distance * similarity
        defined = formula_domain(ds)
        for idx, (mol, _) in enumerate(group):
            if not bool(defined[idx].any()):
                unmatched.append(mol.smiles)
                continue
            # Prefer interior-domain pairs before minimizing the difference from a.
            interior = defined[idx] & ds[idx].ge(0.05) & ds[idx].le(0.65)
            eligible = interior if bool(interior.any()) else defined[idx]
            choice = int((ds[idx] - a).abs().masked_fill(~eligible, torch.inf).argmin())
            pairs.append((mol.smiles, keys[choice], float(distance[idx, choice]),
                          float(similarity[idx, choice]), float(ds[idx, choice])))
    return pairs, unmatched


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main(args):
    device = select_device(args.device)
    validate_precision(device, args.precision)
    state = load_checkpoint(args.checkpoint)
    if state["stage"] != "pretrain":
        raise ValueError("Pair preparation requires the pretraining checkpoint")
    tokenizer = Tokenizer.from_str(state["tokenizer"])
    model = ConditionalTransformer(**state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    previous_fit = set(state["seen_smiles"])
    del state

    dataset, duplicates = load_molecules(args.data, ("smiles", "logp", "logs"))
    splits = make_splits(dataset, None, None, previous_fit, args.seed, 0.10, 0.10)
    encoded = [(mol, encode(tokenizer, mol.smiles)) for mol in splits["train"]]
    eligible_train = [(mol, torch.tensor(ids)) for mol, ids in encoded if len(ids) <= model.max_length]
    if not eligible_train:
        raise ValueError("No PROTAC training structures fit the token limit")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, molecules in splits.items():
        write_csv(args.out / f"protac-{name}.csv", ("smiles", "logp", "logs"),
                  ((mol.smiles, *mol.properties) for mol in molecules))
    fragments = fragment_library(
        [mol for mol, _ in eligible_train], tokenizer, model.max_length, args.fragment_limit, args.seed,
    )
    print(f"Checking {len(eligible_train)} PROTAC training structures against {len(fragments)} fragments",
          flush=True)
    pairs, unmatched = build_pairs(model, tokenizer, eligible_train, fragments, device, args.precision, args.a)
    summary = {
        "source_unique_smiles": len(dataset), "input_duplicates": duplicates,
        "split_counts": {name: len(molecules) for name, molecules in splits.items()},
        "train_over_max_length": len(encoded) - len(eligible_train),
        "eligible_train": len(eligible_train), "fragments_screened": len(fragments),
        "pairs_in_domain": len(pairs), "unmatched_train": len(unmatched), "a": args.a,
        "initial_ds_min": min((row[4] for row in pairs), default=None),
        "initial_ds_max": max((row[4] for row in pairs), default=None),
    }
    write_json(args.out / "pair_preflight.json", summary)
    print(summary, flush=True)
    if unmatched:
        write_csv(args.out / "unmatched.csv", ("smiles",), ((s,) for s in unmatched))
        raise ValueError(f"{len(unmatched)} training structures lack a pair satisfying 0 < D*S < 1")
    used = {row[1] for row in pairs}
    write_csv(args.out / "fragments.csv", ("fragment_id", "smiles"),
              ((key, smiles) for key, smiles in fragments.items() if key in used))
    write_csv(args.out / "structure-pairs.csv",
              ("smiles", "fragment_id", "initial_distance", "initial_similarity", "initial_ds"), pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--a", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fragment-limit", type=int, default=1536)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if not math.isfinite(args.a) or not 0 <= args.a <= 1 or args.fragment_limit < 1:
        parser.error("Use a in [0, 1] and a positive --fragment-limit")
    main(args)
