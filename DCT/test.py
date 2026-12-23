"""Run held-out likelihood tests, generate molecules, or report generation metrics."""

import argparse
import csv
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski
from rdkit.Contrib.SA_Score import sascorer
from tokenizers import Tokenizer

from dct_data import (
    canonical_smiles, csv_rows, encode_split, finite_float, load_checkpoint, load_fragments,
    load_molecules, normalize, parse_smiles, seed_random, select_device, sha256, write_json,
)
from dct_model import (
    ConditionalTransformer, StructureObjective, decode_samples, formula_domain,
    paper_structure_terms, sample_ids,
)
from train import evaluate_nll, positive_int


def model_from_checkpoint(path, device):
    checkpoint = load_checkpoint(path)
    model = ConditionalTransformer(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, Tokenizer.from_str(checkpoint["tokenizer"]), checkpoint


def heldout(args):
    device = select_device(args.device)
    model, tokenizer, state = model_from_checkpoint(args.checkpoint, device)
    path = args.split_manifest or args.data
    columns = (args.smiles_column, args.logp_column, args.logs_column)
    if len(set(columns)) != 3:
        raise ValueError("SMILES, LogP and LogS must use distinct CSV columns")
    test, duplicates = load_molecules(path, columns, split="test" if args.split_manifest else None)
    overlap = set(state["seen_smiles"]) & {mol.smiles for mol in test}
    if overlap:
        raise ValueError(f"{len(overlap)} test molecules overlap training/validation data (e.g. {min(overlap)})")
    kept, excluded = encode_split(test, tokenizer, model.max_length)
    if not kept:
        raise ValueError("No test molecules fit the checkpoint's token limit")
    results = evaluate_nll(model, kept, state["normalizer"], device, args.batch_size)
    results.update(
        checkpoint_sha256=sha256(args.checkpoint), test_sha256=sha256(path),
        duplicate_rows=duplicates, over_max_length=len(excluded),
        over_max_length_smiles=[mol.smiles for mol, _ in excluded],
        rdkit=rdBase.rdkitVersion,
    )
    write_json(args.out, results)
    print(f"test molecules={results['molecules']} NLL={results['nll']:.5f} -> {args.out}")


def load_conditions(args):
    if args.conditions:
        if any(value is not None for value in (args.logp, args.logs, args.fragment_id, args.samples)):
            raise ValueError("Use --conditions by itself or specify a single condition on the command line")
        conditions = []
        keys = set()
        for line, row in csv_rows(args.conditions, ("condition_id", "logp", "logs", "n_samples")):
            where = f"{args.conditions}:{line}"
            key = row["condition_id"].strip()
            if not key or key in keys:
                raise ValueError(f"{where}: condition_id must be nonempty and unique")
            keys.add(key)
            conditions.append((
                key, (finite_float(row["logp"], where), finite_float(row["logs"], where)),
                row.get("fragment_id", "").strip() or None, positive_int(row["n_samples"]),
            ))
        if not conditions:
            raise ValueError("No sampling conditions")
        return conditions
    if args.logp is None or args.logs is None:
        raise ValueError("Pass --conditions or both --logp and --logs")
    properties = finite_float(args.logp, "--logp"), finite_float(args.logs, "--logs")
    return [("single", properties, args.fragment_id, args.samples or 10000)]


def generate(args):
    if not math.isfinite(args.temperature) or args.temperature <= 0 or args.top_k < 0:
        raise ValueError("Use a positive finite --temperature and nonnegative --top-k")
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed must be between 0 and 2**32 - 1")
    seed_random(args.seed)
    device = select_device(args.device)
    model, tokenizer, state = model_from_checkpoint(args.checkpoint, device)
    conditions = load_conditions(args)
    fragments = load_fragments(args.fragments) if args.fragments else state["config"]["fragments"]
    unknown = {key for _, _, key, _ in conditions if key and key not in fragments}
    if unknown:
        raise ValueError(f"Undefined fragment IDs: {', '.join(sorted(unknown))}")
    has_fragments = any(key for _, _, key, _ in conditions)
    a = args.a if args.a is not None else state["config"].get("a")
    if has_fragments and (a is None or not 0 <= a <= 1):
        raise ValueError("Fragment scoring requires the checkpoint's a or an explicit --a in [0, 1]")
    if args.a is not None and not has_fragments:
        raise ValueError("--a requires a fragment scoring condition")
    objective = StructureObjective(fragments, tokenizer, model.max_length) if has_fragments else None
    if args.ranked_out and any(not key for _, _, key, _ in conditions):
        raise ValueError("--ranked-out requires a fragment for every sampling condition")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(args.out.suffix + ".tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "sample_id", "condition_id", "fragment_id", "requested_logp", "requested_logs",
            "smiles", "eos", "valid", "canonical_smiles", "rdkit_logp",
            "distance", "similarity", "ds", "formula_loss", "formula_status",
        ])
        sample_id = 0
        valid_count = 0
        formula_counts = {}
        for condition_id, props, fragment_id, count in conditions:
            normalized = normalize([props], state["normalizer"], device)
            for offset in range(0, count, args.batch_size):
                size = min(args.batch_size, count - offset)
                ids = sample_ids(model, normalized.expand(size, -1), args.temperature, args.top_k)
                decoded = decode_samples(tokenizer, ids)
                mols = [parse_smiles(smiles) if ended else None for smiles, ended in decoded]
                scores = score_samples(model, ids, mols, fragment_id, objective, a)
                for (smiles, eos), mol, score in zip(decoded, mols, scores):
                    sample_id += 1
                    valid = mol is not None
                    valid_count += int(valid)
                    status = score[-1]
                    formula_counts[status] = formula_counts.get(status, 0) + 1
                    writer.writerow([
                        sample_id, condition_id, fragment_id, *props, smiles, int(eos), int(valid),
                        Chem.MolToSmiles(mol, isomericSmiles=True) if valid else None,
                        Crippen.MolLogP(mol) if valid else None,
                        *score,
                    ])
    pending.replace(args.out)
    if args.ranked_out:
        write_ranked_candidates(args.out, args.ranked_out)
    manifest = dict(
        checkpoint_sha256=sha256(args.checkpoint), csv_sha256=sha256(args.out), seed=args.seed,
        samples=sample_id, valid=valid_count, batch_size=args.batch_size, device=str(device),
        temperature=args.temperature, top_k=args.top_k, conditions=conditions,
        a=a if has_fragments else None, formula_counts=formula_counts,
        fragment_smiles={key: fragments[key] for _, _, key, _ in conditions if key},
        rdkit=rdBase.rdkitVersion,
        ranked_csv_sha256=sha256(args.ranked_out) if args.ranked_out else None,
    )
    write_json(args.out.with_suffix(args.out.suffix + ".json"), manifest)
    print(f"sampled={sample_id} valid={valid_count} -> {args.out}")


@torch.no_grad()
def score_samples(model, ids, molecules, fragment_id, objective, a):
    if fragment_id is None:
        return [(None, None, None, None, "not_requested")] * len(molecules)
    scores = [(None, None, None, None, "invalid_smiles")] * len(molecules)
    selected = [index for index, mol in enumerate(molecules) if mol is not None]
    if selected:
        distances, similarities = objective.components(
            model, ids[selected], [molecules[index] for index in selected], [fragment_id] * len(selected)
        )
        product = distances * similarities
        eligible = formula_domain(product)
        terms = torch.full_like(product, torch.nan)
        if bool(eligible.any()):
            terms[eligible] = paper_structure_terms(distances[eligible], similarities[eligible], a)
        values = zip(distances.tolist(), similarities.tolist(), product.tolist(), terms.tolist())
        for index, (distance, similarity, ds, loss) in zip(selected, values):
            if math.isfinite(loss):
                scores[index] = distance, similarity, ds, loss, "ok"
            else:
                scores[index] = distance, similarity, ds, None, "outside_domain"
    return scores


def write_ranked_candidates(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(output.suffix + ".tmp")
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        valid = [row for row in reader if row["formula_status"] == "ok"]
    valid.sort(key=lambda row: (row["condition_id"], float(row["formula_loss"]), int(row["sample_id"])))
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*columns, "structure_rank"])
        writer.writeheader()
        ranks = {}
        for row in valid:
            key = row["condition_id"]
            ranks[key] = ranks.get(key, 0) + 1
            writer.writerow(dict(row, structure_rank=ranks[key]))
    pending.replace(output)


def load_smiles(path, column, generated=False):
    values = []
    for line, row in csv_rows(path, (column,)):
        smiles = row[column]
        if generated and "eos" in row:
            if row["eos"] not in ("0", "1"):
                raise ValueError(f"{path}:{line}: expected eos of 0 or 1")
            if row["eos"] == "0":
                values.append(None)
                continue
        canonical = canonical_smiles(smiles.strip())
        if canonical is None and not generated:
            raise ValueError(f"{path}:{line}: invalid reference/training SMILES")
        values.append(canonical)
    if not values:
        raise ValueError(f"{path}: no samples")
    return values


def descriptors(mol, smiles):
    return [
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol), len(smiles), Descriptors.BertzCT(mol),
        sascorer.calculateScore(mol),
    ]


def compare_distributions(reference, generated):
    names = ["mw", "rdkit_logp", "hbd", "hba", "canonical_smiles_length", "bertz", "sa"]
    ref = np.asarray([descriptors(parse_smiles(s), s) for s in reference])
    gen = np.asarray([descriptors(parse_smiles(s), s) for s in generated])
    result = {}
    for name, p, q in zip(names, ref.T, gen.T):
        lo, hi = min(p.min(), q.min()), max(p.max(), q.max())
        if lo == hi:
            divergence = 0.0
        else:
            edges = np.linspace(lo, hi, 31)
            hist_ref = np.histogram(p, bins=edges)[0] + 0.5
            hist_gen = np.histogram(q, bins=edges)[0] + 0.5
            hist_ref /= hist_ref.sum()
            hist_gen /= hist_gen.sum()
            divergence = max(0.0, float(np.sum(hist_ref * np.log(hist_ref / hist_gen))))
        result[name] = {
            "kl_reference_to_generated": divergence, "similarity_exp_negative_kl": math.exp(-divergence),
            "reference_quantiles_05_50_95": np.quantile(p, [0.05, 0.50, 0.95]).tolist(),
            "generated_quantiles_05_50_95": np.quantile(q, [0.05, 0.50, 0.95]).tolist(),
        }
    return result


def metrics(args):
    generated = load_smiles(args.generated, args.generated_smiles_column, generated=True)
    valid = [smiles for smiles in generated if smiles is not None]
    unique = set(valid)
    if args.checkpoint:
        state = load_checkpoint(args.checkpoint)
        trained = set(state["trained_smiles"])
        seen = set(state["seen_smiles"])
        train_checksum = sha256(args.checkpoint)
    else:
        trained = set(load_smiles(args.train_csv, args.train_smiles_column))
        seen = trained
        train_checksum = sha256(args.train_csv)
    if args.fcd and not args.reference:
        raise ValueError("--fcd requires --reference")
    results = {
        "generated_sha256": sha256(args.generated),
        "novelty_basis": "checkpoint_training_lineage" if args.checkpoint else "train_csv",
        "novelty_basis_sha256": train_checksum, "training_molecules": len(trained),
        "attempts": len(generated), "valid_count": len(valid), "unique_count": len(unique),
        "validity": len(valid) / len(generated), "uniqueness": len(unique) / len(valid) if valid else None,
        "novelty": len(unique - trained) / len(unique) if unique else None,
        "rdkit": rdBase.rdkitVersion,
    }
    for k in (1000, 10000):
        prefix = valid[:k]
        results[f"uniqueness_first_{k}_valid"] = len(set(prefix)) / len(prefix) if prefix else None
        results[f"denominator_first_{k}_valid"] = len(prefix)
    if args.reference:
        reference = load_smiles(args.reference, args.reference_smiles_column)
        overlap = set(reference) & seen
        if args.reference_kind == "test" and overlap:
            raise ValueError(f"Independent reference overlaps fitted data: {len(overlap)} molecules")
        results["reference"] = {
            "kind": args.reference_kind, "sha256": sha256(args.reference), "molecules": len(reference),
            "overlap_with_fitted_data": len(overlap),
        }
        results["descriptor_distributions"] = compare_distributions(reference, valid) if valid else None
        results["descriptor_kl_score"] = (
            float(np.mean([item["similarity_exp_negative_kl"]
                           for item in results["descriptor_distributions"].values()])) if valid else None
        )
        if args.fcd:
            results["fcd_distance"] = None
            if min(len(reference), len(valid)) >= 2:
                from fcd_torch import FCD

                device = select_device(args.device)
                distance = float(FCD(device=str(device), canonize=False)(ref=reference, gen=valid))
                if not math.isfinite(distance):
                    raise ValueError("ChemNet distance is non-finite")
                results["fcd_distance"] = max(0.0, distance)
                results["fcd_torch"] = version("fcd-torch")
            else:
                results["fcd_reason"] = "ChemNet distance requires at least two valid molecules per set"
    write_json(args.out, results)
    print(f"attempts={len(generated)} valid={len(valid)} unique={len(unique)} -> {args.out}")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True, dest="command")
    testing = subparsers.add_parser("heldout", help="Evaluate conditional likelihood on disjoint test data")
    testing.add_argument("--checkpoint", required=True, type=Path)
    source = testing.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Independent CSV with property labels")
    source.add_argument("--split-manifest", type=Path, help="Read the test rows from train.py's splits.csv")
    testing.add_argument("--smiles-column", default="smiles")
    testing.add_argument("--logp-column", default="logp")
    testing.add_argument("--logs-column", default="logs")
    testing.add_argument("--batch-size", type=positive_int, default=128)
    testing.set_defaults(run=heldout)

    sampling = subparsers.add_parser("generate", help="Save every sampling attempt and structure score")
    sampling.add_argument("--checkpoint", required=True, type=Path)
    sampling.add_argument("--conditions", type=Path, help="CSV with condition_id,logp,logs,n_samples[,fragment_id]")
    sampling.add_argument("--logp", type=float)
    sampling.add_argument("--logs", type=float)
    sampling.add_argument("--fragment-id")
    sampling.add_argument("--fragments", type=Path, help="Override checkpoint fragment_id,smiles CSV")
    sampling.add_argument("--a", type=float, help="Parameter a in the printed equation; defaults to checkpoint a")
    sampling.add_argument("--ranked-out", type=Path, help="Rank attempts with a defined DCT loss within each condition")
    sampling.add_argument("--samples", type=positive_int, help="Single condition sample count (default: 10,000)")
    sampling.add_argument("--batch-size", type=positive_int, default=128)
    sampling.add_argument("--temperature", type=float, default=1.0)
    sampling.add_argument("--top-k", type=int, default=0)
    sampling.add_argument("--seed", type=int, default=42)
    sampling.set_defaults(run=generate)

    evaluation = subparsers.add_parser("metrics", help="Evaluate validity, uniqueness, novelty and distributions")
    evaluation.add_argument("--generated", required=True, type=Path)
    evaluation.add_argument("--generated-smiles-column", default="smiles")
    source = evaluation.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Use all training structures recorded in checkpoint")
    source.add_argument("--train-csv", type=Path, help="Training SMILES when evaluating external outputs")
    evaluation.add_argument("--train-smiles-column", default="smiles")
    evaluation.add_argument("--reference", type=Path, help="Reference SMILES for KL and optional FCD")
    evaluation.add_argument("--reference-kind", choices=["test", "distribution"], default="test")
    evaluation.add_argument("--reference-smiles-column", default="smiles")
    evaluation.add_argument("--fcd", action="store_true", help="Compute the raw ChemNet distance")
    evaluation.set_defaults(run=metrics)

    for command in (testing, sampling, evaluation):
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--device", default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = get_args()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        outputs = [args.out.resolve()]
        if args.command == "generate":
            outputs.append(args.out.with_suffix(args.out.suffix + ".json").resolve())
            if args.ranked_out:
                outputs.append(args.ranked_out.resolve())
        inputs = {value.resolve() for key, value in vars(args).items()
                  if key not in ("out", "ranked_out") and isinstance(value, Path)}
        if set(outputs) & inputs or len(set(outputs)) != len(outputs):
            raise ValueError("Output paths must differ from inputs and each other")
        args.run(args)
    except (OSError, ValueError, argparse.ArgumentTypeError) as error:
        raise SystemExit(f"Evaluation error: {error}") from error
