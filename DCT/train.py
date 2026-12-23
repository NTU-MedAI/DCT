"""Pretrain on ZINC250K or fine-tune a pretrained checkpoint on PROTAC-DB 2.0."""

import argparse
import csv
import math
import random
from pathlib import Path

import torch
from rdkit import rdBase
from tokenizers import Tokenizer, __version__ as tokenizers_version
from torch.optim import Adam
from torch.utils.data import DataLoader

from dct_data import (
    FORMAT_VERSION, PAD, canonical_smiles, collate, csv_rows, encode_split, fit_normalizer, fit_tokenizer,
    load_checkpoint, load_fragments, load_molecules, make_splits, normalize, parse_smiles,
    seed_random, select_device, sha256, write_json,
)
from dct_model import (
    ConditionalTransformer, StructureBatchError, StructureObjective, checked_structure_terms,
    decode_samples, model_precision, nll, sample_ids, validate_precision,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pretrain", "finetune"))
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--valid-csv", type=Path)
    parser.add_argument("--test-csv", type=Path)
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--logp-column", default="logp")
    parser.add_argument("--logs-column", default="logs")
    parser.add_argument("--logp-source", required=True, help="Label provenance and convention")
    parser.add_argument("--logs-source", required=True, help="Label provenance and convention")
    parser.add_argument("--valid-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--init", type=Path, help="Pretrain best.pt required for fine-tuning")
    parser.add_argument("--resume", action="store_true", help="Resume this output directory's last.pt")
    parser.add_argument("--fragments", type=Path, help="fragment_id,smiles CSV for DCT fine-tuning")
    parser.add_argument("--a", type=float, help="Parameter a inside the printed DCT equation")
    parser.add_argument(
        "--structure-pairs", type=Path,
        help="Optional smiles,fragment_id CSV for replaying archived molecule–fragment pairs",
    )
    parser.add_argument("--epochs", type=positive_int, default=200)
    parser.add_argument("--checkpoint-every", type=positive_int, default=1,
                        help="Save at this epoch interval and after the final epoch")
    parser.add_argument("--log-every-steps", type=positive_int,
                        help="Report the first update and this interval within each epoch")
    parser.add_argument("--batch-size", type=positive_int, default=1024)
    parser.add_argument("--micro-batch-size", type=positive_int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=positive_int, default=120)
    parser.add_argument("--vocab-size", type=positive_int, default=1024)
    parser.add_argument("--min-frequency", type=positive_int, default=2)
    parser.add_argument("--width", type=positive_int, default=256)
    parser.add_argument("--heads", type=positive_int, default=8)
    parser.add_argument("--layers", type=positive_int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--activation-checkpointing", action="store_true",
                        help="Recompute Transformer layers during backward to save GPU memory")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if bool(args.valid_csv) != bool(args.test_csv):
        parser.error("provide both --valid-csv and --test-csv, or omit both")
    fractions = args.valid_fraction, args.test_fraction
    if not all(0 < value < 1 for value in fractions) or sum(fractions) >= 1:
        parser.error("validation and test fractions must be positive and sum to less than 1")
    if args.max_length < 3 or args.vocab_size < 260:
        parser.error("use --max-length >= 3 and --vocab-size >= 260")
    if args.width % args.heads or not 0 <= args.dropout < 1:
        parser.error("width must be divisible by heads and dropout must be in [0, 1)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not args.logp_source.strip() or not args.logs_source.strip():
        parser.error("label provenance must be nonempty")
    if args.stage == "pretrain":
        if args.init or args.fragments or args.a is not None or args.structure_pairs:
            parser.error("pretraining uses conditional NLL; DCT structure options apply to fine-tuning")
    elif args.init is None or args.fragments is None or args.a is None or not 0 <= args.a <= 1:
        parser.error("fine-tuning requires --init, --fragments and an explicit --a in [0, 1]")
    return args


def evaluate_nll(model, examples, normalizer, device, batch_size, precision="fp32"):
    model.eval()
    loss_sum, token_count, correct = 0.0, 0, 0
    with torch.no_grad():
        for ids, raw_properties in DataLoader(examples, batch_size=batch_size, collate_fn=collate):
            ids = ids.to(device)
            properties = normalize(raw_properties, normalizer, device)
            targets = ids[:, 1:]
            mask = targets.ne(PAD)
            with model_precision(precision):
                logits = model(ids[:, :-1], properties)
                loss_sum += torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), targets, ignore_index=PAD, reduction="sum"
                ).item()
            token_count += int(mask.sum())
            correct += int((logits.argmax(-1).eq(targets) & mask).sum())
    value = loss_sum / token_count
    return {
        "molecules": len(examples),
        "tokens": token_count,
        "nll": value,
        "perplexity": math.exp(value) if value < 700 else None,
        "token_accuracy": correct / token_count,
    }


def save_checkpoint(path, checkpoint):
    pending = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, pending)
    pending.replace(path)


def write_split(path, included, excluded):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "smiles", "logp", "logs", "tokens", "status"])
        for key in included:
            for mol, ids in included[key]:
                writer.writerow([key, mol.smiles, *mol.properties, len(ids), "included"])
            for mol, length in excluded[key]:
                writer.writerow([key, mol.smiles, *mol.properties, length, "over_max_length"])


def load_structure_pairs(path, fragments, train):
    if path is None:
        return {}
    pairs = {}
    for line, row in csv_rows(path, ("smiles", "fragment_id")):
        smiles = canonical_smiles(row["smiles"].strip())
        key = row["fragment_id"].strip()
        if smiles is None or key not in fragments:
            raise ValueError(f"{path}:{line}: invalid SMILES or undefined fragment_id {key!r}")
        if smiles in pairs and pairs[smiles] != key:
            raise ValueError(f"{path}:{line}: conflicting fragment IDs for {smiles}")
        pairs[smiles] = key
    training_smiles = {mol.smiles for mol, _ in train}
    missing = training_smiles - pairs.keys()
    if missing:
        raise ValueError(f"{path}: {len(missing)} training molecules lack a fragment (e.g. {min(missing)})")
    return {smiles: key for smiles, key in pairs.items() if smiles in training_smiles}


def collate_training(examples):
    ids, properties = collate(examples)
    return ids, properties, [mol.smiles for mol, _ in examples]


def batch_structure_terms(model, ids, train_smiles, properties, tokenizer, objective, pairs, a):
    if pairs:
        smiles = train_smiles
        molecules = [parse_smiles(smi) for smi in smiles]
        keys = [pairs[smi] for smi in smiles]
    else:
        ids = sample_ids(model, properties)
        decoded = decode_samples(tokenizer, ids)
        smiles = [smi for smi, _ in decoded]
        molecules = [parse_smiles(smi) if ended else None for smi, ended in decoded]
        keys = random.choices(objective.fragment_ids, k=len(ids))
    return checked_structure_terms(model, ids, smiles, molecules, keys, objective, a)


def make_optimizer(model, learning_rate, device):
    return Adam(model.parameters(), lr=learning_rate, fused=device.type == "cuda")


def run_epoch(model, optimizer, examples, tokenizer, normalizer, objective, pairs, args, device, epoch):
    model.train()
    seed_random(args.seed + epoch)
    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate_training)
    loss_total, token_total, structure_total, pair_count, steps = 0.0, 0, 0.0, 0, 0
    for ids, raw_props, smiles in loader:
        tokens = int(ids[:, 1:].ne(PAD).sum())
        properties = normalize(raw_props, normalizer, device)
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(ids), args.micro_batch_size):
            batch = slice(offset, offset + args.micro_batch_size)
            max_length = int(ids[batch].ne(PAD).sum(1).max())
            batch_ids = ids[batch, :max_length].to(device)
            with model_precision(args.precision):
                loss, _ = nll(model, batch_ids, properties[batch])
            (loss / tokens).backward()
            loss_total += loss.detach().item()
            if objective is not None:
                # Keep dropout off through backward, including checkpoint recomputation.
                model.eval()
                try:
                    with model_precision(args.precision):
                        terms = batch_structure_terms(
                            model, batch_ids, smiles[batch], properties[batch],
                            tokenizer, objective, pairs, args.a,
                        )
                    structure = terms.sum()
                    (structure / len(ids)).backward()
                    structure_total += structure.detach().item()
                    pair_count += len(terms)
                except StructureBatchError as error:
                    failures = [dict(item, row_in_batch=item["row"] + offset) for item in error.failures]
                    diagnostic = args.out / "formula_domain_error.json"
                    write_json(diagnostic, {
                        "epoch": epoch, "step_in_epoch": steps + 1, "batch_size_n": len(ids),
                        "a": args.a, "failed_pairs": failures,
                    })
                    raise ValueError(f"{error}; details: {diagnostic}") from error
                finally:
                    model.train()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        token_total += tokens
        steps += 1
        if args.log_every_steps and (steps == 1 or steps % args.log_every_steps == 0):
            print(f"epoch={epoch} update={steps}/{len(loader)} running_nll={loss_total / token_total:.5f}",
                  flush=True)
    return {
        "nll": loss_total / token_total,
        "structure_loss": structure_total / pair_count if pair_count else None,
        "structure_pairs": pair_count,
        "optimizer_steps": steps,
    }


def main(args):
    device = select_device(args.device)
    validate_precision(device, args.precision)
    seed_random(args.seed)
    previous = load_checkpoint(args.init) if args.init else None
    if previous and previous["stage"] != "pretrain":
        raise ValueError("Fine-tuning must initialize from a pretraining checkpoint")
    paths = {"train": args.train_csv, "valid": args.valid_csv, "test": args.test_csv}
    column_names = (args.smiles_column, args.logp_column, args.logs_column)
    sources = {"logp": args.logp_source, "logs": args.logs_source}
    if len(set(column_names)) != 3:
        raise ValueError("SMILES, LogP and LogS must use distinct CSV columns")
    previous_fit = set(previous["seen_smiles"]) if previous else set()
    raw, input_audit = {}, {}
    for key, path in paths.items():
        if path:
            raw[key], duplicates = load_molecules(path, column_names)
            input_audit[key] = {"file": str(path), "sha256": sha256(path), "duplicates": duplicates}
        else:
            raw[key] = None
    splits = make_splits(**raw, previous_fit=previous_fit, seed=args.seed,
                         valid_fraction=args.valid_fraction, test_fraction=args.test_fraction)
    if previous:
        tokenizer = Tokenizer.from_str(previous["tokenizer"])
        model_config = previous["model_config"]
    else:
        tokenizer = fit_tokenizer(splits["train"], args.vocab_size, args.min_frequency)
        model_config = {
            "vocab_size": tokenizer.get_vocab_size(), "max_length": args.max_length, "width": args.width,
            "heads": args.heads, "layers": args.layers, "dropout": args.dropout,
        }
    prepared, excluded = {}, {}
    for key, split in splits.items():
        prepared[key], excluded[key] = encode_split(split, tokenizer, model_config["max_length"])
        if not prepared[key]:
            raise ValueError(f"No {key} molecules fit the {model_config['max_length']}-token limit")
    normalizer = previous["normalizer"] if previous else fit_normalizer(prepared["train"])
    fragments = load_fragments(args.fragments)
    objective = StructureObjective(fragments, tokenizer, model_config["max_length"]) if fragments else None
    pairs = load_structure_pairs(args.structure_pairs, fragments, prepared["train"])
    config = {
        "stage": args.stage, "model": model_config, "input": input_audit,
        "input_columns": list(column_names), "label_sources": sources, "seed": args.seed,
        "validation_fraction": args.valid_fraction, "test_fraction": args.test_fraction,
        "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "micro_batch_size": args.micro_batch_size, "a": args.a,
        "training_objective": "nll + printed_dct_structure_loss" if objective else "nll",
        "structure_source": ("archived_pairs" if pairs else "sampling") if objective else None,
        "structure_pairs_sha256": sha256(args.structure_pairs) if args.structure_pairs else None,
        "vocab_size_requested": args.vocab_size, "min_frequency": args.min_frequency,
        "init_sha256": sha256(args.init) if args.init else None,
        "fragment_sha256": sha256(args.fragments) if args.fragments else None,
        "fragments": fragments, "normalizer": normalizer,
        "device": str(device), "precision": args.precision,
        "activation_checkpointing": args.activation_checkpointing,
        "adam_fused": device.type == "cuda",
        "torch": str(torch.__version__), "rdkit": rdBase.rdkitVersion,
        "tokenizers": tokenizers_version,
    }
    model = ConditionalTransformer(**model_config, activation_checkpointing=args.activation_checkpointing).to(device)
    optimizer = make_optimizer(model, args.learning_rate, device)
    if previous:
        model.load_state_dict(previous["model"])
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    history = []
    start_epoch, best_nll = 1, math.inf
    last_path = args.out / "last.pt"
    if args.resume:
        last = load_checkpoint(last_path)
        if config != last["config"]:
            raise ValueError("Resume configuration differs from last.pt; use the original inputs/options")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history = last["history"]
        start_epoch, best_nll = last["epoch"] + 1, last["best_valid_nll"]
        # Keep the checkpoint tokenizer as the source of truth for a resumed run.
        if tokenizer.to_str() != last["tokenizer"]:
            raise ValueError("Rebuilt tokenizer differs from checkpoint")
        del last
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise ValueError(f"Output directory is not empty: {args.out}")
        write_split(args.out / "splits.csv", prepared, excluded)
    audit = {
        "config": config, "requested_epochs": args.epochs, "checkpoint_every": args.checkpoint_every,
        "splits": {name: {"included": len(prepared[name]), "over_max_length": len(excluded[name])}
                   for name in splits},
    }
    write_json(args.out / "run.json", audit)
    trained_smiles = sorted(
        set(previous["trained_smiles"] if previous else ())
        | {mol.smiles for mol, _ in prepared["train"]}
    )
    seen_smiles = sorted(previous_fit | set(trained_smiles) | {mol.smiles for mol, _ in prepared["valid"]})
    for epoch in range(start_epoch, args.epochs + 1):
        train = run_epoch(model, optimizer, prepared["train"], tokenizer, normalizer,
                          objective, pairs, args, device, epoch)
        valid = evaluate_nll(model, prepared["valid"], normalizer, device, args.micro_batch_size, args.precision)
        if not math.isfinite(valid["nll"]):
            raise ValueError("Non-finite validation negative log-likelihood")
        entry = {"epoch": epoch, "train": train, "valid": valid}
        history.append(entry)
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            improved = valid["nll"] < best_nll
            best_nll = min(best_nll, valid["nll"])
            checkpoint = {
                "format_version": FORMAT_VERSION, "stage": args.stage, "config": config, "epoch": epoch,
                "tokenizer": tokenizer.to_str(), "model_config": model_config, "normalizer": normalizer,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                "best_valid_nll": best_nll, "trained_smiles": trained_smiles, "seen_smiles": seen_smiles,
            }
            if improved:
                save_checkpoint(args.out / "best.pt", {key: value for key, value in checkpoint.items()
                                                       if key != "optimizer"})
            save_checkpoint(last_path, checkpoint)
        write_json(args.out / "history.json", history)
        structure_status = f" structure_loss={train['structure_loss']:.5f}" if objective else ""
        print(f"epoch={epoch} train_nll={train['nll']:.5f} valid_nll={valid['nll']:.5f}{structure_status}",
              flush=True)
    if start_epoch > args.epochs:
        write_json(args.out / "history.json", history)
        print(f"Training already completed through epoch {start_epoch - 1}")


if __name__ == "__main__":
    try:
        main(get_args())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Training error: {error}") from error
