"""CSV loading, canonical splits, and the training-only SMILES tokenizer."""

import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from rdkit import Chem, rdBase
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn.utils.rnn import pad_sequence

PAD, BOS, EOS, UNK = range(4)
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
FORMAT_VERSION = 1
PROPERTY_NAMES = ("logp", "logs")
SPLIT_NAMES = ("train", "valid", "test")


@dataclass(frozen=True)
class Molecule:
    smiles: str
    logp: float
    logs: float

    @property
    def properties(self):
        return self.logp, self.logs


def parse_smiles(smiles):
    if not smiles or not smiles.isascii() or not smiles.isprintable() or any(c.isspace() for c in smiles):
        return None
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles, params)
    return mol if mol is not None and mol.GetNumAtoms() else None


def canonical_smiles(smiles):
    mol = parse_smiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=True)


def csv_rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError(f"{path}: duplicate CSV headers")
        missing = set(required) - set(headers)
        if missing:
            raise ValueError(f"{path}: missing CSV columns {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(row[column] is None for column in required):
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV record")
            yield reader.line_num, row


def finite_float(value, where):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: expected a numeric value, got {value!r}") from None
    if not math.isfinite(number) or abs(number) > 1e6:
        raise ValueError(f"{where}: expected a finite property within ±1e6, got {value!r}")
    return number


def load_molecules(path, columns, split=None):
    smiles_col, logp_col, logs_col = columns
    by_smiles = {}
    duplicates = 0
    required = (*columns, "split") if split else columns
    for line, row in csv_rows(path, required):
        if split and row["split"] != split:
            continue
        smiles = canonical_smiles(row[smiles_col].strip())
        if smiles is None:
            raise ValueError(f"{path}:{line}: invalid SMILES in {smiles_col}")
        props = [finite_float(row[col], f"{path}:{line} {col}") for col in columns[1:]]
        molecule = Molecule(smiles, *props)
        if smiles in by_smiles:
            if by_smiles[smiles] != molecule:
                raise ValueError(f"{path}:{line}: conflicting labels for canonical SMILES {smiles}")
            duplicates += 1
        by_smiles[smiles] = molecule
    if not by_smiles:
        raise ValueError(f"{path}: no molecules")
    return sorted(by_smiles.values(), key=lambda mol: mol.smiles), duplicates


def load_fragments(path):
    if path is None:
        return {}
    fragments = {}
    for line, row in csv_rows(path, ("fragment_id", "smiles")):
        key = row["fragment_id"].strip()
        smiles = canonical_smiles(row["smiles"].strip())
        if not key or key in fragments or smiles is None:
            raise ValueError(f"{path}:{line}: expected a unique fragment ID and valid SMILES")
        fragments[key] = smiles
    if not fragments:
        raise ValueError(f"{path}: no fragments")
    return fragments


def ensure_disjoint(splits, previous_fit):
    seen = set()
    for name, molecules in splits.items():
        keys = {mol.smiles for mol in molecules}
        overlap = keys & seen
        if name != "train":
            overlap |= keys & previous_fit
        if overlap:
            example = min(overlap)
            raise ValueError(f"{name} overlaps fitted or same-stage data: {len(overlap)} (e.g. {example})")
        seen.update(keys)


def make_splits(train, valid, test, previous_fit, seed, valid_fraction, test_fraction):
    if valid is not None and test is not None:
        splits = dict(zip(SPLIT_NAMES, (train, valid, test)))
    else:
        holdout_pool = [mol for mol in train if mol.smiles not in previous_fit]
        shared = [mol for mol in train if mol.smiles in previous_fit]
        random.Random(seed).shuffle(holdout_pool)
        n_valid = max(1, round(len(holdout_pool) * valid_fraction))
        n_test = max(1, round(len(holdout_pool) * test_fraction))
        split_at = n_valid + n_test
        splits = {
            "train": shared + holdout_pool[split_at:],
            "valid": holdout_pool[:n_valid],
            "test": holdout_pool[n_valid:split_at],
        }
    if any(not split for split in splits.values()):
        raise ValueError("Need nonempty train, validation and test sets after canonical deduplication")
    ensure_disjoint(splits, previous_fit)
    return splits


def fit_tokenizer(train, vocab_size, min_frequency):
    tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        (mol.smiles for mol in train),
        trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
        length=len(train),
    )
    return tokenizer


def encode(tokenizer, smiles):
    ids = tokenizer.encode(smiles, add_special_tokens=False).ids
    if any(i < len(SPECIAL) for i in ids):
        raise ValueError(f"SMILES contains a reserved or unknown token: {smiles}")
    return [BOS, *ids, EOS]


def encode_split(molecules, tokenizer, max_length):
    kept, rejected = [], []
    for mol in molecules:
        ids = encode(tokenizer, mol.smiles)
        if len(ids) <= max_length:
            kept.append((mol, torch.tensor(ids, dtype=torch.long)))
        else:
            rejected.append((mol, len(ids)))
    return kept, rejected


def fit_normalizer(train):
    props = torch.tensor([mol.properties for mol, _ in train], dtype=torch.float64)
    mean = props.mean(0)
    std = props.std(0, unbiased=False)
    std[std < 1e-8] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist()}


def normalize(properties, normalizer, device):
    props = torch.as_tensor(properties, dtype=torch.float32, device=device)
    mean = props.new_tensor(normalizer["mean"])
    return (props - mean) / props.new_tensor(normalizer["std"])


def collate(samples):
    molecules, ids = zip(*samples)
    return (
        pad_sequence(ids, batch_first=True, padding_value=PAD),
        torch.tensor([mol.properties for mol in molecules], dtype=torch.float32),
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: incompatible DCT checkpoint format")
    return state


def select_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use auto, cpu or cuda[:index]")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return device


def seed_random(seed):
    random.seed(seed)
    torch.manual_seed(seed)
