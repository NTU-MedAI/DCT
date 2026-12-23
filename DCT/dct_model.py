"""Property-conditioned SMILES language model and the paper’s structure loss."""

import math
from contextlib import nullcontext

import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from dct_data import BOS, EOS, PAD, UNK, encode, parse_smiles


class ConditionalTransformer(nn.Module):
    def __init__(self, vocab_size, max_length, width, heads, layers, dropout, activation_checkpointing=False):
        super().__init__()
        self.max_length = max_length
        self.activation_checkpointing = activation_checkpointing
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.position_embedding = nn.Embedding(max_length + 1, width)
        self.property_prefix = nn.Linear(2, width)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=4 * width, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.output = nn.Linear(width, vocab_size, bias=False)
        self.register_buffer(
            "causal_mask",
            torch.ones(max_length + 1, max_length + 1, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def encode(self, ids, properties):
        tokens = self.token_embedding(ids)
        x = torch.cat([self.property_prefix(properties).unsqueeze(1), tokens], dim=1)
        length = x.shape[1]
        x = x + self.position_embedding.weight[:length]
        # Padding is on the right, so causal attention prevents it influencing real tokens.
        mask = self.causal_mask[:length, :length]
        if self.activation_checkpointing and torch.is_grad_enabled():
            for layer in self.blocks.layers:
                x = checkpoint(layer, x, src_mask=mask, is_causal=True, use_reentrant=False)
            x = self.blocks.norm(x)
        else:
            x = self.blocks(x, mask=mask, is_causal=True)
        return x[:, 1:]

    def forward(self, ids, properties):
        return self.output(self.encode(ids, properties))

    def molecule_embedding(self, ids):
        positions = ids.ne(PAD).sum(1) - 1
        # Evaluate candidate and fragment under the same neutral property prefix.
        neutral = self.position_embedding.weight.new_zeros((len(ids), 2))
        return self.encode(ids, neutral)[torch.arange(len(ids), device=ids.device), positions]

    def paired_embeddings(self, candidates, fragments):
        length = max(candidates.shape[1], fragments.shape[1])
        # A shared forward avoids two independent gradients for the same weights.
        candidates = F.pad(candidates, (0, length - candidates.shape[1]), value=PAD)
        fragments = F.pad(fragments, (0, length - fragments.shape[1]), value=PAD)
        return self.molecule_embedding(torch.cat((candidates, fragments))).chunk(2)


def validate_precision(device, precision):
    if precision == "bf16":
        if device.type != "cuda":
            raise ValueError("--precision bf16 requires CUDA")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("CUDA device does not support native BF16")


def model_precision(precision):
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


def nll(model, ids, properties):
    logits = model(ids[:, :-1], properties)
    targets = ids[:, 1:]
    loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=PAD, reduction="sum")
    return loss, targets.ne(PAD).sum()


def sampling_logits(logits, temperature=1.0):
    logits = logits.float() / temperature
    logits[..., [PAD, BOS, UNK]] = -torch.inf
    return logits


@torch.no_grad()
def sample_ids(model, properties, temperature=1.0, top_k=0):
    ids = torch.full((len(properties), 1), BOS, device=properties.device, dtype=torch.long)
    ended = torch.zeros(len(properties), device=properties.device, dtype=torch.bool)
    for _ in range(model.max_length - 1):
        logits = sampling_logits(model(ids, properties)[:, -1, :], temperature)
        if top_k:
            values, indices = logits.topk(min(top_k, logits.shape[-1] - 3))
            choices = torch.multinomial(values.softmax(dim=-1), 1)
            next_token = indices.gather(1, choices).squeeze(1)
        else:
            next_token = torch.multinomial(logits.softmax(dim=-1), 1).squeeze(1)
        next_token = next_token.masked_fill(ended, PAD)
        ids = torch.cat((ids, next_token.unsqueeze(1)), dim=1)
        ended |= next_token.eq(EOS)
        if bool(ended.all()):
            break
    return ids


def decode_samples(tokenizer, ids):
    return [
        (tokenizer.decode([t for t in seq if t not in (PAD, BOS, EOS)]), EOS in seq)
        for seq in ids.tolist()
    ]


class StructureObjective:
    """Raw embedding distance and skeleton Tanimoto for DCT."""

    def __init__(self, fragments, tokenizer, max_length):
        self.fragment_ids = list(fragments)
        self.token_ids = {}
        self.fingerprints = {}
        self.fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        for key, smiles in fragments.items():
            ids = encode(tokenizer, smiles)
            if len(ids) > max_length:
                raise ValueError(f"Fragment {key} needs {len(ids)} tokens (limit {max_length})")
            self.token_ids[key] = torch.tensor(ids, dtype=torch.long)
            self.fingerprints[key] = self.scaffold_fingerprint(parse_smiles(smiles))

    def scaffold_fingerprint(self, mol):
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return self.fingerprint.GetFingerprint(scaffold if scaffold.GetNumAtoms() else mol)

    def components(self, model, ids, molecules, fragment_ids):
        query = pad_sequence(
            [self.token_ids[key] for key in fragment_ids], batch_first=True, padding_value=PAD,
        ).to(ids.device)
        molecule_vec, fragment_vec = model.paired_embeddings(ids, query)
        # Keep the raw Euclidean distance in FP32 when model forward uses BF16.
        if molecule_vec.dtype == torch.bfloat16:
            molecule_vec, fragment_vec = molecule_vec.float(), fragment_vec.float()
        distances = torch.linalg.vector_norm(molecule_vec - fragment_vec, dim=1)
        similarities = distances.new_tensor([
            DataStructs.TanimotoSimilarity(self.scaffold_fingerprint(mol), self.fingerprints[key])
            for mol, key in zip(molecules, fragment_ids)
        ])
        return distances, similarities


def formula_domain(product):
    return torch.isfinite(product) & product.gt(0) & product.lt(1)


def paper_structure_terms(distances, similarities, a):
    """Return the negative log terms, one value per pair before batch averaging."""
    if not math.isfinite(a) or not 0 <= a <= 1:
        raise ValueError("DCT parameter a must be in [0, 1]")
    if distances.ndim != 1 or distances.shape != similarities.shape or not distances.numel():
        raise ValueError("Expected a nonempty vector of distances and matching similarities")
    if not bool((distances.ge(0) & similarities.ge(0) & similarities.le(1)).all()):
        raise ValueError("Expected nonnegative Euclidean distances and Tanimoto similarities in [0, 1]")
    product = distances * similarities
    if not bool(formula_domain(product).all()):
        raise ValueError("The printed DCT equation requires 0 < D*S < 1 for every pair")
    return -(a * torch.log(product) + (1 - a) * torch.log1p(-product))


class StructureBatchError(ValueError):
    def __init__(self, failures):
        self.failures = failures
        first = failures[0]
        super().__init__(
            f"DCT structure loss is undefined for {len(failures)} pair(s) "
            f"in the checked micro-batch; first: {first['reason']} "
            f"(fragment {first['fragment_id']!r}, D*S={first.get('ds')})"
        )


def checked_structure_terms(model, ids, smiles, molecules, fragment_ids, objective, a):
    failures = [
        {"row": index, "smiles": smi, "fragment_id": key, "reason": "invalid or unfinished SMILES"}
        for index, (smi, mol, key) in enumerate(zip(smiles, molecules, fragment_ids), start=1)
        if mol is None
    ]
    if failures:
        raise StructureBatchError(failures)

    distances, similarities = objective.components(model, ids, molecules, fragment_ids)
    product = distances * similarities
    undefined = (~formula_domain(product)).nonzero(as_tuple=True)[0].tolist()
    if undefined:
        def finite_value(tensor, index):
            value = float(tensor[index].detach())
            return value if math.isfinite(value) else str(value)

        raise StructureBatchError([
            {
                "row": index + 1, "smiles": smiles[index], "fragment_id": fragment_ids[index],
                "distance": finite_value(distances, index), "similarity": finite_value(similarities, index),
                "ds": finite_value(product, index), "reason": "expected 0 < D*S < 1",
            }
            for index in undefined
        ])
    return paper_structure_terms(distances, similarities, a)
