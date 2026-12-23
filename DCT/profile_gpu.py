"""Measure CUDA memory with full-length synthetic DCT training steps."""

import argparse
import json
import time

import torch

from dct_data import BOS, EOS, select_device
from dct_model import ConditionalTransformer, model_precision, nll, paper_structure_terms, validate_precision
from train import make_optimizer, positive_int

GIB = 1024**3


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=positive_int, required=True)
    parser.add_argument("--heads", type=positive_int, required=True)
    parser.add_argument("--layers", type=positive_int, required=True)
    parser.add_argument("--vocab-size", type=positive_int, default=1024)
    parser.add_argument("--max-length", type=positive_int, default=120)
    parser.add_argument("--micro-batch-size", type=positive_int, default=2)
    parser.add_argument("--steps", type=positive_int, default=2)
    parser.add_argument("--accumulate", type=positive_int, default=2,
                        help="Number of gradient-accumulation micro-batches per optimizer step")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--min-free-gib", type=float, default=0)
    args = parser.parse_args()
    if args.width % args.heads or args.max_length < 3 or args.vocab_size < 5:
        parser.error("width must be divisible by heads; max length must be at least 3 and vocabulary at least 5")
    if not 0 <= args.dropout < 1 or not args.min_free_gib >= 0:
        parser.error("dropout must be in [0, 1) and minimum free memory must be nonnegative")
    return args


def main(args):
    device = select_device(args.device)
    if device.type != "cuda":
        raise ValueError("Select one CUDA device")
    validate_precision(device, args.precision)
    torch.manual_seed(42)
    free_before, total = torch.cuda.mem_get_info(device)
    if free_before / GIB < args.min_free_gib:
        raise ValueError(f"Only {free_before / GIB:.2f} GiB free at start; required {args.min_free_gib:g} GiB")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    model = ConditionalTransformer(
        args.vocab_size, args.max_length, args.width, args.heads, args.layers,
        args.dropout, activation_checkpointing=args.activation_checkpointing,
    ).to(device)
    optimizer = make_optimizer(model, 1e-4, device)
    shape = (args.micro_batch_size, args.max_length)
    candidate = torch.randint(4, args.vocab_size, shape, device=device)
    fragment = torch.randint(4, args.vocab_size, shape, device=device)
    for ids in (candidate, fragment):
        ids[:, 0], ids[:, -1] = BOS, EOS
    properties = torch.zeros((args.micro_batch_size, 2), device=device)

    short_length = max(3, (args.max_length * 3) // 4)
    shorter = candidate[:, :short_length].clone()
    shorter[:, -1] = EOS
    batches = [candidate if index % 2 == 0 else shorter for index in range(args.accumulate)]
    token_count = sum(ids.numel() - len(ids) for ids in batches)
    pair_count = args.micro_batch_size * args.accumulate

    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        for ids in batches:
            model.train()
            with model_precision(args.precision):
                likelihood, _ = nll(model, ids, properties)
            (likelihood / token_count).backward()

            model.eval()
            with torch.no_grad(), model_precision(args.precision):
                # One inference pass covers the longest sampling forward shape.
                model(ids[:, :-1], properties)
            with model_precision(args.precision):
                candidate_vec, fragment_vec = model.paired_embeddings(ids, fragment)
                distance = torch.linalg.vector_norm(candidate_vec.float() - fragment_vec.float(), dim=1)
                # Only the memory probe uses synthetic similarities, not molecular training.
                similarity = torch.full_like(distance, 0.001)
                structure = paper_structure_terms(distance, similarity, a=0.3).sum()
            (structure / pair_count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize(device)

    free_after, _ = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    max_reserved = torch.cuda.max_memory_reserved(device)
    outside_pool = max(total - free_after - reserved, 0)
    report = {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "parameters": sum(p.numel() for p in model.parameters()),
        "width": args.width, "heads": args.heads, "layers": args.layers,
        "max_length": args.max_length, "vocab_size": args.vocab_size,
        "precision": args.precision, "activation_checkpointing": args.activation_checkpointing,
        "micro_batch_size": args.micro_batch_size, "optimizer_steps": args.steps,
        "accumulation_micro_batches": args.accumulate,
        "total_gib": total / GIB, "free_before_gib": free_before / GIB,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "peak_reserved_gib": max_reserved / GIB,
        "estimated_free_at_peak_gib": (total - outside_pool - max_reserved) / GIB,
        "seconds_including_model_init": time.monotonic() - started,
    }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main(get_args())
    except (OSError, ValueError, torch.cuda.OutOfMemoryError) as error:
        raise SystemExit(f"DCT GPU profile error: {error}") from error
