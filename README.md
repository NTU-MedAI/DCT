# DCT for molecular generation

DCT is the molecular generation module of **LM-PROTAC**. A conditional Transformer (C-Transformer) generates SMILES from target LogP and LogS values. During fine-tuning, a structure loss compares each candidate with a reference fragment (S-mol). At inference, you can also use this loss to rank candidates within each property condition.

This implementation follows the manuscript and Supplementary Table S3. The repository includes training, sampling, evaluation and formula tests. It omits datasets, checkpoints and the original experimental splits. The public-data example uses estimated property labels and training-derived fragments, so its results should be reported separately from the paper’s benchmarks.

[Setup](#setup) · [Structure loss](#structure-loss) · [Training](#training) · [Evaluation](#evaluation) · [A6000 configuration](#a6000-configuration)

## Setup

Run the commands from the **repository root**, where `DCT/train.py` is located. Use Python 3.11 in a virtual environment. For GPU training, install a CUDA-compatible build of [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280) in that environment before installing the remaining requirements.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r DCT/requirements.txt
PYTHONPATH=DCT python -m unittest discover -s DCT/tests -v
```

The three tests check the loss value, its derivative with respect to distance and rejection of inputs outside the logarithms’ domain. They require neither a GPU nor a dataset.

## Structure loss

For a candidate molecule $m_i$ and a reference fragment $f_i$, let $h$ be the C-Transformer embedding and $F$ the scaffold fingerprint. The implementation in [dct_model.py](dct_model.py) computes

$$
D_i = \lVert h(m_i) - h(f_i) \rVert_2, \qquad
S_i = \operatorname{Tanimoto}(F(m_i), F(f_i)), \qquad
q_i = D_i S_i.
$$

$$
\mathcal{L}_{\mathrm{structure}} =
-\frac{1}{n}\sum_{i=1}^{n}
\left[a\ln(q_i) + (1-a)\ln(1-q_i)\right].
$$

- **Embedding.** Both sequences use the same zero-valued standardized property input. The embedding is the final hidden state at the end-of-sequence (EOS) token. Distance is raw Euclidean distance.
- **Fingerprint.** RDKit computes a Morgan fingerprint (radius 2, 2,048 bits) on the Murcko scaffold. If the scaffold is empty, it uses the full molecule.
- **Reduction.** The denominator $n$ counts all pairs in the optimizer batch, including across micro-batches. Pass $a$ explicitly in $[0,1]$. The examples use `--a 0.3`.
- **Domain.** Every pair must satisfy $0 < q_i < 1$. The code evaluates the second logarithm with `log1p(-q)` and keeps the product unchanged. It neither clips values nor drops failing pairs.

Pretraining minimizes conditional negative log-likelihood (NLL) averaged over non-padding target tokens, including EOS. Fine-tuning minimizes $\mathcal{L}_{\mathrm{NLL}} + \mathcal{L}_{\mathrm{structure}}$. The structure term backpropagates through the embedding distance. Fingerprints and discrete sampling decisions are fixed for that calculation.

## Training

The examples use 20 epochs per stage, seed 42, Adam with a learning rate of `1e-4` and the default compact model. Omitting `--epochs` selects 200 epochs per stage. Use a new output directory for each run. For the larger model, see [A6000 configuration](#a6000-configuration) before pretraining.

### 1. Prepare the data

If you already have labeled CSV files, skip the conversion step and use your own paths and label sources in the training commands.

| Input | Required CSV columns | Notes |
| --- | --- | --- |
| Labeled molecules | `smiles,logp,logs` | Use consistent property definitions and units across both stages and evaluation. |
| Reference fragments | `fragment_id,smiles` | Each ID must be unique. |
| Fixed pairs | `smiles,fragment_id` | Provide one fragment ID for each eligible training molecule. |
| Sampling conditions | `condition_id,logp,logs,n_samples` | Use unique condition IDs. Add `fragment_id` for structure scoring. |
| Evaluation reference | `smiles` | Used for descriptor distributions and optional FCD. |

For the public-data example, save the two source CSVs under `data/raw/` using the filenames below. The converter checks the snapshot sizes before processing.

| Source | Local filename | Expected input |
| --- | --- | --- |
| [Chemical VAE ZINC250K](https://github.com/the-matter-lab/chemical_vae/blob/main/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv) | `zinc.csv` | 249,455 rows with a `smiles` column |
| [DeepChem PROTAC-DB 2.0 snapshot](https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/protac_10_06_24.csv) | `protac.csv` | 5,388 rows with 3,270 distinct `Compound ID` values and a `Smiles` column |

```bash
python DCT/prepare_public_data.py \
  --zinc data/raw/zinc.csv --protac data/raw/protac.csv \
  --out data/full --workers 4
```

[prepare_public_data.py](prepare_public_data.py) writes `zinc250k.csv`, `protacdb2.csv` and `source_manifest.json`. Both datasets use RDKit Crippen LogP and an estimate of aqueous LogS in log₁₀(mol/L) based on [Delaney ESOL](https://doi.org/10.1021/ci034243x). The manifest records source hashes, filtering counts and label definitions.

### 2. Pretrain on ZINC250K

```bash
python DCT/train.py --stage pretrain \
  --train-csv data/full/zinc250k.csv \
  --logp-source 'RDKit Crippen MolLogP' \
  --logs-source 'Delaney ESOL with RDKit descriptors, log10 mol/L, estimated' \
  --epochs 20 --seed 42 --device auto \
  --out runs/zinc
```

[train.py](train.py) fits the byte-level BPE tokenizer and property standardization statistics on training data. The model projects standardized LogP and LogS into a single prefix position. The 120-token SMILES limit includes BOS and EOS and excludes the prefix.

By default, [dct_data.py](dct_data.py) deduplicates canonical isomeric SMILES and holds out 10% each for validation and testing. During fine-tuning, structures seen in pretraining or its validation set are eligible only for the training split. To supply fixed splits, pass both `--valid-csv` and `--test-csv`. The loader rejects conflicting labels and overlapping splits. Check `splits.csv` for sequences marked `over_max_length`.

### 3. Check molecule–fragment pairs

If you have curated S-mol fragments, fixed pairs and three labeled splits, use those files directly in step 4. Otherwise, the following command constructs a BRICS fragment library from eligible **training molecules only** and checks each pair against the pretrained model.

```bash
python DCT/prepare_finetune_pairs.py \
  --data data/full/protacdb2.csv --checkpoint runs/zinc/last.pt \
  --out data/pairs --a 0.3 --seed 42 --device auto
```

[prepare_finetune_pairs.py](prepare_finetune_pairs.py) favors pairs with $0.05 \leq q_i \leq 0.65$ and selects the product closest to $a$ within that range. If none qualify, it searches the full open interval $(0,1)$. This preference applies only to pair selection.

> **Check `data/pairs/pair_preflight.json` before starting fine-tuning.** If `unmatched_train` is positive, the script writes `unmatched.csv` and stops before producing the final fragment and pair files. Review the fragment library and unmatched structures before retrying in a new directory.
>
> In the 20-epoch A6000 pretraining run, 473 BRICS fragments covered 2,533 of 2,616 eligible PROTAC training molecules. The remaining 83 failed this check. Full-data fine-tuning did not start in that run.

### 4. Fine-tune on PROTAC-DB 2.0

Run this command after a successful preflight. Use the same initial checkpoint, precision and $a$ as in step 3. Fine-tuning inherits the architecture, tokenizer, weights and property statistics and starts a fresh Adam optimizer.

```bash
python DCT/train.py --stage finetune \
  --init runs/zinc/last.pt \
  --train-csv data/pairs/protac-train.csv \
  --valid-csv data/pairs/protac-valid.csv \
  --test-csv data/pairs/protac-test.csv \
  --fragments data/pairs/fragments.csv \
  --structure-pairs data/pairs/structure-pairs.csv --a 0.3 \
  --logp-source 'RDKit Crippen MolLogP' \
  --logs-source 'Delaney ESOL with RDKit descriptors, log10 mol/L, estimated' \
  --epochs 20 --seed 42 --device auto \
  --out runs/protac
```

With `--structure-pairs`, the structure term uses the training molecules and their assigned fragments. Omitting this option switches to model-generated SMILES and uniformly sampled reference fragments.

Embeddings change during training, so a valid initial pair can later leave the domain. An invalid or unfinished sample or an out-of-domain pair stops training before that optimizer update. Inspect `formula_domain_error.json` for the affected batch, fragment IDs and available scores.

### Checkpoints and resuming

| Output | Contents |
| --- | --- |
| `best.pt` | Model with the lowest validation NLL among saved epochs, plus tokenizer and evaluation metadata |
| `last.pt` | Latest saved model and Adam state for resuming |
| `run.json` | Configuration, input hashes, software versions and split counts |
| `history.json` | Per-epoch training and validation metrics, including structure loss during fine-tuning |
| `splits.csv` | Split assignment, labels, token counts and inclusion status |

To resume, repeat the original training command with `--resume` and set `--epochs` to the **total** target epoch count. Keep the original inputs and configuration. Checkpoints are saved every epoch by default. `--checkpoint-every` changes the interval, and the final epoch is always saved.

## Evaluation

### Held-out likelihood

This example works immediately after pretraining. To evaluate a completed fine-tuning run, replace `runs/zinc` with `runs/protac` throughout the command.

```bash
python DCT/test.py heldout \
  --checkpoint runs/zinc/best.pt --split-manifest runs/zinc/splits.csv \
  --out runs/zinc/heldout.json --device auto
```

The report includes token NLL, perplexity, token accuracy and excluded sequences. For a separate labeled test CSV, replace `--split-manifest` with `--data`. The evaluator rejects overlap with the checkpoint’s training and validation history.

### Property-conditioned sampling

Either stage can generate samples. This example requests 100 attempts using a pretrained model.

```bash
python DCT/test.py generate --checkpoint runs/zinc/best.pt \
  --logp 2.0 --logs -3.0 --samples 100 --seed 42 \
  --out runs/zinc/generated.csv --device auto
```

The CSV preserves every attempt, including duplicates, invalid SMILES and sequences without EOS. The `requested_logs` column records the target value. The script computes RDKit LogP for valid molecules and does not predict their LogS. Sampling settings and file hashes are saved in `generated.csv.json`.

### Optional fragment scoring and ranking

After fine-tuning, use a conditions CSV to score samples against specific fragments. For example, save the following as `data/conditions.csv`, replacing `fragment_01` with a real ID from `data/pairs/fragments.csv`.

```csv
condition_id,logp,logs,n_samples,fragment_id
condition_1,2.0,-3.0,100,fragment_01
condition_2,3.0,-4.0,100,fragment_01
```

```bash
python DCT/test.py generate --checkpoint runs/protac/best.pt \
  --conditions data/conditions.csv --seed 42 \
  --out runs/protac/generated.csv --ranked-out runs/protac/ranked.csv \
  --device auto
```

The fragment ID selects the reference for **post-generation scoring**. It does not constrain the sampled token sequence. Every condition needs a fragment ID when using `--ranked-out`. The ranked CSV includes only rows with `formula_status=ok`, ordered by increasing structure loss within each condition. The full CSV retains the distance, similarity, product and scoring status where available.

### Generation metrics

Evaluate the full attempts CSV to preserve the validity denominator.

```bash
python DCT/test.py metrics --checkpoint runs/protac/best.pt \
  --generated runs/protac/generated.csv \
  --reference data/pairs/protac-test.csv --reference-kind test \
  --out runs/protac/metrics.json --device auto
```

| Metric | Calculation |
| --- | --- |
| Validity | Valid, EOS-terminated samples divided by all attempts |
| Uniqueness | Distinct valid canonical SMILES divided by valid samples |
| Novelty | Fraction of distinct valid molecules absent from all training sets recorded in the checkpoint |
| Descriptor similarity | Mean of $\exp(-\mathrm{KL})$ across seven descriptors, with KL computed from reference to generated distributions |
| Fréchet ChemNet Distance (optional) | Add `--fcd` to report the raw distance when each set has at least two valid molecules |

Use `--reference-kind test` for an independent reference, or `--reference-kind distribution` to compare with a dataset that may overlap training. For external outputs, `--train-csv` can replace `--checkpoint` as the novelty reference. See [test.py](test.py) for the descriptor definitions and histogram settings.

## A6000 configuration

The compact model is the default. For the larger run, add the corresponding options to the commands above.

| Setting | Default | RTX A6000 example |
| --- | ---: | ---: |
| Transformer layers | 4 | 26 |
| Hidden width | 256 | 3,072 |
| Attention heads | 8 | 24 |
| Target BPE vocabulary | 1,024 | 1,024 |
| Optimizer batch size | 1,024 | 1,024 |
| Micro-batch size | 128 | 4 |
| Forward precision | FP32 | BF16 |

- **Pretraining** — Add `--width 3072 --heads 24 --layers 26 --micro-batch-size 4 --precision bf16 --activation-checkpointing`.
- **Pair preparation** — Add `--precision bf16`.
- **Fine-tuning** — Add `--micro-batch-size 4 --precision bf16 --activation-checkpointing`. The checkpoint supplies the architecture.

Use `--device cuda:0` in place of `--device auto` on the selected GPU. The large model has 2,952,118,272 trainable parameters at a vocabulary size of 1,024. A synthetic profile measured 44.75 GiB peak allocated memory and 44.90 GiB peak reserved memory. Actual usage depends on sequence lengths and the runtime. Allow about 44 GiB per stage for both checkpoints, plus temporary space during saves.

```bash
python DCT/profile_gpu.py --device cuda:0 \
  --width 3072 --heads 24 --layers 26 --micro-batch-size 4 \
  --steps 6 --accumulate 2 --precision bf16 \
  --activation-checkpointing --min-free-gib 46
```

## Acknowledgments

The conditional generation workflow draws on [Wang et al., MCMG](https://github.com/jkwang93/MCMG). The structure loss follows the LM-PROTAC manuscript. The [PROTAC-DB 2.0 publication](https://doi.org/10.1093/nar/gkac946) describes the source database.
