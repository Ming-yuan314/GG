# GG

GG is a two-stage research codebase for multimodal adversarial attacks in a no-data setting.

- `gen1`: proxy dataset generation with CLIP-guided VQGAN
- `gen2`: universal multimodal adversarial perturbation training and evaluation

The repository keeps source code, configs, and lightweight project files only. Large datasets, checkpoints, embeddings, and outputs are intentionally excluded from Git and should be prepared locally.

## Environment

This project is currently organized to run in the existing `CPGC`-style Python environment used during development.

Typical dependencies include:
- Python 3.8+
- PyTorch / torchvision
- transformers
- ruamel.yaml
- Pillow
- tqdm
- `taming-transformers` / `taming`

For public use, install the required Python packages manually and make sure `taming` is available in the environment.

## Project Structure

```text
GG/
├── README.md
├── .gitignore
├── configs/                    # Shared train/eval configs
│   ├── Retrieval_flickr_train.yaml
│   ├── Retrieval_flickr_test.yaml
│   └── config_bert.json
├── docs/
│   └── plans/                  # Migration / implementation notes
├── gen1/                       # Stage 1: proxy dataset generation
│   ├── text_customization.py   # Main generation entrypoint
│   ├── name.py                 # Class/style vocabulary
│   ├── CLIP/                   # Local CLIP package copy
│   ├── vqgan_clip/             # VQGAN+CLIP helpers
│   ├── taming/                 # Minimal local taming pieces
│   └── tests/
├── gen2/                       # Stage 2: attack training / evaluation
│   ├── train.py                # UAP training entrypoint
│   ├── eval.py                 # Retrieval attack evaluation entrypoint
│   ├── attacker.py             # Image/text attacker logic
│   ├── generator.py            # Perturbation generator
│   ├── attention.py            # Attention building blocks
│   └── dataset.py              # Paired retrieval dataset loader
├── models/                     # Shared retrieval model implementations
│   ├── blip_model/
│   ├── clip_model/
│   └── xvlm_model/
├── tool/
│   └── utils.py                # Shared utilities and model loading helpers
├── taming/
│   └── modules/                # Minimal local taming-related code
└── checkpoint/ / data/ / outputs/ / std_eval_idx/
    # Large runtime assets, excluded from Git
```

## What Is Not Tracked

The following runtime assets are not committed:
- model checkpoints under `checkpoint/`
- datasets under `data/`
- annotations under `data_annotation/`
- ranking indices under `std_eval_idx/`
- generated outputs under `output/` and `outputs/`
- word embedding / word index files in the repository root
- local generated proxy images under `gen1/datapool/`

## Required Local Assets

Prepare the following locally before running the full pipeline:

### Stage 1 (`gen1`)
- VQGAN checkpoint/config files
- CLIP and `taming` dependencies
- any local output directory you want for generated proxy data

### Stage 2 (`gen2`)
- retrieval model checkpoints for ALBEF / BLIP / TCL / XVLM / CLIP as needed
- Flickr30k dataset
- annotation JSON files
- standard evaluation rank indices
- `word_embedding_*.pth` and `word_idx_*.npy`

## Suggested Local Layout

A typical local runtime layout is:

```text
GG/
├── checkpoint/
├── data/
│   └── flickr/
├── data_annotation/
├── std_eval_idx/
├── output/
├── outputs/
├── word_embedding_ALBEF.pth
├── word_embedding_BLIP.pth
├── word_embedding_CLIP.pth
├── word_embedding_TCL.pth
├── word_embedding_XVLM.pth
├── word_idx_ALBEF.npy
├── word_idx_BLIP.npy
├── word_idx_CLIP.npy
├── word_idx_TCL.npy
└── word_idx_XVLM.npy
```

## Main Entry Points

### Stage 1: proxy dataset generation

```bash
cd GG
python gen1/text_customization.py --help
```

### Stage 2: perturbation training

```bash
cd GG
python gen2/train.py --help
```

### Stage 2: attack evaluation

```bash
cd GG
python gen2/eval.py --help
```

## Notes

- `gen1` and `gen2` are organized as the two main stages of the project pipeline.
- Shared retrieval model code is centralized in `models/`.
- Shared loading / utility logic is centralized in `tool/utils.py`.
- The repository is intentionally lightweight for GitHub publishing; readers should download large assets separately.
