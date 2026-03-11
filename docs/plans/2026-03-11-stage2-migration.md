# Stage 2 Migration Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Move the stage-2 training and evaluation pipeline from `CPGC` into `GG/gen2` so `train.py` and `eval_bak.py` run from `GG` in the current `CPGC` environment.

**Architecture:** Keep stage-2 entrypoints and stage-2-specific helpers in `GG/gen2`, reuse shared model code from `GG/models` and shared helpers from `GG/tool/utils.py`, and relocate required runtime assets under `GG` with stable relative paths. Avoid migrating the proxy dataset `my_dataset`, but migrate the real Flickr30k dataset and all checkpoints/config/index assets needed by stage 2.

**Tech Stack:** Python, PyTorch, ruamel.yaml, torchvision, transformers, local model packages in `GG/models`

---

### Task 1: Inventory stage-2 dependencies

**Files:**
- Inspect: `CPGC/train.py`
- Inspect: `CPGC/eval_bak.py`
- Inspect: `CPGC/attacker.py`
- Inspect: `CPGC/attention.py`
- Inspect: `CPGC/dataset.py`
- Inspect: `CPGC/generator.py`
- Inspect: `CPGC/utils.py`

**Step 1: Verify current `GG` resource gaps**
Run: `find /mnt/data/wzh/GG/checkpoint -maxdepth 2 -type f | sort`
Expected: missing `TCL` and stage-2 BLIP finetune checkpoint names.

**Step 2: Verify current runtime paths**
Run: `sed -n '1,120p' /mnt/data/wzh/CPGC/configs/Retrieval_flickr_train.yaml`
Expected: paths still point at `CPGC`.

### Task 2: Copy stage-2 code into `GG/gen2`

**Files:**
- Create: `GG/gen2/train.py`
- Create: `GG/gen2/eval_bak.py`
- Create: `GG/gen2/attacker.py`
- Create: `GG/gen2/attention.py`
- Create: `GG/gen2/dataset.py`
- Create: `GG/gen2/generator.py`

**Step 1: Copy the source files from `CPGC`**
Run: `cp -a CPGC/{train.py,eval_bak.py,attacker.py,attention.py,dataset.py,generator.py} GG/gen2/`
Expected: files appear under `GG/gen2`.

**Step 2: Repoint imports to shared `GG` helpers**
Change `utils` imports to `tool.utils` and add minimal `sys.path` setup so `GG/models` and `GG/tool` are importable when launching from `GG`.

### Task 3: Migrate required runtime assets

**Files:**
- Create/Copy: `GG/std_eval_idx/...`
- Create/Copy: `GG/data_annotation/...`
- Create/Copy: `GG/data/flickr/...`
- Create/Copy: `GG/checkpoint/TCL/...`
- Create/Copy: `GG/checkpoint/BLIP/flickr30k.pth`
- Create/Copy: `GG/checkpoint/BLIP/mscoco.pth`
- Create/Copy: `GG/word_embedding_*.pth`
- Create/Copy: `GG/word_idx_*.npy`

**Step 1: Copy metadata and evaluation assets**
Run: `cp -a CPGC/{data_annotation,std_eval_idx} GG/`
Expected: `GG/data_annotation` and `GG/std_eval_idx` exist.

**Step 2: Copy real Flickr30k dataset**
Run: `mkdir -p GG/data && cp -a CPGC/images/flickr GG/data/`
Expected: `GG/data/flickr/flickr30k-images` exists.

**Step 3: Copy missing checkpoints and word resources**
Run: `cp -a CPGC/checkpoint/TCL GG/checkpoint/ && cp -a CPGC/checkpoint/BLIP/{flickr30k.pth,mscoco.pth} GG/checkpoint/BLIP/ && cp -a CPGC/word_embedding_*.pth CPGC/word_idx_*.npy GG/`
Expected: stage-2 scripts can resolve all referenced assets inside `GG`.

### Task 4: Normalize stage-2 paths

**Files:**
- Modify: `GG/gen2/train.py`
- Modify: `GG/gen2/eval_bak.py`
- Modify: `GG/configs/Retrieval_flickr_train.yaml`
- Modify: `GG/configs/Retrieval_flickr_test.yaml`

**Step 1: Update config paths**
Point annotation and image roots at `GG` resources.

**Step 2: Update script defaults**
Ensure defaults reference `GG/configs`, `GG/checkpoint`, `GG/std_eval_idx`, and write outputs under `GG/output` or `GG/outputs`.

### Task 5: Verify startup in `CPGC` environment

**Files:**
- Verify: `GG/gen2/train.py`
- Verify: `GG/gen2/eval_bak.py`

**Step 1: Run compile checks**
Run: `python -m py_compile GG/gen2/*.py`
Expected: no syntax errors.

**Step 2: Run CLI startup checks**
Run: `cd GG && python gen2/train.py --help`
Run: `cd GG && python gen2/eval_bak.py --help`
Expected: both commands print help without import/path errors.
