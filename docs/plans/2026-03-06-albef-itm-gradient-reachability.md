# ALBEF ITM Gradient Reachability Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a minimal ALBEF-ITM guidance module and verify gradients can flow from ITM continuous score back to VQGAN latent `z`.

**Architecture:** Implement a lightweight guidance utility under `gen1/vqgan_clip/albef_gen_i.py` that computes continuous ITM scores (`margin` / `p(match)`) from ALBEF outputs and exposes an optimization loss for latent-guided generation. Add a unit test with a tiny fake ALBEF and differentiable decoder to verify non-zero gradients on `z`.

**Tech Stack:** Python 3.8, PyTorch, unittest.

---

### Task 1: Add failing gradient reachability test

**Files:**
- Create: `gen1/vqgan_clip/tests/test_albef_gen_i.py`

**Step 1: Write the failing test**
- Import `gen1.vqgan_clip.albef_gen_i` and call ITM score/loss utilities.
- Assert `z.grad` is not `None` and gradient norm is `> 0` after backward.

**Step 2: Run test to verify it fails**
- Run: `python3 -m unittest discover -s gen1/vqgan_clip/tests -p 'test_*.py' -v`
- Expected: FAIL due missing module/functions.

### Task 2: Implement minimal ALBEF ITM guidance module

**Files:**
- Create: `gen1/vqgan_clip/albef_gen_i.py`
- Modify: `gen1/vqgan_clip/__init__.py`

**Step 1: Add utility functions**
- `itm_logits_from_fusion(albef_model, fusion_output)`
- `itm_continuous_score(logits, score_type='margin'|'prob')`
- `itm_guidance_loss(albef_model, image, text_input, score_type='margin')`
- `gradient_reachability_step(z, decode_fn, albef_model, text_input, score_type='margin')`

**Step 2: Keep implementation minimal and differentiable**
- No dataset/model-loading side effects.
- Accept externally provided model/tensors.

### Task 3: Verify and report

**Files:**
- Test: `gen1/vqgan_clip/tests/test_albef_gen_i.py`

**Step 1: Run tests again**
- Run: `python3 -m unittest discover -s gen1/vqgan_clip/tests -p 'test_*.py' -v`
- Expected: PASS.

**Step 2: Provide usage snippet**
- Show how to plug into latent optimization loop in `clip_gen.py`-style code.
