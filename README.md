<p align="center">
  <img src="assets/banner.svg" alt="tensor-xray: Zero-Download Spectral Forensics for LLMs and AI Agents" width="100%" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0891b2.svg" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3b82f6.svg" alt="Python 3.10+"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/deps-numpy%20only-6366f1.svg" alt="NumPy Only"></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/GPU%20VRAM-0%20MB-10b981.svg" alt="0 MB GPU VRAM"></a>
  <a href="paper/tensor_xray_paper.pdf"><img src="https://img.shields.io/badge/paper-PDF%20%2B%20Markdown-0f172a.svg" alt="Mathematical Paper"></a>
</p>

**`tensor-xray`** (short CLI alias: **`txray`**) is a standalone, zero-download, zero-GPU weight-forensics toolkit built for engineers and coding agents. Using pure Python + NumPy and HTTP `Range` requests (or local `seek()`), it inspects and diffs remote **Safetensors**, **GGUF (16+ quant formats)**, and **PEFT/LoRA** checkpoints without downloading full multi-gigabyte shards or importing PyTorch.

Extracted cleanly from the [CORTEX Open Research](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) X-Ray stack (`v1` through `v7`) so humans and autonomous agents can install one lightweight, single-purpose forensic tool instead of a large research monorepo.

---

## Why `tensor-xray` Exists

Open-weight model cards rarely tell the full geometric story of a checkpoint. `tensor-xray` answers concrete forensic questions in seconds on CPU (`0 MB` GPU VRAM):

- **What actually changed between two checkpoints?** Automatic 5-class spectral provenance (`IDENTICAL_MIRROR`, `WRAPPER_OR_TEMPLATE_ONLY`, `SURGICAL_LOW_RANK_EDIT`, `LORA_OR_ADAPTER_MERGE`, `FULL_RANK_CONTINUAL_TRAINING`).
- **Was a low-rank edit projection surgery (abliteration) or an additive LoRA?** Closed-form least-squares recovery of surgery strength $\hat{\alpha}$ (`1.0` = orthogonal erasure, `0.5` = 50/50 blend, `2.0` = Householder reflection) and projection fit $R^2_{\text{proj}}$.
- **Does a quantized GGUF match its BF16/FP8 Safetensors parent?** Zero-download cross-format `Safetensors -> GGUF` diffing with automatic canonical tensor mapping across 16+ GGML types (`Q2_K..Q6_K`, `Q4_0..Q8_1`, `IQ4_NL`, `MXFP4`, `F16`, `BF16`, `F32`).
- **Did an edit leak into `<think>`, tool-call, or multilingual subspaces, or was it FP8/MXFP4 rounding noise?** Exact Pythagorean split between rank-1 surgery leak and post-quantization rounding re-injection.
- **What vocabulary tokens align with the edited direction?** Zero-inference Static Logit-Lens decoding directly through embedded GGUF tokenizers or streamed `lm_head` chunks.
- **How efficiently does a PEFT/LoRA adapter use its rank?** Exact thin-QR SVD of $\Delta W = s B A$ in `< 1 ms` per layer without materializing dense matrices.

### Complementary Ecosystem Fit

| Tool | Primary Job |
| :--- | :--- |
| `the-shop/weightscan` / `gguf-radar` | Pull-time malware, trailing-byte, and chat-template security scanning |
| `aktor-lab/weight-xray` | Dead-neuron health scanning and lossless pre-quantization pruning |
| **`tensor-xray`** | **Zero-download weight-surgery forensics, cross-format `Safetensors <-> GGUF` diffing, thin-QR PEFT SVD, quantization leak attribution, and Static Logit-Lens decoding** |

---

## Real Live Output (Zero Full-Checkpoint Download, 0 MB GPU VRAM)

Command executed live against Hugging Face (`Qwen/Qwen2.5-1.5B-Instruct` BF16 Safetensors vs. `qwen2.5-1.5b-instruct-q4_k_m.gguf` GGUF):

```bash
tensor-xray diff Qwen/Qwen2.5-1.5B-Instruct \
  Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --max-anchors 4 --brief --out receipt.json --card-svg assets/sample-forensic-card.svg
```

Compact `--brief` output (designed for low-token AI agent context windows):

```text
tensor-xray diff | Qwen/Qwen2.5-1.5B-Instruct@main -> Qwen/Qwen2.5-1.5B-Instruct-GGUF@main:qwen2.5-1.5b-instruct-q4_k_m.gguf
verdict: PURE_QUANTIZATION_MATCH_VERIFIED
aligned_tensors: 338 | median_cos: 0.99615 | median_rel_l2: 8.83% | elapsed_s: 11.71
  model.layers.0.self_attn.o_proj.weight | rel_l2=8.95% cos=0.99604 PR=670.89 top1=0.4%
  model.layers.7.self_attn.o_proj.weight | rel_l2=8.34% cos=0.99655 PR=664.61 top1=0.7%
  model.layers.14.self_attn.o_proj.weight | rel_l2=8.95% cos=0.99604 PR=575.34 top1=0.7%
  model.layers.21.self_attn.o_proj.weight | rel_l2=8.70% cos=0.99626 PR=666.83 top1=0.5%
sha256: 61cb88a58b6aff7c...
```

Auto-generated dark-mode forensic SVG card (`--card-svg`) from that exact live run:

<p align="center">
  <img src="assets/sample-forensic-card.svg" alt="Live tensor-xray cross-format forensic SVG card" width="100%" />
</p>

---

## Installation & 10-Second Quickstart

Requires **Python 3.10+** and **`numpy` only** (zero PyTorch, zero CUDA/ROCm, zero transformers).

```bash
git clone https://github.com/jacksonjp0311-gif/tensor-xray.git
cd tensor-xray
pip install -e .
```

Both `tensor-xray` and the short alias `txray` are installed automatically (or invoke via `python -m tensor_xray`).

### Core CLI Commands

```bash
# 1. Detect Hugging Face repo artifact format (zero weights downloaded)
txray detect Qwen/Qwen2.5-1.5B-Instruct-GGUF --brief

# 2. Inspect a remote or local GGUF or Safetensors checkpoint
txray inspect Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --max-anchors 2 --brief --out inspect.json --card-svg inspect.svg

# 3. Diff Safetensors <-> Safetensors with blind surgery decode + HTML report
txray diff org/base-model org/derived-model \
  --auto-anchors --deep-decode --brief --out diff.json --report-html report.html

# 4. Diff GGUF <-> GGUF with embedded-vocab Static Logit-Lens (0 GPU)
txray diff base.gguf edited.gguf \
  --deep-decode --logit-lens-dirs 4 --brief --out gguf_diff.json

# 5. Cross-format diff: HF Safetensors parent -> quantized GGUF
txray diff Qwen/Qwen2.5-1.5B-Instruct \
  Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --max-anchors 4 --brief --out xfmt.json

# 6. Exact thin-QR SVD MRI of a remote HF or local PEFT/LoRA adapter (< 1 ms/pair)
txray peft ./my_local_lora_dir --brief --out peft.json --card-svg peft.svg

# 7. Protected-subspace leak + FP8/MXFP4 re-injection attribution + Logit-Lens
txray subspace org/base-fp8 org/edited-fp8 --decode-concepts --brief --out subspace.json

# 8. Verify any sealed JSON receipt offline (exit code 0 = VALID, 1 = TAMPERED)
txray verify-receipt xfmt.json --brief
```

> **Gated Hugging Face repos:** Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) in your environment. `tensor-xray` attaches the `Authorization: Bearer` header strictly to HTTPS `huggingface.co` / `hf.co` hosts and never writes tokens into receipts.

---

## Built for AI Agents (`SKILL.md`)

`tensor-xray` ships with a plug-and-play agent skill at [`skills/tensor-xray/SKILL.md`](skills/tensor-xray/SKILL.md) compatible with **Antigravity**, **Claude Code**, and **Codex**:

- **Context-safe output:** `--brief` keeps stdout under 15 lines while `--out receipt.json` writes full per-layer SVD arrays to disk for selective drill-down.
- **Zero GPU contention:** Runs strictly on CPU (`0 MB` VRAM) so an agent can audit remote checkpoints while your local LLM server stays warm on GPU.
- **Deterministic exit codes & tamper-evident receipts:** Every scan seals a canonical SHA-256 digest verifiable offline with `tensor-xray verify-receipt`.

To enable in an agent harness, copy `skills/tensor-xray/` into your agent's skills directory (for example, `.agents/skills/tensor-xray/` or `~/.gemini/antigravity/skills/tensor-xray/`).

---

## Architecture & Directory Map

<p align="center">
  <img src="assets/architecture.svg" alt="tensor-xray architecture diagram" width="100%" />
</p>

```text
tensor-xray/
|-- assets/
|   |-- banner.svg                   # Hero banner graphic
|   |-- architecture.svg             # Zero-download byte-range pipeline diagram
|   `-- sample-forensic-card.svg     # Real live-generated cross-format forensic SVG card
|-- docs/
|   `-- CLAIMS_AND_SCOPE.md          # Explicit epistemic scope: what weight math proves vs. live evals
|-- paper/
|   |-- TENSOR_XRAY_PAPER.md         # Human-friendly MIT-style mathematical paper (Markdown + LaTeX)
|   `-- tensor_xray_paper.pdf        # Typeset 6-page publication-ready PDF with figures & proofs
|-- skills/
|   `-- tensor-xray/
|       `-- SKILL.md                 # Plug-and-play skill for Antigravity, Claude Code, and Codex
|-- src/
|   `-- tensor_xray/
|       |-- __init__.py              # Clean public Python library exports
|       |-- __main__.py              # `python -m tensor_xray` entrypoint
|       |-- cli.py                   # Unified CLI (`detect`, `inspect`, `diff`, `peft`, `subspace`, `verify-receipt`)
|       |-- net.py                   # Stdlib HTTP Range transport with HF-host-scoped auth & retries
|       |-- codecs.py                # Pure-NumPy BF16, FP8 E4M3FN+UE8M0, MXFP4 E2M1+UE8M0 decoders
|       |-- receipts.py              # Canonical SHA-256 sealing, offline verification, `--brief` formatter
|       |-- report.py                # Dark-mode 1200x520 forensic SVG card + standalone HTML report
|       |-- safetensors_xray.py      # Safetensors Range streaming, SVD, blind surgery, merge/MoE audit
|       |-- gguf_xray.py             # 16+ GGML dequantizers, multi-shard GGUF, GGUF<->ST diff, Logit-Lens
|       |-- peft_xray.py             # HF format auto-detection + exact thin-QR LoRA SVD (remote & local)
|       `-- subspace_xray.py         # Byte-BPE subspace discovery, FP8 leak attribution, full-vocab Logit-Lens
|-- tests/
|   |-- test_safetensors_xray.py     # Codecs, SVD rank separation, 5-class provenance, local ST inspect
|   |-- test_gguf_xray.py            # 16+ GGML types, synthetic GGUF v3, multi-shard, GGUF Logit-Lens
|   |-- test_surgery_forensics.py    # Orthogonal / blended / Householder / LoRA / DARE / SLERP / MoE tests
|   |-- test_peft_and_subspace.py    # Thin-QR exact parity (< 1e-11), local LoRA, FP8 leak, HF token scoping
|   `-- test_cli_and_receipts.py     # End-to-end CLI verbs, SVG XML validation, tamper detection, repo hygiene
|-- LICENSE                          # MIT License
|-- pyproject.toml                   # Pure-NumPy package definition (`tensor-xray` and `txray` scripts)
`-- README.md
```

---

## Mathematical Paper (Human-Readable MIT Style)

Want the full math explained intuitively from first principles with clean proofs and worked figures? Read the accompanying technical monograph:

- **Typeset PDF (6 pages, print-ready):** [`paper/tensor_xray_paper.pdf`](paper/tensor_xray_paper.pdf)
- **Markdown with LaTeX equations:** [`paper/TENSOR_XRAY_PAPER.md`](paper/TENSOR_XRAY_PAPER.md)

Key mathematical results derived and verified in the paper:

1. **Five-Class Spectral Provenance** via Participation Ratio $\text{PR}(\Delta W) = (\sum \sigma_i^2)^2 / \sum \sigma_i^4$, $k_{95}$, and top-1 dominance $\rho_1$.
2. **Proposition 1 (Blind Surgery Recovery):** Closed-form least-squares $\hat{\alpha}_j = -(\Delta W^\top u_j)^\top (W^\top u_j) / \|W^\top u_j\|_2^2$ and $R^2_{\text{proj},j}$ separating orthogonal erasure, blending, Householder reflection, and additive LoRA.
3. **Theorem 1 (Exact Factored SVD Identity):** Reduced QR $B = Q_B R_B$, $A^\top = Q_A R_A$ yields $\sigma_i(s B A) = \sigma_i(s R_B R_A^\top)$ to machine precision (`< 1e-11`) in $O(r^2(m+n))$ time.
4. **Proposition 2 (Pythagorean Leak Attribution):** Exact orthogonality $\|Q_{\text{prot}}^\top \Delta W\|_F^2 = \|L_{\text{surg}}\|_F^2 + \|L_{\text{quant}}\|_F^2$ isolating post-quantization FP8/MXFP4 re-injection from rank-1 surgery leak.

---

## Python Library API

```python
from tensor_xray import (
    decompose_surgery_operator,
    diff_safetensors_vs_gguf,
    exact_factored_svd_metrics,
    inspect_single_gguf,
    seal_receipt,
    verify_receipt_dict,
)

# Zero-download GGUF inspection
receipt = seal_receipt(
    inspect_single_gguf(
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf",
        sample_anchors=2,
    )
)
assert verify_receipt_dict(receipt)["valid"]
```

---

## Testing & Verification

Run the complete pure-CPU verification suite (27 tests, `< 1 s`, `0 MB` GPU VRAM):

```bash
pip install -e ".[dev]"
pytest -v
```

### Epistemic Scope

See [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md) for full details. In short: `tensor-xray` mathematically proves static weight-matrix geometry, rank structure, quantization noise re-injection, and cryptographic receipt integrity. Static weight forensics complements, and does **not** replace, live inference benchmarks or dedicated malware/template security scanners.

---

## License & Attribution

MIT License, Copyright (c) 2026 James Jackson. Core forensic algorithms originated in the [CORTEX Open Research](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) project and are maintained here as a clean, zero-dependency-bloat standalone package for developers and AI agents.
