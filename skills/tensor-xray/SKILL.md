---
name: tensor-xray
description: Zero-download, zero-GPU weight forensics for open-weight LLMs (Safetensors, GGUF 16+ quants, PEFT/LoRA QR-SVD, cross-format diffing, blind surgery/abliteration reverse-engineering, quantization leak attribution, and Static Logit-Lens concept decoding). Use whenever inspecting, comparing, verifying, or auditing model checkpoints without downloading full shards or using GPU VRAM.
---

# tensor-xray Agent Skill

Use `tensor-xray` (short alias `txray`) to run fast, pure-CPU, zero-download forensic audits on Hugging Face checkpoints or local weight files without pulling multi-gigabyte models or loading PyTorch.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** on the first call so stdout stays under 15 lines and does not bloat your context window. Open `<receipt.json>` selectively only if you need per-layer details.
2. **Never allocate GPU VRAM:** `tensor-xray` runs on pure Python + NumPy on CPU (`0 MB GPU VRAM`). On shared GPU workstations, keep `HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1`.
3. **Never overclaim from static weights:** `tensor-xray` proves weight-matrix geometry, provenance class, rank structure, quantization noise re-injection, and cryptographic receipt integrity. It does NOT measure live benchmark accuracy or refusal behavior without live inference.
4. **Gated Hugging Face repos:** If a repo requires authentication, set `HF_TOKEN` in the environment. `tensor-xray` attaches the bearer token exclusively to HTTPS `huggingface.co` / `hf.co` hosts and never writes tokens into receipts.

## Decision Tree (Pick the Exact Subcommand)

| User / Agent Goal | Command |
| :--- | :--- |
| Unknown HF repo format? | `tensor-xray detect <owner/repo> --brief` |
| Inspect a local or remote GGUF (quant mix, BPW, params, anchor SVD) | `tensor-xray inspect <spec> --brief --out inspect.json` |
| Inspect a local or remote Safetensors model | `tensor-xray inspect <owner/repo-or-path> --brief --out inspect.json` |
| Compare two Safetensors checkpoints (provenance + surgery decode) | `tensor-xray diff <base> <target> --auto-anchors --deep-decode --brief --out diff.json --card-svg card.svg` |
| Compare two GGUFs + zero-GPU Static Logit-Lens | `tensor-xray diff <base.gguf> <target.gguf> --deep-decode --logit-lens-dirs 4 --brief --out diff.json` |
| Cross-format diff (HF Safetensors parent vs quantized GGUF) | `tensor-xray diff <hf_base_repo> <target_gguf_spec> --deep-decode --brief --out xfmt.json` |
| Exact thin-QR SVD of a PEFT/LoRA adapter (remote HF or local dir) | `tensor-xray peft <repo-or-local-dir> --brief --out peft.json` |
| Protected-subspace leak + FP8/MXFP4 re-injection + Logit-Lens | `tensor-xray subspace <base_repo> <target_repo> --decode-concepts --brief --out subspace.json` |
| Verify a saved JSON receipt offline | `tensor-xray verify-receipt <receipt.json> --brief` |

## GGUF Spec Formats Accepted by `inspect` and `diff`

- Local single file: `path/to/model.gguf`
- Local multi-shard (auto-discovers all shards): `path/to/model-00001-of-00003.gguf` or `path/to/dir/`
- Remote Hugging Face shorthand: `owner/repo:filename.gguf`
- Remote HTTPS direct URL: `https://huggingface.co/owner/repo/resolve/main/file.gguf`

## Interpreting Provenance Verdicts (`diff`)

- `IDENTICAL_MIRROR`: Zero weight shards and zero non-weight files changed.
- `WRAPPER_OR_TEMPLATE_ONLY`: Weights are bit-identical; only configs, tokenizer, or chat templates changed.
- `SURGICAL_LOW_RANK_EDIT`: Concentrated low-rank delta (`top1` dominance or tiny `k95`), typical of abliteration or rank-k projection surgery. Run `--deep-decode` to recover `alpha_hat` (`1.0` = exact orthogonal erasure, `0.5` = 50/50 blend, `2.0` = Householder reflection).
- `LORA_OR_ADAPTER_MERGE`: Low-to-moderate rank additive update (`R^2_proj` low in `--deep-decode`).
- `FULL_RANK_CONTINUAL_TRAINING`: High participation ratio and large `k95` across weight matrices, consistent with SFT, RL, or continual pretraining.

## Visual Deliverables

Pass `--card-svg out.svg` for a dark-mode 1200x520 summary card or `--report-html out.html` for a self-contained HTML+SVG forensic report you can attach directly to PRs, audit tickets, or research notes.
