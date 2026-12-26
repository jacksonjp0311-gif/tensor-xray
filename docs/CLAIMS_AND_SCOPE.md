# Claims, Scope & Epistemic Boundaries

`tensor-xray` is a static weight-forensics instrument. This document defines the exact boundary between what its measurements prove mathematically and what requires live model execution.

## What `tensor-xray` Proves

1. **Cryptographic Integrity of Receipts:** Every sealed JSON receipt includes a canonical `sha256` computed over sorted, compact JSON of all other fields. `tensor-xray verify-receipt` detects any post-hoc modification offline.
2. **Exact Byte-Level Format & Shard Provenance:** HTTP `Range` and local seek reads parse exact Safetensors headers, GGUF v2/v3 metadata, and Hugging Face shard inventories without downloading full checkpoints.
3. **Exact Linear-Algebraic Delta Geometry:**
   - SVD spectra (`participation_ratio`, `k50`, `k90`, `k95`, `top1_energy_frac`) are computed directly on dequantized `float32`/`float64` tensor deltas `Delta W = W_target - W_base`.
   - For PEFT/LoRA adapters (`Delta W = scale * B @ A`), thin-QR factorization recovers the exact nonzero singular spectrum of the dense update to machine precision (`< 1e-12`) without forming the dense matrix.
   - Surgery operator regression (`decompose_surgery_operator`) tests whether `Delta W` matches a projection operator `-alpha * u (u^T W_base)` vs. an independent additive update, reporting exact `alpha_hat` and `R^2_projection`.
   - Subspace leak attribution (`subspace`) decomposes deployed protected-subspace Frobenius norm into the rank-1 surgery direction component vs. post-quantization rounding noise (e.g., FP8/MXFP4 re-injection).
4. **Static Linear Logit-Lens Projection:** Projecting recovered residual-stream directions `u` through `lm_head` (`output.weight`) yields exact inner-product rankings over the model vocabulary.

## What `tensor-xray` Does NOT Prove

1. **Live Inference Accuracy or Safety Behavior:** Static weight geometry cannot replace running live benchmarks, evaluations, or red-team prompts. Low-rank edits and quantization noise can interact nonlinearly through attention, LayerNorm/RMSNorm, and MoE routing.
2. **Causal Necessity of Static Logit-Lens Tokens:** Static Logit-Lens shows linear alignment between an edited weight direction and unembedding rows; it is an interpretable linear probe, not a full causal circuit proof.
3. **Training Data Reconstruction:** Weight forensics identifies edit structure (projection vs. LoRA vs. full-rank training, sparse masks, SLERP rotations), not the specific dataset documents used during training.
4. **Security / Malware Clearance:** `tensor-xray` inspects tensor geometry and metadata. It is not a pickle malware scanner or chat-template exploit fuzzer (for pull-time security scanning, pair it with dedicated security tools).
