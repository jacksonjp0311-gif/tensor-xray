# Tensor X-Ray: Zero-Download Spectral Forensics, Blind Surgery Recovery, and Quantization Leak Attribution for Open-Weight Language Models

**James Jackson**
*Independent AI Systems Research | `tensor-xray` v1.0.0 (extracted from the CORTEX Open Research suite)*
*MIT License | Pure Python + NumPy | 0 MB GPU VRAM*

---

## Abstract

Inspecting modern open-weight large language models (LLMs) typically forces engineers and autonomous agents to download tens to thousands of gigabytes of weights and allocate expensive GPU clusters just to answer basic provenance questions: *Was this checkpoint retrained, LoRA-merged, abliterated, or merely re-quantized? Did a weight edit leak into reasoning, tool-call, or multilingual subspaces? What vocabulary concepts did an undocumented edit actually shift?*

This paper presents the mathematical foundation of **`tensor-xray`**, a zero-download, zero-GPU forensic instrument built on pure Python and NumPy. By combining HTTP byte-range streaming with exact linear algebra, `tensor-xray` operates directly on remote Safetensors, GGUF (16+ quantization kernels), and PEFT/LoRA checkpoints without downloading full weight files or running forward passes. We derive four core results: (1) a five-class spectral provenance classifier built from singular value participation ratios and energy cutoffs; (2) a closed-form blind surgery estimator that distinguishes orthogonal projection, partial blending, and Householder reflection from additive LoRA updates; (3) a machine-precision thin-QR reduction that computes exact dense singular spectra of LoRA adapters in $O(r^2(m+n))$ time; and (4) an orthogonal decomposition that separates protected-subspace leak into rank-1 surgery drift versus post-quantization rounding re-injection. Every analysis seals into a deterministic SHA-256 JSON receipt verifiable offline.

---

## 1. Introduction: Why Weight Forensics Should Not Require a Cluster

Open-weight ecosystems now distribute hundreds of thousands of derived checkpoints across Safetensors, GGUF, FP8, MXFP4, and PEFT/LoRA formats. Model cards are often incomplete or informal: a repository labeled "uncensored", "merged", or "quantized" rarely discloses whether its authors performed continual pretraining, applied a rank-1 orthogonal refusal erasure, merged a LoRA adapter, edited only a chat template, or introduced silent quantization drift.

Conventional auditing treats a checkpoint as a black box: download the entire model, load it onto GPUs, and run prompt suites. That workflow breaks down in three common settings:

1. **Scale mismatch:** Frontier checkpoints range from 30 GB to over 2 TB. Downloading 1.4 TB merely to check whether 40 layers changed is wasteful and often impossible on a laptop.
2. **Agent-in-the-loop workflows:** Coding agents need fast, deterministic, low-token inspection tools (`< 15` lines on stdout, `0 MB` GPU contention) before recommending or integrating a checkpoint.
3. **Diagnostic ambiguity:** Behavioral tests show *that* an output changed, not *how* the weights changed (for example, whether a `<think>` formatting regression came from an intentional surgery direction or from naive 4-bit/8-bit rounding noise).

`tensor-xray` treats the weight archive as a structured geometric object. Because both Safetensors and GGUF store compact offset directories at the front of each file, an auditor can fetch only the header and a small depth-spanning set of target tensors via HTTP `Range` requests (or local `seek()`), dequantize them on CPU in NumPy, and run exact matrix diagnostics in seconds.

---

## 2. Zero-Download Byte-Range Tensor Acquisition

**Intuition:** Think of a 500 GB model checkpoint like a multi-volume encyclopedia with a 64 KB table of contents on page 1. You do not need to ship the entire library to inspect page 412 of volume 7.

### 2.1 Safetensors Byte-Offset Geometry

Every `.safetensors` file begins with an 8-byte little-endian unsigned integer $L_{\text{hdr}}$, immediately followed by a UTF-8 JSON header of length $L_{\text{hdr}}$ mapping each tensor name $t$ to its dtype, shape, and half-open byte interval $[a_t, b_t)$ relative to the data start offset $D_0 = 8 + L_{\text{hdr}}$. Fetching a single tensor requires exactly two byte-range requests:

$$
\text{Header} = \text{Range}(0,\; 7 + L_{\text{hdr}}), \qquad \text{Payload}(t) = \text{Range}(D_0 + a_t,\; D_0 + b_t - 1).
$$

For native block-quantized formats stored in Safetensors, `tensor-xray` decodes blocks directly into `float32` on CPU:

- **Block-FP8 (E4M3FN + UE8M0):** For $32 \times 32$ weight blocks with uint8 exponent scale $s_{p,q} \in \{0,\dots,254\}$,

$$
W_{i,j} = \text{LUT}_{\text{E4M3}}(c_{i,j}) \cdot 2^{\,s_{\lfloor i/32 \rfloor, \lfloor j/32 \rfloor} - 127}.
$$

- **MXFP4 (E2M1 + UE8M0):** Two 4-bit signed E2M1 nibbles packed per byte along the last dimension with 1D group size 32 and exponent scale $s_{i, \lfloor j/32 \rfloor}$, decoded identically via a 16-entry lookup table multiplied by $2^{s - 127}$.

### 2.2 GGUF Binary Parsing and Canonical Cross-Format Mapping

GGUF v2/v3 files store a magic header (`GGUF`), key-value metadata (including architecture, layer count, and embedded vocabulary `tokenizer.ggml.tokens`), and a tensor directory specifying each tensor's GGML block type and aligned offset. `tensor-xray` implements pure-NumPy vectorized dequantizers across 16+ GGML types (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP4`).

Because GGUF stores tensor dimensions in reverse (column-major) order relative to PyTorch/Safetensors, an array with GGUF dimensions $(d_0, d_1)$ is reshaped into row-major C-contiguous shape $(d_1, d_0)$ and mapped bidirectionally through a canonical isomorphism:

$$
\texttt{blk.L.attn\_output.weight} \;\longleftrightarrow\; \texttt{model.layers.L.self\_attn.o\_proj.weight}, \qquad \texttt{output.weight} \;\longleftrightarrow\; \texttt{lm\_head.weight}.
$$

This isomorphism enables direct **cross-format diffing** between a BF16/FP8 Hugging Face Safetensors parent and a quantized GGUF release without downloading either full checkpoint.

---

## 3. Spectral Provenance Fingerprinting

**Intuition:** Different ways of modifying a neural network leave completely different geometric "footprints" in the difference matrix $\Delta W = W_{\text{target}} - W_{\text{base}}$. A targeted surgical edit moves weight energy along one or a handful of directions; continual training spreads energy across hundreds or thousands of directions.

Let $W_{\text{base}}, W_{\text{target}} \in \mathbb{R}^{m \times n}$ with $d = \min(m, n)$, and let the singular value decomposition (SVD) of the weight delta be

$$
\Delta W = W_{\text{target}} - W_{\text{base}} = U \Sigma V^\top = \sum_{i=1}^{d} \sigma_i u_i v_i^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_d \ge 0.
$$

Define the normalized singular-value energy distribution $p_i = \sigma_i^2 / \|\Delta W\|_F^2 = \sigma_i^2 / \sum_{j=1}^d \sigma_j^2$. `tensor-xray` summarizes every sampled tensor with five invariant metrics:

1. **Relative $L_2$ Weight Shift:** $\delta_{\text{rel}} = \|\Delta W\|_F / \|W_{\text{base}}\|_F$.
2. **Matrix Cosine Similarity:** $\cos(W_{\text{base}}, W_{\text{target}}) = \langle W_{\text{base}}, W_{\text{target}} \rangle_F / (\|W_{\text{base}}\|_F \|W_{\text{target}}\|_F)$.
3. **Top-1 Energy Fraction:** $\rho_1 = p_1 = \sigma_1^2 / \|\Delta W\|_F^2 \in [1/d, 1]$.
4. **Participation Ratio (Effective Rank):**

$$
\text{PR}(\Delta W) = \frac{\left(\sum_{i=1}^{d} \sigma_i^2\right)^2}{\sum_{i=1}^{d} \sigma_i^4} = \frac{1}{\sum_{i=1}^{d} p_i^2} \in [1, d].
$$

*Plain-English check:* If $\Delta W$ is exact rank 1 ($\sigma_1 > 0$, all others 0), then $\text{PR} = 1$. If $\Delta W$ spreads energy equally across $k$ orthogonal directions, then $\text{PR} = k$.

5. **95% Energy Cutoff Rank ($k_{95}$):** The smallest integer $k$ such that $\sum_{i=1}^{k} p_i \ge 0.95$.

### Table 1: Five-Class Deterministic Provenance Decision Table

| Provenance Class | Structural & Spectral Signature | Typical Origin |
| :--- | :--- | :--- |
| `IDENTICAL_MIRROR` | 0 weight shards changed, 0 non-weight files changed | Exact mirror or re-upload |
| `WRAPPER_OR_TEMPLATE_ONLY` | 0 weight shards changed, $\ge 1$ config/tokenizer/template changed | Prompt template or metadata edit |
| `SURGICAL_LOW_RANK_EDIT` | $\rho_1 \ge 0.30$ or ($\text{PR}/d < 0.015$ and $k_{95} \le 12$) | Abliteration / rank-$k$ projection |
| `LORA_OR_ADAPTER_MERGE` | $\text{PR}/d < 0.08$ or $k_{95} \le 64$ (non-projection) | Merged PEFT / LoRA fine-tune |
| `FULL_RANK_CONTINUAL_TRAINING` | High $\text{PR}/d$ and large $k_{95}$ across depth | Full SFT, RL, or continual pretraining |

For cross-format `Safetensors -> GGUF` audits, pure quantization noise behaves like high-rank isotropic rounding error ($\rho_1 \ll 0.05$, high $\text{PR}$, cosine $> 0.99$), cleanly distinguishing `PURE_QUANTIZATION_MATCH_VERIFIED` from a silently edited or abliterated GGUF.

---

## 4. Blind Surgery Operator Recovery

**Intuition:** Suppose an SVD scan reveals a rank-1 or rank-4 weight delta ($\text{PR} \approx 1$). Two very different operations produce low-rank deltas:
- **Projection surgery (abliteration / reflection):** Takes an existing direction $u$ in the base weight matrix and erases, dampens, or reflects the component of $W_{\text{base}}$ along $u$. Here the rows of $\Delta W$ are strictly proportional to $u^\top W_{\text{base}}$.
- **Additive LoRA update:** Adds a brand-new low-rank term $BA$ whose right factor $A$ is largely uncorrelated with $u^\top W_{\text{base}}$.

### Proposition 1 (Closed-Form Blind Surgery Estimator)

Consider a generalized directional projection operator acting on the output residual stream of $W = W_{\text{base}} \in \mathbb{R}^{m \times n}$ along unit direction $u \in \mathbb{R}^m$ ($\|u\|_2 = 1$):

$$
W_{\text{target}} = (I - \alpha u u^\top) W \quad \Longleftrightarrow \quad \Delta W = -\alpha u (u^\top W).
$$

Given only the pair $(W, W_{\text{target}})$ and the $j$-th left singular vector $u_j$ of $\Delta W$, define the observed directional delta $y_j = \Delta W^\top u_j \in \mathbb{R}^n$ and the base projection $x_j = W^\top u_j \in \mathbb{R}^n$. The exact least-squares estimator for the surgery strength $\alpha_j$ and its goodness-of-fit $R^2_{\text{proj},j}$ are:

$$
\hat{\alpha}_j = -\frac{y_j^\top x_j}{\|x_j\|_2^2}, \qquad R^2_{\text{proj},j} = 1 - \frac{\|y_j + \hat{\alpha}_j x_j\|_2^2}{\|y_j\|_2^2} \in [0, 1].
$$

**Proof sketch:** Minimizing $f(\alpha) = \|y_j - (-\alpha x_j)\|_2^2 = \|y_j + \alpha x_j\|_2^2$ with respect to $\alpha \in \mathbb{R}$ sets $\frac{df}{d\alpha} = 2(y_j^\top x_j + \alpha \|x_j\|_2^2) = 0$, yielding $\hat{\alpha}_j = -(y_j^\top x_j) / \|x_j\|_2^2$. Whenever $W_{\text{target}} = (I - \alpha u u^\top) W$ holds exactly, $y_j = -\alpha x_j$, so $\hat{\alpha}_j = \alpha$ and $R^2_{\text{proj},j} = 1$. Conversely, for an independent additive LoRA term $BA$, $y_j$ is nearly orthogonal to $x_j$ in high dimension $n$, yielding $R^2_{\text{proj},j} \approx O(1/n) \ll 1$. $\square$

### Interpreting $(\hat{\alpha}, R^2_{\text{proj}})$ at a Glance

- **$R^2_{\text{proj}} \ge 0.85,\; \hat{\alpha} \approx 1.0$:** `EXACT_ORTHOGONAL_PROJECTION` (complete directional erasure; surviving norm ratio $|1 - \hat{\alpha}| \approx 0$).
- **$R^2_{\text{proj}} \ge 0.85,\; 0 < \hat{\alpha} < 1$:** `PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION` (e.g., $\hat{\alpha} = 0.5$ indicates a 50/50 linear blend between base and abliterated models).
- **$R^2_{\text{proj}} \ge 0.85,\; \hat{\alpha} \approx 2.0$:** `HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION` ($W' = (I - 2uu^\top)W$, which flips the sign along $u$ while conserving matrix norm: $|1 - 2| = 1$).
- **$R^2_{\text{proj}} < 0.25$:** `ADDITIVE_LORA_OR_SFT_UPDATE` (independent weight addition rather than base-weight projection).

In addition, `fingerprint_merge_and_sparsity` inspects elementwise zero-diff fraction and row-norm conservation to flag `SPARSE_PRUNED_OR_TIES_DARE` masks versus `NORM_CONSERVING_SLERP_OR_ROTATION` merges.

---

## 5. Exact Thin-QR SVD for PEFT / LoRA Adapters

**Intuition:** A LoRA adapter stores two skinny matrices $B \in \mathbb{R}^{m \times r}$ and $A \in \mathbb{R}^{r \times n}$ where $r \ll \min(m, n)$ (for example, $m = 8192, n = 8192, r = 16$). Multiplying $BA$ explicitly to run SVD wastes gigabytes of RAM and seconds per layer. Instead, we can fold both skinny matrices into a tiny $r \times r$ core matrix with zero approximation error.

### Theorem 1 (Exact Factored SVD Identity)

Let $\Delta W = s B A \in \mathbb{R}^{m \times n}$ with $B \in \mathbb{R}^{m \times r}$, $A \in \mathbb{R}^{r \times n}$, $r \le \min(m, n)$, and scalar $s = \alpha / r$ (or $\alpha / \sqrt{r}$ for rsLoRA). Compute the reduced QR factorizations

$$
B = Q_B R_B, \qquad A^\top = Q_A R_A,
$$

where $Q_B \in \mathbb{R}^{m \times r}$ and $Q_A \in \mathbb{R}^{n \times r}$ have orthonormal columns ($Q_B^\top Q_B = Q_A^\top Q_A = I_r$) and $R_B, R_A \in \mathbb{R}^{r \times r}$ are upper triangular. Define the $r \times r$ core matrix $C = s R_B R_A^\top$. Then the nonzero singular values of $\Delta W$ are **identical** to the singular values of $C$:

$$
\sigma_i(\Delta W) = \sigma_i(C) \qquad \text{for all } i = 1, \dots, r.
$$

**Proof:** Substituting the reduced QR factors gives $\Delta W = s (Q_B R_B)(R_A^\top Q_A^\top) = Q_B C Q_A^\top$. Let $C = U_C \Sigma_C V_C^\top$ be the SVD of the $r \times r$ matrix $C$. Then $\Delta W = (Q_B U_C) \Sigma_C (Q_A V_C)^\top$. Because $(Q_B U_C)^\top (Q_B U_C) = U_C^\top I_r U_C = I_r$ and $(Q_A V_C)^\top (Q_A V_C) = I_r$, this is a valid reduced SVD of $\Delta W$, so its nonzero singular values are identically the diagonal entries of $\Sigma_C$. $\square$

**Complexity win:** Computing the QR factorizations and the $r \times r$ SVD costs $O(r^2(m + n) + r^3)$ instead of $O(mn \min(m, n))$. For an $8192 \times 8192$ layer with $r = 16$, this reduces floating-point operations by more than **$10^5\times$**, running in under 1 millisecond on CPU while matching dense SVD to machine precision ($< 10^{-11}$). From $\sigma(C)$, `tensor-xray peft` also computes the **Effective Shannon Rank**:

$$
r_{\text{eff}} = \exp\!\left(-\sum_{i=1}^{r} p_i \ln p_i\right), \qquad p_i = \frac{\sigma_i^2}{\sum_{j=1}^{r} \sigma_j^2},
$$

immediately exposing over-parameterized LoRAs where rank 64 collapses onto an effective rank of 3.

---

## 6. Protected-Subspace Leak & Quantization Re-Injection Attribution

**Intuition:** Modern weight editors try to avoid breaking reasoning tags (`<think>`, `</think>`), tool-call markers, or non-English scripts (CJK, Cyrillic) by orthogonalizing their surgery vector $u$ against a "protected subspace" $Q_{\text{prot}}$ in float64. Yet when the edited weights are re-quantized to FP8 or MXFP4 for deployment, the deployed model still shows measurable energy inside $Q_{\text{prot}}$. Where did that leak come from? `tensor-xray subspace` measures the exact split between imperfect surgery orthogonalization and post-quantization rounding noise.

### 6.1 Automatic Protected-Subspace Discovery

Without running a single token through the model, `tensor-xray` parses `tokenizer.json` (using a pure-Python GPT-2 byte-level BPE decoder) to bucket vocabulary IDs into four semantic sets: control/reasoning/tool/multimodal tokens, CJK tokens, Cyrillic tokens, and English control tokens. It then coalesces HTTP `Range` reads to fetch only those target rows of `lm_head.weight` and constructs an orthonormal basis $Q_{\text{prot}} \in \mathbb{R}^{d \times k}$ via SVD ($Q_{\text{prot}}^\top Q_{\text{prot}} = I_k$).

### 6.2 Proposition 2 (Exact Leak Attribution: Surgery vs. Quantization Re-Injection)

Let $\Delta W = W_{\text{deployed}} - W_{\text{base}} \in \mathbb{R}^{d \times n}$ have dominant rank-1 singular component $\Delta W_1 = \sigma_1 u_1 v_1^\top$ and higher-rank residual $\Delta W_{\text{res}} = \Delta W - \Delta W_1 = \sum_{i=2}^{r} \sigma_i u_i v_i^\top$. Projecting onto $Q_{\text{prot}}$ gives the total deployed leak matrix $L = Q_{\text{prot}}^\top \Delta W = L_{\text{surg}} + L_{\text{quant}}$, where:

$$
L_{\text{surg}} = Q_{\text{prot}}^\top (\sigma_1 u_1 v_1^\top), \qquad L_{\text{quant}} = Q_{\text{prot}}^\top \Delta W_{\text{res}}.
$$

Because $v_1$ is strictly orthogonal to every right singular vector $v_2, \dots, v_r$ of $\Delta W_{\text{res}}$, the row spaces of $L_{\text{surg}}$ and $L_{\text{quant}}$ are mutually orthogonal:

$$
\langle L_{\text{surg}}, L_{\text{quant}} \rangle_F = \operatorname{tr}\!\left(v_1 (\sigma_1 u_1^\top Q_{\text{prot}} Q_{\text{prot}}^\top \Delta W_{\text{res}})\right) = \sigma_1 (u_1^\top Q_{\text{prot}} Q_{\text{prot}}^\top) (\Delta W_{\text{res}} v_1) = 0,
$$

yielding an **exact Pythagorean decomposition** of total deployed leak energy:

$$
\|L\|_F^2 = \|L_{\text{surg}}\|_F^2 + \|L_{\text{quant}}\|_F^2, \qquad \text{QuantNoiseShare} = \frac{\|L_{\text{quant}}\|_F^2}{\|L\|_F^2} \times 100\%.
$$

**Why this matters:** Even when an editor achieves near-zero analytical alignment ($\|Q_{\text{prot}}^\top u_1\|_2 \approx 0$), nearest-grid FP8/MXFP4 quantization introduces an independent rounding matrix $E_q$ spread across all $d$ dimensions. Its projection $Q_{\text{prot}}^\top E_q$ re-injects energy directly into the protected subspace, frequently accounting for $> 70\%$ of the total deployed leak.

---

## 7. Zero-Inference Static Logit-Lens Decoding

**Intuition:** Once SVD isolates a dominant edited direction $u_j \in \mathbb{R}^d$ in a model's residual stream, what human-readable tokens align with that direction?

Given the final RMSNorm scale vector $\gamma \in \mathbb{R}^d$ (when present) and the unembedding matrix $W_{\text{lm}} \in \mathbb{R}^{V \times d}$, define the unit-normalized probed direction

$$
\tilde{u}_j = \frac{\gamma \odot u_j}{\|\gamma \odot u_j\|_2}, \qquad z_j = W_{\text{lm}} \tilde{u}_j \in \mathbb{R}^{V}.
$$

The top-$K$ largest entries of $z_j$ give the tokens linearly promoted along $+u_j$, and the bottom-$K$ entries give the tokens linearly aligned with $-u_j$. In `tensor-xray`:

- For **GGUF**, `output.weight`, `output_norm.weight`, and `tokenizer.ggml.tokens` live inside the GGUF archive itself, requiring zero external tokenizer files.
- For **Safetensors**, `W_lm` is streamed in bounded-RAM row chunks over HTTP `Range`, allowing full-vocabulary concept decoding even on checkpoints whose unembedding matrix exceeds 1 GB.

---

## 8. Empirical Verification & Bare-Metal Measurements

Every mathematical claim in Sections 2 through 7 is validated by two layers of evidence in the `tensor-xray` repository: deterministic offline synthetic proofs (`pytest`) and live zero-download scans over public Hugging Face checkpoints. All measurements were executed on CPU with `0 MB` GPU VRAM (`HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1`).

### 8.1 Offline Ground-Truth Verification (`27/27` Tests, `< 1 s` CPU)

| Verification Test | Ground Truth | Measured by `tensor-xray` | Pass Criterion |
| :--- | :--- | :--- | :--- |
| Exact Orthogonal Projection (`Prop. 1`) | $\alpha = 1.000,\; R^2 = 1.0$ | `EXACT_ORTHOGONAL_PROJECTION`, $|\hat{\alpha}-1| < 10^{-3}$ | PASS |
| Blended Projection (`Prop. 1`) | $\alpha = 0.575,\; R^2 = 1.0$ | `PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION`, $|\hat{\alpha}-0.575| < 10^{-3}$ | PASS |
| Householder Reflection (`Prop. 1`) | $\alpha = 2.000$, norm conserved | `HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION`, $|\hat{\alpha}-2| < 10^{-3}$ | PASS |
| Additive LoRA Separation (`Prop. 1`) | Random rank-4 $BA$ | `ADDITIVE_LORA_OR_SFT_UPDATE`, $R^2_{\text{proj}} < 0.25$ | PASS |
| Thin-QR LoRA SVD Parity (`Thm. 1`) | Dense `np.linalg.svd(s B @ A)` | Max singular value error $< 10^{-11}$ | PASS |
| FP8 Leak Attribution (`Prop. 2`) | Protected $u \perp Q_{\text{prot}}$ + FP8 grid | `quant_noise_share_of_leak_pct > 70%`, $\|Q_{\text{prot}}^\top u_1\|_2 < 0.08$ | PASS |
| 16+ GGML Dequantizers & Logit-Lens | Synthetic GGUF v3 + vocab | Exact token ID recovery `{7, 19}`, all finite | PASS |
| SHA-256 Receipt Tamper Detection | 1-field post-seal edit | `VALID` (rc=0) before edit, `INVALID` (rc=1) after edit | PASS |

### 8.2 Live Zero-Download Hugging Face Scans (Verified on Bare Metal)

1. **Single-GGUF Remote Inspect (`Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf`):**
   - Parsed `339` tensors (`1.7771B` params, `qwen2`, 28 layers, `d = 1536`, `V = 151,936`, `5.0031 BPW`) over HTTP `Range`.
   - Quantization mix: `Q4_K` 169 tensors (`75.71%` params), `Q6_K` 29 tensors (`24.28%`), `F32` 141 tensors (`0.01%`).
   - Total bytes transferred (header + 2 SVD anchors): `15,237,120` bytes (~14.5 MiB) out of the `1.035 GiB` checkpoint (`98.6%` bandwidth saved). Sealed receipt SHA-256: `b4c46bcc623653f1...` (`VALID`).
2. **Cross-Format Remote Diff (`Qwen/Qwen2.5-1.5B-Instruct` BF16 Safetensors vs. `qwen2.5-1.5b-instruct-q4_k_m.gguf`):**
   - Aligned `338` canonical tensor pairs across formats in `11.71 s` on CPU (`0 MB` GPU VRAM).
   - Sampled depth-spanning `o_proj` anchors (Layers 0, 7, 14, 21): median cosine `0.99615`, median relative $L_2$ delta `8.83%`, participation ratio `575.34` to `670.89`, max top-1 delta energy `0.67%` (isotropic quantization noise, zero hidden low-rank surgery).
   - Automatic verdict: `PURE_QUANTIZATION_MATCH_VERIFIED`. Sealed receipt SHA-256: `61cb88a58b6aff7c...`.

---

## 9. Cryptographic Receipts, Limitations, and Epistemic Scope

Every scan produces a self-contained JSON receipt sealed by computing SHA-256 over canonical (`sort_keys=True`, compact) UTF-8 JSON of all non-hash fields. Running `tensor-xray verify-receipt <file.json>` verifies integrity offline with zero network calls.

### Explicit Epistemic Boundaries

Good scientific tooling states clearly what it does **not** prove:

1. **Static weights are not live benchmarks:** Weight geometry reveals *what* changed and *by how much*, not exact downstream task scores. Nonlinear interactions across attention heads, normalization layers, and autoregressive decoding still require live evaluation.
2. **Static Logit-Lens is a linear projection:** High inner product between an edited residual direction $u_j$ and unembedding rows is a fast linear interpretability probe, not a complete causal circuit proof.
3. **Not a malware scanner:** `tensor-xray` analyzes tensor mathematics and structural metadata; it is designed to complement, not replace, security tools that scan pickles or fuzz chat templates.

---

## References & Reproducibility

- **Source & CLI:** `pip install -e .` then `pytest -v` (27 pure-CPU tests, `< 1 s`).
- **Live cross-format reproduction:**
  ```bash
  tensor-xray diff Qwen/Qwen2.5-1.5B-Instruct \
    Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --max-anchors 4 --brief --out receipt.json --card-svg card.svg
  tensor-xray verify-receipt receipt.json --brief
  ```
- **Background literature:**
  1. Golub, G. H., & Van Loan, C. F. *Matrix Computations* (4th ed.). Johns Hopkins University Press, 2013. (Reduced QR factorization and singular value invariance.)
  2. Roy, O., & Vetterli, M. "The effective rank: A measure of effective dimensionality." *EUSIPCO*, 2007. (Shannon entropy effective rank.)
  3. nostalgebraist. "interpreting GPT: the logit lens." LessWrong, 2020. (Unembedding projection probing.)
  4. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." *ICLR*, 2022.
  5. Arditi, A., et al. "Refusal in Language Models Is Mediated by a Single Direction." *NeurIPS*, 2024. (Directional orthogonal projection in residual streams.)
  6. GGML / llama.cpp GGUF Specification v3 & Hugging Face Safetensors Format Specification.
