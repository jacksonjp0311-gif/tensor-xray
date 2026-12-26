"""tensor-xray: Zero-download, zero-GPU weight forensics for LLMs and AI agents."""

from __future__ import annotations

__version__ = "1.0.1"

from tensor_xray.codecs import (
    decode_bf16_bytes,
    decode_fp8_e4m3_ue8m0,
    decode_mxfp4_e2m1_ue8m0,
    ue8m0_to_float,
)
from tensor_xray.gguf_xray import (
    GGUFIndex,
    dequantize_ggml_blocks,
    diff_gguf_models,
    diff_safetensors_vs_gguf,
    gguf_to_hf_name,
    hf_to_gguf_name,
    inspect_single_gguf,
    open_gguf_index,
)
from tensor_xray.peft_xray import (
    detect_hf_artifact_format,
    exact_factored_svd_metrics,
    xray_peft_lora_hf_repo,
    xray_peft_lora_local,
)
from tensor_xray.receipts import (
    canonical_sha256,
    format_brief,
    seal_receipt,
    verify_receipt_dict,
    verify_receipt_file,
)
from tensor_xray.report import (
    generate_forensic_card_svg,
    generate_forensic_html_report,
)
from tensor_xray.safetensors_xray import (
    audit_moe_router_rows,
    auto_select_anchor_tensors,
    classify_delta_provenance,
    compute_bbp_spike_metrics,
    compute_tensor_delta_xray,
    decompose_surgery_operator,
    fingerprint_merge_and_sparsity,
    inspect_safetensors_source,
    svd_spectrum_summary,
)
from tensor_xray.subspace_xray import (
    audit_weight_delta_subspaces,
    decode_gpt2_byte_bpe_token,
    discover_tokenizer_subspaces,
    orthonormal_subspace_basis,
    run_subspace_xray_hf,
)

__all__ = [
    "__version__",
    "GGUFIndex",
    "audit_moe_router_rows",
    "audit_weight_delta_subspaces",
    "auto_select_anchor_tensors",
    "canonical_sha256",
    "classify_delta_provenance",
    "compute_bbp_spike_metrics",
    "compute_tensor_delta_xray",
    "decode_bf16_bytes",
    "decode_fp8_e4m3_ue8m0",
    "decode_gpt2_byte_bpe_token",
    "decode_mxfp4_e2m1_ue8m0",
    "decompose_surgery_operator",
    "dequantize_ggml_blocks",
    "detect_hf_artifact_format",
    "diff_gguf_models",
    "diff_safetensors_vs_gguf",
    "discover_tokenizer_subspaces",
    "exact_factored_svd_metrics",
    "fingerprint_merge_and_sparsity",
    "format_brief",
    "generate_forensic_card_svg",
    "generate_forensic_html_report",
    "gguf_to_hf_name",
    "hf_to_gguf_name",
    "inspect_safetensors_source",
    "inspect_single_gguf",
    "open_gguf_index",
    "orthonormal_subspace_basis",
    "run_subspace_xray_hf",
    "seal_receipt",
    "svd_spectrum_summary",
    "ue8m0_to_float",
    "verify_receipt_dict",
    "verify_receipt_file",
    "xray_peft_lora_hf_repo",
    "xray_peft_lora_local",
]
