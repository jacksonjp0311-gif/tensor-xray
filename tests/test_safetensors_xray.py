"""Pure-CPU unit tests for tensor_xray.safetensors_xray and tensor_xray.codecs."""

from __future__ import annotations

import json
import struct
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from tensor_xray import codecs, report, safetensors_xray


def _write_synthetic_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a spec-compliant local .safetensors file with pure stdlib + numpy."""
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        if arr.dtype == np.float32:
            dt = "F32"
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif arr.dtype == np.float16:
            dt = "F16"
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raise ValueError(f"Unsupported test dtype: {arr.dtype}")
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def test_bf16_decode_exact() -> None:
    vals = np.array([0.0, 1.0, -2.5, 0.125], dtype=np.float32)
    u32 = vals.view(np.uint32)
    bf16_raw = (u32 >> 16).astype("<u2").tobytes()
    decoded_a = safetensors_xray.decode_bf16_bytes(bf16_raw, (2, 2))
    decoded_b = codecs.decode_bf16_bytes(bf16_raw, (2, 2))
    assert decoded_a.shape == (2, 2)
    assert np.allclose(decoded_a, vals.reshape(2, 2), atol=1e-6)
    assert np.allclose(decoded_b, vals.reshape(2, 2), atol=1e-6)


def test_fp8_ue8m0_block_decode_exact() -> None:
    codes = np.full((32, 64), 0x38, dtype=np.uint8)
    scales = np.array([[127, 128]], dtype=np.uint8)
    w1 = safetensors_xray.decode_fp8_ue8m0_block(codes, scales, block_size=32)
    w2 = codecs.decode_fp8_e4m3_ue8m0(codes, scales, block_size=32)
    assert w1.shape == (32, 64)
    assert np.allclose(w1[:, :32], 1.0, atol=1e-6)
    assert np.allclose(w1[:, 32:], 2.0, atol=1e-6)
    assert np.allclose(w1, w2, atol=1e-6)


def test_mxfp4_ue8m0_block_decode_exact() -> None:
    # Pack two E2M1 nibbles per byte: lo=0x2 (+1.0), hi=0xE (-4.0) => byte 0xE2
    packed = np.full((2, 32), 0xE2, dtype=np.uint8)
    scales = np.array([[127, 128], [126, 127]], dtype=np.uint8)
    w, nibbles = safetensors_xray.decode_mxfp4_ue8m0_block(packed, scales, group_size=32)
    w_codec = codecs.decode_mxfp4_e2m1_ue8m0(packed, scales, group_size=32)
    assert w.shape == (2, 64)
    assert nibbles.shape == (2, 64)
    assert np.allclose(w, w_codec, atol=1e-6)
    assert np.allclose(w[0, 0:32:2], 1.0, atol=1e-6)
    assert np.allclose(w[0, 1:32:2], -4.0, atol=1e-6)
    assert np.allclose(w[0, 32:64:2], 2.0, atol=1e-6)
    assert np.allclose(w[0, 33:64:2], -8.0, atol=1e-6)
    assert np.allclose(w[1, 0:32:2], 0.5, atol=1e-6)
    assert np.allclose(w[1, 1:32:2], -2.0, atol=1e-6)


def test_svd_distinguishes_rank1_vs_full_rank_delta() -> None:
    rng = np.random.default_rng(7)
    base = rng.standard_normal((48, 64)).astype(np.float32)

    u = rng.standard_normal((48, 1)).astype(np.float32)
    v = rng.standard_normal((1, 64)).astype(np.float32)
    rank1_target = base + 0.5 * (u @ v)
    r1 = safetensors_xray.compute_tensor_delta_xray(base, rank1_target, compute_svd=True)
    assert abs(r1["svd_delta_w"]["participation_ratio"] - 1.0) < 1e-3
    assert r1["svd_delta_w"]["k95"] == 1

    full_target = base + 0.1 * rng.standard_normal((48, 64)).astype(np.float32)
    rf = safetensors_xray.compute_tensor_delta_xray(base, full_target, compute_svd=True)
    assert rf["svd_delta_w"]["participation_ratio"] > 20.0
    assert rf["svd_delta_w"]["k95"] > 25


def test_provenance_classifier_all_five_classes_and_reports() -> None:
    c1 = safetensors_xray.classify_delta_provenance({"total_shards": 4, "changed_shards": 0}, {"n_changed": 0}, [])
    assert c1["classification"] == "IDENTICAL_MIRROR"

    c2 = safetensors_xray.classify_delta_provenance({"total_shards": 4, "changed_shards": 0}, {"n_changed": 2}, [])
    assert c2["classification"] == "WRAPPER_OR_TEMPLATE_ONLY"

    c3 = safetensors_xray.classify_delta_provenance(
        {"total_shards": 48, "changed_shards": 26},
        {"n_changed": 0},
        [{"byte_identical": False, "svd_delta_w": {"frob_norm": 8.0, "pr_over_dim": 0.00024, "top1_energy_frac": 0.90, "k95": 1}}],
    )
    assert c3["classification"] == "SURGICAL_LOW_RANK_EDIT"

    c4 = safetensors_xray.classify_delta_provenance(
        {"total_shards": 4, "changed_shards": 4},
        {"n_changed": 0},
        [{"byte_identical": False, "svd_delta_w": {"frob_norm": 2.0, "pr_over_dim": 0.03, "top1_energy_frac": 0.08, "k95": 32}}],
    )
    assert c4["classification"] == "LORA_OR_ADAPTER_MERGE"

    c5 = safetensors_xray.classify_delta_provenance(
        {"total_shards": 48, "changed_shards": 48},
        {"n_changed": 4},
        [{"byte_identical": False, "svd_delta_w": {"frob_norm": 17.0, "pr_over_dim": 0.55, "top1_energy_frac": 0.0015, "k95": 3667}}],
    )
    assert c5["classification"] == "FULL_RANK_CONTINUAL_TRAINING"

    wm = {f"model.layers.{i}.self_attn.o_proj.weight": "s1" for i in range(28)}
    wm.update({f"model.layers.{i}.self_attn.q_proj.weight": "s1" for i in range(28)})
    anchors = safetensors_xray.auto_select_anchor_tensors(wm, wm, max_anchors=6)
    assert len(anchors) == 6
    assert "model.layers.0.self_attn.o_proj.weight" in anchors
    assert "model.layers.27.self_attn.o_proj.weight" in anchors

    doc = {
        "schema_version": "tensor_xray.safetensors_diff.v1",
        "base": "org/base",
        "target": "org/target",
        "provenance_verdict": c5,
        "shard_diff": {"total_shards": 4, "changed_shards": 4, "changed_gib": 14.2, "identical_shards": 0, "identical_gib": 0.0},
        "non_weight_diff": {"n_shared_non_weight": 5, "n_changed": 1, "changed_files": ["config.json"]},
        "tensors": [
            {
                "tensor": "model.layers.0.self_attn.o_proj.weight",
                "dtype": "BF16",
                "shape": [64, 64],
                "rel_l2_delta": 0.02,
                "cosine": 0.999,
                "byte_identical": False,
                "svd_delta_w": {
                    "frob_norm": 1.0,
                    "min_dim": 64,
                    "participation_ratio": 30.0,
                    "pr_over_dim": 0.47,
                    "k95": 52,
                    "top1_energy_frac": 0.02,
                },
            }
        ],
        "sha256": "abc123def4567890",
    }
    svg_legacy = safetensors_xray.generate_xray_svg(doc)
    ET.fromstring(svg_legacy)
    svg_card = report.generate_forensic_card_svg(doc)
    ET.fromstring(svg_card)
    html_doc = report.generate_forensic_html_report(doc, svg_markup=svg_card)
    assert "FULL_RANK_CONTINUAL_TRAINING" in html_doc


def test_local_safetensors_inspect() -> None:
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.safetensors"
        _write_synthetic_safetensors(
            p,
            {
                "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((32, 32)).astype(np.float32),
                "model.layers.1.mlp.down_proj.weight": rng.standard_normal((32, 64)).astype(np.float16),
            },
        )
        res = safetensors_xray.inspect_safetensors_source(str(p), sample_anchors=2, compute_svd=True)
        assert res["schema_version"] == "tensor_xray.safetensors_inspect.v1"
        assert res["mode"] == "local"
        assert res["summary"]["n_shards"] == 1
        assert res["summary"]["n_tensors"] == 2
        assert res["summary"]["total_params"] == (32 * 32 + 32 * 64)
        assert len(res["anchor_samples"]) == 2
        assert "svd" in res["anchor_samples"][0]


def test_resharded_repo_classifies_from_streamed_tensors_not_wrapper() -> None:
    # 5 shards -> 4 shards yields changed_shards=0 but added_shards=4, removed_shards=5
    sd = {"total_shards": 9, "changed_shards": 0, "added_shards": 4, "removed_shards": 5}
    nwd = {"n_changed": 7}
    # Without streamed tensors, must warn that resharded weights need tensor probe
    c_no_t = safetensors_xray.classify_delta_provenance(sd, nwd, [])
    assert c_no_t["classification"] == "RESHARDED_WEIGHTS_NEED_TENSOR_PROBE"
    # With streamed rank-1 abliterated tensor, must nail SURGICAL_LOW_RANK_EDIT
    c_ablit = safetensors_xray.classify_delta_provenance(
        sd,
        nwd,
        [{"byte_identical": False, "svd_delta_w": {"frob_norm": 1.17, "pr_over_dim": 0.00028, "top1_energy_frac": 0.993, "k95": 1}}],
    )
    assert c_ablit["classification"] == "SURGICAL_LOW_RANK_EDIT"

