"""Regression tests for FP8 local/remote decode and BBP spectral precision.

Each test fails on the unfixed code and passes after the fix:
  * local F8_E4M3 decode without a scale tensor raised NameError (undefined LUT name)
  * remote and local FP8 paths resolved different scale-key conventions
    ('.scale' vs '_scale_inv'), so the same checkpoint decoded differently
  * svd_spectrum_summary / svd_subspace_summary rounded top_svals to 5 decimals,
    and compute_bbp_spike_metrics consumed the rounded values, zeroing small
    singular values and flipping spike detections
"""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from tensor_xray import safetensors_xray


def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Write a spec-compliant local .safetensors file with pure stdlib.

    tensors: name -> (dtype_string, shape, raw_bytes)
    """
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def _read_local_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


_FP8_CODE_ONE = 0x38  # E4M3FN bit pattern for 1.0
_UE8M0_TWO = 128  # UE8M0 bit pattern for 2.0 (2 ** (128 - 127))


def test_local_fp8_decode_without_scale_uses_e4m3fn_lut() -> None:
    codes = np.full((4, 4), _FP8_CODE_ONE, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.safetensors"
        _write_synthetic_safetensors(
            p, {"model.layers.0.self_attn.o_proj.weight": ("F8_E4M3", [4, 4], codes.tobytes())}
        )
        dstart, hdr = _read_local_header(p)
        arr, meta = safetensors_xray._decode_local_safetensors_tensor(
            str(p), dstart, hdr, "model.layers.0.self_attn.o_proj.weight"
        )
        assert arr.shape == (4, 4)
        assert np.allclose(arr, 1.0, atol=1e-6)

        res = safetensors_xray.inspect_safetensors_source(str(p), sample_anchors=1, compute_svd=False)
        samples = res["anchor_samples"]
        assert len(samples) == 1
        assert "error" not in samples[0]
        assert abs(samples[0]["frob_norm"] - 4.0) < 1e-5


def test_fp8_scale_key_conventions_decode_identically(monkeypatch) -> None:
    codes = np.full((4, 4), _FP8_CODE_ONE, dtype=np.uint8)
    scales = np.full((1, 1), _UE8M0_TWO, dtype=np.uint8)
    name = "model.layers.0.self_attn.o_proj.weight"
    stem_scale = "model.layers.0.self_attn.o_proj.scale"
    inv_scale = name + "_scale_inv"

    # Local path: both conventions must apply the scale (code 1.0 * scale 2.0 = 2.0).
    decoded = {}
    for label, scale_key in (("stem.scale", stem_scale), ("_scale_inv", inv_scale)):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.safetensors"
            _write_synthetic_safetensors(
                p,
                {
                    name: ("F8_E4M3", [4, 4], codes.tobytes()),
                    scale_key: ("F8_E8M0", [1, 1], scales.tobytes()),
                },
            )
            dstart, hdr = _read_local_header(p)
            arr, _ = safetensors_xray._decode_local_safetensors_tensor(str(p), dstart, hdr, name)
            decoded[label] = arr
    assert np.allclose(decoded["stem.scale"], 2.0, atol=1e-6)
    assert np.allclose(decoded["_scale_inv"], 2.0, atol=1e-6)
    assert np.array_equal(decoded["stem.scale"], decoded["_scale_inv"])

    # Remote path: same checkpoint bytes, both conventions, via a stubbed transport.
    for label, scale_key in (("stem.scale", stem_scale), ("_scale_inv", inv_scale)):
        hdr = {
            name: {"dtype": "F8_E4M3", "shape": [4, 4]},
            scale_key: {"dtype": "F8_E8M0", "shape": [1, 1]},
        }
        payloads = {name: codes.tobytes(), scale_key: scales.tobytes()}

        def fake_stream(repo, rev, shard, data_start, meta, _hdr=hdr, _pay=payloads):
            for key, m in _hdr.items():
                if m is meta:
                    return _pay[key]
            raise KeyError("unknown tensor meta")

        monkeypatch.setattr(safetensors_xray, "stream_tensor_raw", fake_stream)
        arr, extra = safetensors_xray.decode_safetensors_tensor(
            "org/repo", "main", "shard.safetensors", 0, hdr, name
        )
        assert extra.get("scale_tensor") == scale_key
        assert np.allclose(arr, 2.0, atol=1e-6)


def test_bbp_spike_metrics_use_unrounded_singular_values() -> None:
    # 1D summary must not round the norm away (1e-7 rounds to 0.0 at 5 decimals).
    svd_1d = safetensors_xray.svd_spectrum_summary(np.array([1e-7], dtype=np.float32))
    assert svd_1d["top_svals"][0] > 0.0

    # Exact diagonal delta: sigma = [1.0, 1e-6, ...]. True s1/s2 = 1e6 (a massive
    # spike); 5-decimal rounding zeroes sigma_2 and hides it.
    delta = np.diag(np.concatenate(([1.0], np.full(63, 1e-6)))).astype(np.float32)
    svd = safetensors_xray.svd_spectrum_summary(delta)
    assert svd["top_svals"][1] > 0.0
    bbp = safetensors_xray.compute_bbp_spike_metrics(svd)
    assert bbp["spike_detected"]
    assert bbp["s1_over_s2"] > 1e5
    assert bbp["s1_over_bulk"] > 1e5

    # Realistic subtle rank-1 edit (sigma_1 = 0.002): float32 Gram dust sits below
    # 5e-6, so rounded top_svals collapse to a single value and the detector
    # early-returns "no spike" even though s1/s2 is in the thousands.
    rng = np.random.default_rng(20261226)
    d = 64
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    delta_r1 = (np.outer(u, v) * 0.002).astype(np.float32)
    bbp_r1 = safetensors_xray.compute_bbp_spike_metrics(
        safetensors_xray.svd_spectrum_summary(delta_r1)
    )
    assert bbp_r1["spike_detected"]
    assert bbp_r1["s1_over_s2"] >= 2.2
    assert bbp_r1["s1_over_bulk"] >= 2.5
