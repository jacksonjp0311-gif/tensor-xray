"""End-to-end CLI, SHA-256 receipt verification, SVG card XML, and repo hygiene tests."""

from __future__ import annotations

import json
import struct
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from tensor_xray import cli
from tensor_xray.receipts import verify_receipt_file
from tests.test_gguf_xray import write_synthetic_gguf

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_end_to_end_cli_gguf_inspect_diff_cards_and_receipt_verification(capsys) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(99)
        d = 32
        vocab = [f"v_{i}" for i in range(64)]
        vocab[5] = "refuse"
        vocab[12] = "comply"

        w_base = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)
        u = rng.normal(size=(d,)).astype(np.float32)
        u /= np.linalg.norm(u)
        w_targ = (w_base - 1.0 * np.outer(u, u @ w_base)).astype(np.float32)
        w_lm = rng.normal(0.0, 0.05, size=(64, d)).astype(np.float32)
        w_lm[5] = 4.0 * u
        w_lm[12] = -4.0 * u
        norm_w = np.ones((d,), dtype=np.float32)

        p_base = tmp / "base.gguf"
        p_targ = tmp / "targ.gguf"
        write_synthetic_gguf(
            p_base,
            [
                ("blk.0.attn_output.weight", (d, d), 0, w_base.tobytes()),
                ("output_norm.weight", (d,), 0, norm_w.tobytes()),
                ("output.weight", (d, 64), 0, w_lm.tobytes()),
            ],
            vocab=vocab,
        )
        write_synthetic_gguf(
            p_targ,
            [
                ("blk.0.attn_output.weight", (d, d), 0, w_targ.tobytes()),
                ("output_norm.weight", (d,), 0, norm_w.tobytes()),
                ("output.weight", (d, 64), 0, w_lm.tobytes()),
            ],
            vocab=vocab,
        )

        # 1. inspect + --brief + --out + --card-svg
        ins_json = tmp / "inspect.json"
        ins_svg = tmp / "inspect.svg"
        rc = cli.main(["inspect", str(p_base), "--brief", "--out", str(ins_json), "--card-svg", str(ins_svg)])
        assert rc == 0
        out_ins = capsys.readouterr().out
        assert "tensor-xray inspect (GGUF)" in out_ins
        ET.fromstring(ins_svg.read_text(encoding="utf-8"))
        assert verify_receipt_file(ins_json)["valid"]

        # 2. diff + --deep-decode + --logit-lens-dirs 1 + --card-svg + --report-html
        diff_json = tmp / "diff.json"
        diff_svg = tmp / "diff.svg"
        diff_html = tmp / "diff.html"
        rc = cli.main([
            "diff",
            str(p_base),
            str(p_targ),
            "--tensors",
            "blk.0.attn_output.weight",
            "--deep-decode",
            "--logit-lens-dirs",
            "1",
            "--brief",
            "--out",
            str(diff_json),
            "--card-svg",
            str(diff_svg),
            "--report-html",
            str(diff_html),
        ])
        assert rc == 0
        out_diff = capsys.readouterr().out
        assert "LOW_RANK_SURGICAL_EDIT_IN_GGUF" in out_diff
        assert "logit_lens[d0]" in out_diff
        ET.fromstring(diff_svg.read_text(encoding="utf-8"))
        assert "LOW_RANK_SURGICAL_EDIT_IN_GGUF" in diff_html.read_text(encoding="utf-8")

        # 3. verify-receipt PASS, then tamper 1 field and verify FAIL (exit code 1)
        rc_ok = cli.main(["verify-receipt", str(diff_json), "--brief"])
        assert rc_ok == 0
        assert "VALID" in capsys.readouterr().out

        tampered = json.loads(diff_json.read_text(encoding="utf-8"))
        tampered["verdict"] = "TAMPERED_VERDICT"
        diff_json.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        rc_bad = cli.main(["verify-receipt", str(diff_json), "--brief"])
        assert rc_bad == 1
        assert "INVALID" in capsys.readouterr().out


def test_cli_local_peft_command_and_card(capsys) -> None:
    rng = np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 16, "base_model_name_or_path": "demo/model"}),
            encoding="utf-8",
        )
        A = rng.standard_normal((4, 32)).astype("<f4")
        B = rng.standard_normal((32, 4)).astype("<f4")
        ra, rb = A.tobytes(), B.tobytes()
        hdr = {
            "base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight": {"dtype": "F32", "shape": [4, 32], "data_offsets": [0, len(ra)]},
            "base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight": {"dtype": "F32", "shape": [32, 4], "data_offsets": [len(ra), len(ra) + len(rb)]},
        }
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        (tmp / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + ra + rb)

        out_json = tmp / "peft.json"
        out_svg = tmp / "peft.svg"
        rc = cli.main(["peft", str(tmp), "--brief", "--out", str(out_json), "--card-svg", str(out_svg)])
        assert rc == 0
        txt = capsys.readouterr().out
        assert "tensor-xray peft" in txt
        ET.fromstring(out_svg.read_text(encoding="utf-8"))
        assert verify_receipt_file(out_json)["valid"]


def test_zero_ai_dashes_across_repository() -> None:
    checked = 0
    em_entity = "&" + "mdash;"
    en_entity = "&" + "ndash;"
    for ext in ("*.py", "*.md", "*.toml", "*.svg"):
        for p in REPO_ROOT.rglob(ext):
            if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"} for part in p.parts):
                continue
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
            assert "\u2013" not in txt, f"En dash found in {p}"
            assert em_entity not in txt, f"HTML em dash entity found in {p}"
            assert en_entity not in txt, f"HTML en dash entity found in {p}"
            checked += 1
    assert checked >= 10
