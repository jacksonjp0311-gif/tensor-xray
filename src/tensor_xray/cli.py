"""Unified human- and agent-friendly CLI for tensor-xray."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tensor_xray import __version__
from tensor_xray.gguf_xray import (
    diff_gguf_models,
    diff_safetensors_vs_gguf,
    inspect_single_gguf,
)
from tensor_xray.peft_xray import (
    detect_hf_artifact_format,
    xray_peft_lora_hf_repo,
    xray_peft_lora_local,
)
from tensor_xray.receipts import format_brief, seal_receipt, verify_receipt_file
from tensor_xray.report import generate_forensic_card_svg, generate_forensic_html_report
from tensor_xray.safetensors_xray import (
    auto_select_anchor_tensors,
    classify_delta_provenance,
    compute_tensor_delta_xray,
    decode_safetensors_tensor,
    decompose_surgery_operator,
    diff_non_weight_files,
    diff_repo_shards,
    fetch_safetensors_header,
    fingerprint_merge_and_sparsity,
    hf_repo_tree,
    http_get,
    inspect_safetensors_source,
)
from tensor_xray.subspace_xray import run_subspace_xray_hf


def is_gguf_spec(spec: str, explicit_file: str = "") -> bool:
    s = (spec or "").strip()
    if explicit_file.strip().lower().endswith(".gguf"):
        return True
    if not s:
        return False
    if s.lower().endswith(".gguf"):
        return True
    p = Path(s)
    if p.exists() and p.is_dir() and any(p.glob("*.gguf")):
        return True
    return False


def _add_output_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--brief", action="store_true", help="Print compact low-token summary (recommended for AI agents)")
    sp.add_argument("--json", dest="force_json", action="store_true", help="Print full JSON receipt to stdout")
    sp.add_argument("--out", default="", help="Write SHA-256-sealed JSON receipt to path")
    sp.add_argument("--card-svg", default="", help="Write standalone dark-mode SVG forensic card to path")
    sp.add_argument("--report-html", default="", help="Write self-contained HTML+SVG forensic report to path")


def _emit_outputs(doc: dict[str, Any], args: argparse.Namespace, *, seal: bool = True) -> None:
    payload = seal_receipt(doc) if seal else doc

    if getattr(args, "out", ""):
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    svg_str: str | None = None
    if getattr(args, "card_svg", ""):
        svg_str = generate_forensic_card_svg(payload)
        cp = Path(args.card_svg)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(svg_str, encoding="utf-8")

    if getattr(args, "report_html", ""):
        rp = Path(args.report_html)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(generate_forensic_html_report(payload, svg_markup=svg_str), encoding="utf-8")

    if getattr(args, "brief", False):
        print(format_brief(payload))
        if getattr(args, "out", ""):
            print(f"receipt_saved: {args.out}")
        if getattr(args, "card_svg", ""):
            print(f"card_svg_saved: {args.card_svg}")
        if getattr(args, "report_html", ""):
            print(f"report_html_saved: {args.report_html}")
    elif getattr(args, "force_json", False) or not getattr(args, "out", ""):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_brief(payload))
        print(f"receipt_saved: {args.out}")


def cmd_detect(args: argparse.Namespace) -> int:
    doc = detect_hf_artifact_format(args.repo, revision=args.rev)
    _emit_outputs(doc, args, seal=False)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    if is_gguf_spec(args.spec, args.file):
        doc = inspect_single_gguf(
            args.spec,
            rev=args.rev,
            gguf_file=args.file,
            sample_anchors=int(args.max_anchors),
            compute_svd=not args.no_svd,
        )
    else:
        doc = inspect_safetensors_source(
            args.spec,
            rev=args.rev,
            sample_anchors=int(args.max_anchors),
            compute_svd=not args.no_svd,
        )
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    base_is_gguf = is_gguf_spec(args.base, args.base_file)
    target_is_gguf = is_gguf_spec(args.target, args.target_file)

    if base_is_gguf and target_is_gguf:
        doc = diff_gguf_models(
            args.base,
            args.target,
            base_rev=args.base_rev,
            target_rev=args.target_rev,
            base_file=args.base_file,
            target_file=args.target_file,
            tensors=list(args.tensors or []) or None,
            max_anchors=int(args.max_anchors),
            compute_svd=not args.no_svd,
            deep_decode=bool(args.deep_decode),
            logit_lens_dirs=int(args.logit_lens_dirs),
        )
        _emit_outputs(doc, args, seal=True)
        return 0

    if target_is_gguf and not base_is_gguf:
        doc = diff_safetensors_vs_gguf(
            args.base,
            args.target,
            base_rev=args.base_rev,
            target_rev=args.target_rev,
            target_file=args.target_file,
            tensors=list(args.tensors or []) or None,
            max_anchors=int(args.max_anchors),
            compute_svd=not args.no_svd,
            deep_decode=bool(args.deep_decode),
        )
        _emit_outputs(doc, args, seal=True)
        return 0

    if base_is_gguf and not target_is_gguf:
        print(
            "Error: For cross-format diff, pass the Safetensors repo as BASE and the GGUF spec as TARGET.",
            file=sys.stderr,
        )
        return 2

    # Safetensors vs Safetensors (remote HF HTTP Range)
    b_tree = hf_repo_tree(args.base, args.base_rev)
    t_tree = hf_repo_tree(args.target, args.target_rev)
    shard_diff = diff_repo_shards(b_tree, t_tree)
    non_w = diff_non_weight_files(args.base, args.base_rev, args.target, args.target_rev, b_tree, t_tree)

    tensor_results: list[dict[str, Any]] = []
    req_tensors = list(args.tensors or [])
    if req_tensors or args.auto_anchors:
        idx_b = json.loads(
            http_get(f"https://huggingface.co/{args.base}/resolve/{args.base_rev}/model.safetensors.index.json").decode()
        )["weight_map"]
        idx_t = json.loads(
            http_get(f"https://huggingface.co/{args.target}/resolve/{args.target_rev}/model.safetensors.index.json").decode()
        )["weight_map"]
        if args.auto_anchors and not req_tensors:
            req_tensors = auto_select_anchor_tensors(idx_b, idx_t, max_anchors=int(args.max_anchors))
        hdr_cache: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}
        for tname in req_tensors:
            sb, st = idx_b[tname], idx_t[tname]
            for repo, rev, sh in ((args.base, args.base_rev, sb), (args.target, args.target_rev, st)):
                if (repo, rev, sh) not in hdr_cache:
                    hdr_cache[(repo, rev, sh)] = fetch_safetensors_header(repo, rev, sh)
            bs, bh = hdr_cache[(args.base, args.base_rev, sb)]
            ts, th = hdr_cache[(args.target, args.target_rev, st)]
            wb, bm = decode_safetensors_tensor(args.base, args.base_rev, sb, bs, bh, tname)
            wt, tm = decode_safetensors_tensor(args.target, args.target_rev, st, ts, th, tname)
            r = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=not args.no_svd)
            r["tensor"] = tname
            if args.deep_decode and wb.ndim == 2 and (not r.get("byte_identical")):
                op_d = decompose_surgery_operator(wb, wt, n_dirs=12)
                r["surgery_operator"] = {k: v for k, v in op_d.items() if k != "u_top"}
                r["merge_fingerprint"] = fingerprint_merge_and_sparsity(wb, wt)
            tensor_results.append(r)

    provenance = classify_delta_provenance(shard_diff, non_w, tensor_results)
    doc = {
        "schema_version": "tensor_xray.safetensors_diff.v1",
        "base": f"{args.base}@{args.base_rev}",
        "target": f"{args.target}@{args.target_rev}",
        "provenance_verdict": provenance,
        "shard_diff": shard_diff,
        "non_weight_diff": {k: v for k, v in non_w.items() if k != "records"},
        "tensors": tensor_results,
    }
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_peft(args: argparse.Namespace) -> int:
    p = Path(args.spec)
    if p.exists():
        doc = xray_peft_lora_local(p, max_pairs_to_xray=int(args.max_pairs))
    else:
        doc = xray_peft_lora_hf_repo(args.spec, revision=args.rev, max_pairs_to_xray=int(args.max_pairs))
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_subspace(args: argparse.Namespace) -> int:
    doc = run_subspace_xray_hf(
        args.base,
        args.target,
        base_rev=args.base_rev,
        target_rev=args.target_rev,
        tensors=list(args.tensors or []) or None,
        decode_concepts=bool(args.decode_concepts),
        top_k_concepts=int(args.top_k_concepts),
    )
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_verify_receipt(args: argparse.Namespace) -> int:
    res = verify_receipt_file(args.receipt)
    if args.brief:
        status = "VALID" if res["valid"] else "INVALID"
        print(f"tensor-xray verify-receipt | {status} | {res.get('schema_version')} | {res.get('recorded_sha256', '')[:16]}...")
        if not res["valid"]:
            print(f"reason: {res['reason']}")
    else:
        print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensor-xray",
        description="Zero-download, zero-GPU weight forensics for LLMs and AI agents (Safetensors, GGUF, PEFT/LoRA, Logit-Lens).",
    )
    parser.add_argument("--version", action="version", version=f"tensor-xray {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # detect
    sp_det = sub.add_parser("detect", help="Zero-download HF repo format auto-detection (SAFETENSORS / GGUF / PEFT_LORA)")
    sp_det.add_argument("repo", help="Hugging Face repo ID (owner/name)")
    sp_det.add_argument("--rev", default="main", help="Git revision or commit SHA")
    _add_output_flags(sp_det)
    sp_det.set_defaults(func=cmd_detect)

    # inspect
    sp_ins = sub.add_parser("inspect", help="Inspect a single GGUF or Safetensors checkpoint (local or remote HF)")
    sp_ins.add_argument("spec", help="Local .gguf/.safetensors/dir, HTTPS URL, HF repo, or owner/repo:file.gguf")
    sp_ins.add_argument("--rev", default="main", help="HF git revision")
    sp_ins.add_argument("--file", default="", help="Explicit GGUF filename inside HF repo")
    sp_ins.add_argument("--max-anchors", type=int, default=4, help="Number of depth-spanning anchor tensors to sample (default 4)")
    sp_ins.add_argument("--no-svd", action="store_true", help="Skip SVD on sampled anchors for fastest scan")
    _add_output_flags(sp_ins)
    sp_ins.set_defaults(func=cmd_inspect)

    # diff
    sp_dif = sub.add_parser("diff", help="Diff Safetensors<->Safetensors, GGUF<->GGUF, or Cross-Format Safetensors->GGUF")
    sp_dif.add_argument("base", help="Base checkpoint (HF repo, local .gguf/dir, URL, or owner/repo:file.gguf)")
    sp_dif.add_argument("target", help="Target checkpoint (HF repo, local .gguf/dir, URL, or owner/repo:file.gguf)")
    sp_dif.add_argument("--base-rev", default="main", help="Base HF git revision")
    sp_dif.add_argument("--target-rev", default="main", help="Target HF git revision")
    sp_dif.add_argument("--base-file", default="", help="Optional GGUF filename inside BASE HF repo")
    sp_dif.add_argument("--target-file", default="", help="Optional GGUF filename inside TARGET HF repo")
    sp_dif.add_argument("--tensors", nargs="*", default=[], help="Explicit tensor names (HF or GGUF) to stream and diff")
    sp_dif.add_argument("--auto-anchors", action="store_true", help="Automatically select depth-spanning anchor tensors")
    sp_dif.add_argument("--max-anchors", type=int, default=6, help="Max tensors for anchor sampling (default 6)")
    sp_dif.add_argument("--no-svd", action="store_true", help="Skip SVD on streamed deltas")
    sp_dif.add_argument("--deep-decode", action="store_true", help="Recover surgery operator alpha/R^2 and merge/sparsity fingerprint")
    sp_dif.add_argument("--logit-lens-dirs", type=int, default=0, help="GGUF diff: decode top-K delta directions via embedded lm_head + vocab")
    _add_output_flags(sp_dif)
    sp_dif.set_defaults(func=cmd_diff)

    # peft
    sp_peft = sub.add_parser("peft", help="Exact thin-QR SVD MRI of a remote HF or local PEFT/LoRA adapter (< 1 ms CPU)")
    sp_peft.add_argument("spec", help="HF PEFT repo ID (owner/name) or local adapter directory / .safetensors file")
    sp_peft.add_argument("--rev", default="main", help="HF git revision")
    sp_peft.add_argument("--max-pairs", type=int, default=24, help="Max (lora_A, lora_B) pairs to scan across depth (default 24)")
    _add_output_flags(sp_peft)
    sp_peft.set_defaults(func=cmd_peft)

    # subspace
    sp_sub = sub.add_parser("subspace", help="Protected-subspace leak, FP8/MXFP4 re-injection attribution, and Logit-Lens")
    sp_sub.add_argument("base", help="Base HF Safetensors repo")
    sp_sub.add_argument("target", help="Target HF Safetensors repo")
    sp_sub.add_argument("--base-rev", default="main", help="Base HF git revision")
    sp_sub.add_argument("--target-rev", default="main", help="Target HF git revision")
    sp_sub.add_argument("--tensors", nargs="*", default=[], help="Specific tensor names to audit")
    sp_sub.add_argument("--decode-concepts", action="store_true", help="Stream full lm_head for zero-inference Logit-Lens readout")
    sp_sub.add_argument("--top-k-concepts", type=int, default=20, help="Top-K positive/negative tokens per direction (default 20)")
    _add_output_flags(sp_sub)
    sp_sub.set_defaults(func=cmd_subspace)

    # verify-receipt
    sp_ver = sub.add_parser("verify-receipt", help="Verify the canonical SHA-256 integrity seal of a JSON receipt offline")
    sp_ver.add_argument("receipt", help="Path to saved tensor-xray JSON receipt")
    sp_ver.add_argument("--brief", action="store_true", help="Compact one-line status output")
    sp_ver.set_defaults(func=cmd_verify_receipt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
