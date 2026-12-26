"""Canonical SHA-256 receipt sealing, offline verification, and agent-friendly brief formatting."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 digest of any JSON-serializable payload."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def seal_receipt(doc: dict[str, Any], *, stamp_utc: bool = True) -> dict[str, Any]:
    """Attach canonical UTC timestamp (optional) and deterministic sha256 digest to a receipt."""
    out = {k: v for k, v in doc.items() if k != "sha256"}
    if stamp_utc and not out.get("timestamp_utc"):
        out["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    out["sha256"] = canonical_sha256(out)
    return out


def verify_receipt_dict(doc: dict[str, Any]) -> dict[str, Any]:
    """Verify the canonical SHA-256 seal of a tensor-xray receipt payload."""
    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt JSON root is not an object."}

    hash_key = None
    for candidate in ("sha256", "canonical_sha256"):
        if isinstance(doc.get(candidate), str) and doc.get(candidate):
            hash_key = candidate
            break

    if hash_key is None:
        return {"valid": False, "reason": "Missing sha256 or canonical_sha256 field."}

    recorded = str(doc[hash_key]).strip().lower()
    body = {k: v for k, v in doc.items() if k != hash_key}
    computed = canonical_sha256(body)
    valid = recorded == computed
    return {
        "valid": valid,
        "hash_field": hash_key,
        "schema_version": doc.get("schema_version", "unknown"),
        "recorded_sha256": recorded,
        "computed_sha256": computed,
        "reason": "OK" if valid else "SHA-256 mismatch: receipt payload was modified after sealing.",
    }


def verify_receipt_file(path: str | Path) -> dict[str, Any]:
    """Load and verify a JSON receipt file from disk."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    res = verify_receipt_dict(raw)
    res["path"] = str(p)
    return res


def format_brief(doc: dict[str, Any]) -> str:
    """
    Render a compact, low-token plain-text forensic summary for CLI humans and AI agents.
    Designed to keep agent context windows clean while preserving every high-signal number.
    """
    schema = str(doc.get("schema_version", ""))
    sha = str(doc.get("sha256") or doc.get("canonical_sha256") or "")[:16]

    # 1. Format detection
    if "format" in doc and "repo_id" in doc and not schema:
        lines = [
            f"tensor-xray detect | {doc.get('repo_id')}@{doc.get('revision', 'main')}",
            f"format: {doc.get('format')} | files: {doc.get('n_files', 0)} | total_gib: {round(float(doc.get('total_repo_bytes', 0)) / (1024**3), 3)}",
        ]
        if doc.get("gguf_files"):
            sample = ", ".join(doc["gguf_files"][:4])
            more = f" (+{len(doc['gguf_files']) - 4} more)" if len(doc["gguf_files"]) > 4 else ""
            lines.append(f"gguf_files: {sample}{more}")
        if doc.get("safetensors_files"):
            lines.append(f"safetensors_files: {len(doc['safetensors_files'])} shard(s)")
        return "\n".join(lines)

    # 2. Single GGUF inspect
    if "gguf_inspect" in schema or "gguf_xray_inspect" in schema:
        sm = doc.get("summary", {})
        src_lbl = sm.get("source") or (doc.get("source") or {}).get("spec", "unknown")
        qbrk = sm.get("quant_breakdown") or {}
        if qbrk:
            qmix = ", ".join(f"{k}:{v.get('tensors', 0)}({v.get('param_share_pct', 0)}%)" for k, v in list(qbrk.items())[:5])
        else:
            qmix = ", ".join(f"{k}:{v}" for k, v in list((sm.get("quant_mix_by_tensors") or {}).items())[:5])
        anchors = doc.get("anchor_profiles") or doc.get("anchor_samples") or []
        bytes_read = int(sm.get("header_bytes_fetched", 0)) + sum(int(a.get("raw_bytes", 0)) for a in anchors)
        lines = [
            f"tensor-xray inspect (GGUF) | {src_lbl}",
            f"arch: {sm.get('architecture')} | layers: {sm.get('block_count')} | dim: {sm.get('embedding_length')} | vocab: {sm.get('vocab_size')}",
            f"params: {sm.get('total_params_b')}B | tensors: {sm.get('n_tensors')} | shards: {sm.get('n_shards')} | bpw: {sm.get('effective_bpw')} | bytes_read: {bytes_read:,}",
            f"quant_mix: {qmix}",
        ]
        for a in anchors[:4]:
            svd = a.get("svd") or {}
            lines.append(
                f"  anchor {a.get('tensor')} [{a.get('ggml_type')} {a.get('shape')}]"
                f" frob={float(a.get('frob_norm', 0)):.3f} PR={svd.get('participation_ratio', '-')}"
            )
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    # 3. Single Safetensors inspect
    if "safetensors_inspect" in schema or "safetensors_xray_inspect" in schema:
        sm = doc.get("summary", {})
        dmix = ", ".join(f"{k}:{v}" for k, v in list((sm.get("dtype_mix") or {}).items())[:5])
        lines = [
            f"tensor-xray inspect (Safetensors) | {doc.get('source', 'unknown')}",
            f"shards: {sm.get('n_shards')} | tensors: {sm.get('n_tensors')} | params: {sm.get('total_params_b')}B | weight_gib: {sm.get('total_weight_gib')}",
            f"dtype_mix: {dmix}",
        ]
        for a in (doc.get("anchor_samples") or [])[:4]:
            svd = a.get("svd") or {}
            lines.append(
                f"  anchor {a.get('tensor')} [{a.get('dtype')} {a.get('shape')}]"
                f" frob={a.get('frob_norm', 0):.3f} PR={svd.get('participation_ratio', '-')}"
            )
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    # 4. PEFT/LoRA QR-SVD
    if "peft" in schema:
        sm = doc.get("summary", {})
        lines = [
            f"tensor-xray peft | {doc.get('repo_id', doc.get('source', 'local'))} (base: {doc.get('base_model_name_or_path', 'unknown')})",
            f"rank: r={doc.get('r')} alpha={doc.get('lora_alpha')} (scale={doc.get('effective_scale')}) | pairs_total: {doc.get('total_lora_pairs_in_adapter')} | scanned: {doc.get('pairs_xrayed')}",
            f"mean_eff_rank: {sm.get('mean_effective_shannon_rank')} ({sm.get('mean_rank_utilization_pct')}%) | mean_top1_energy: {round(float(sm.get('mean_top1_energy_share', 0)) * 100, 2)}% | mean_frob: {sm.get('mean_frobenius_norm')} | bytes_read: {doc.get('bytes_fetched', 0):,}",
        ]
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    # 5. Subspace leak + quantization re-injection audit
    if "subspace_audit" in schema:
        lines = [
            f"tensor-xray subspace | {doc.get('base_repo')} -> {doc.get('target_repo')}",
            f"lm_head: {doc.get('lm_head_key')} | bytes_read: {doc.get('total_bytes_fetched', 0):,} | elapsed_s: {doc.get('elapsed_s', 0)}",
        ]
        for tname, rep in list((doc.get("tensors") or {}).items())[:6]:
            svd = rep.get("svd") or {}
            op = rep.get("blind_surgery_operator") or {}
            leaks = rep.get("subspace_leaks") or {}
            leak_parts = []
            for sname, lv in list(leaks.items())[:3]:
                leak_parts.append(f"{sname}:leak={lv.get('deployed_leak_frob', 0):.4f}(qnoise={lv.get('quant_noise_share_of_leak_pct', 0):.1f}%)")
            lines.append(
                f"  {tname} | top1={round(float(svd.get('top1_energy_frac', 0))*100, 1)}% PR={svd.get('participation_ratio', 0):.2f} alpha_eff={op.get('alpha_eff_est', 0):.3f} | "
                + "; ".join(leak_parts)
            )
        ll = doc.get("zero_inference_logit_lens")
        if isinstance(ll, dict) and ll.get("directions"):
            d0 = ll["directions"][0]
            pos = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_positive") or [])[:5])
            neg = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_negative") or [])[:5])
            lines.append(f"  logit_lens[d0] +[{pos}] | -[{neg}]")
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    # 6. Diff receipts (Safetensors vs Safetensors, GGUF vs GGUF, Cross-Format)
    prov = doc.get("provenance_verdict")
    verdict = (prov.get("classification") if isinstance(prov, dict) else None) or doc.get("verdict", "UNKNOWN")
    base_label = (
        doc.get("base")
        or doc.get("base_repo")
        or (doc.get("base_summary") or {}).get("source")
        or (doc.get("base_source") or {}).get("spec")
        or "base"
    )
    target_label = (
        doc.get("target")
        or (doc.get("target_summary") or {}).get("source")
        or (doc.get("target_source") or {}).get("spec")
        or "target"
    )
    lines = [
        f"tensor-xray diff | {base_label} -> {target_label}",
        f"verdict: {verdict}",
    ]
    if isinstance(prov, dict) and prov.get("summary"):
        lines.append(f"summary: {prov['summary']}")
    sd = doc.get("shard_diff")
    if isinstance(sd, dict):
        lines.append(
            f"shards_changed: {sd.get('changed_shards', 0)}/{sd.get('total_shards', 0)} ({sd.get('changed_gib', 0)} GiB) | "
            f"non_weight_changed: {(doc.get('non_weight_diff') or {}).get('n_changed', 0)}"
        )
    if doc.get("aligned_tensor_count") is not None:
        bbp_part = ""
        if doc.get("max_bbp_s1_over_bulk") is not None:
            bbp_part = f" | max_bbp_s1/bulk: {doc.get('max_bbp_s1_over_bulk')}"
        lines.append(
            f"aligned_tensors: {doc.get('aligned_tensor_count')} | median_cos: {doc.get('median_cosine')} | "
            f"median_rel_l2: {round(float(doc.get('median_rel_frob_delta', 0.0))*100, 2)}%{bbp_part} | elapsed_s: {doc.get('elapsed_seconds', 0)}"
        )
    elif doc.get("elapsed_seconds") is not None:
        cd = doc.get("catalog_diff") or {}
        lines.append(
            f"shared_tensors: {cd.get('shared_tensors', len(doc.get('tensors') or []))} | "
            f"quant_changed: {cd.get('quant_type_changed_count', 0)} | elapsed_s: {doc.get('elapsed_seconds', 0)}"
        )

    for t in (doc.get("tensors") or [])[:6]:
        if not isinstance(t, dict):
            continue
        tname = t.get("tensor") or t.get("gguf_tensor") or t.get("hf_tensor") or "?"
        rel_pct = float(t.get("rel_l2_delta", 0.0)) * 100.0
        cos = float(t.get("cosine", 1.0))
        sw = t.get("svd_delta_w") or {}
        op = t.get("surgery_operator") or {}
        if op:
            sa = op.get("signal_alpha", op.get("top8_median_alpha"))
            sr = op.get("signal_r2_projection", op.get("top8_median_r2_projection"))
            op_tag = f" op={op.get('operator_class')}(alpha={sa},R2={sr})"
        else:
            op_tag = ""
        lines.append(
            f"  {tname} | rel_l2={rel_pct:.2f}% cos={cos:.5f} PR={sw.get('participation_ratio', '-')} top1={round(float(sw.get('top1_energy_frac', 0))*100, 1)}%{op_tag}"
        )

    ll = doc.get("static_logit_lens")
    if isinstance(ll, dict) and ll.get("directions"):
        d0 = ll["directions"][0]
        pos = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_positive") or [])[:5])
        neg = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_negative") or [])[:5])
        lines.append(f"  logit_lens[d0] +[{pos}] | -[{neg}]")

    if sha:
        lines.append(f"sha256: {sha}...")
    return "\n".join(lines)
