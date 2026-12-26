"""Publication-grade dark-mode SVG forensic cards and self-contained HTML reports for tensor-xray."""

from __future__ import annotations

import html as _html
from typing import Any


def _short_tensor(name: str, max_len: int = 28) -> str:
    s = (
        str(name)
        .replace("model.layers.", "L")
        .replace("layers.", "L")
        .replace("blk.", "L")
        .replace(".self_attn.", ".attn.")
        .replace(".weight", "")
    )
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _badge_color(verdict: str) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for a verdict badge."""
    v = str(verdict).upper()
    if "IDENTICAL" in v:
        return ("#065f46", "#d1fae5")
    if "SURGICAL" in v or "LOW_RANK" in v or "SUBTLE" in v or "ABLITERAT" in v:
        return ("#9f1239", "#ffe4e6")
    if "LORA" in v or "ADAPTER" in v or "PEFT" in v:
        return ("#5b21b6", "#ede9fe")
    if "QUANT" in v:
        return ("#0e7490", "#cffafe")
    if "WRAPPER" in v or "TEMPLATE" in v:
        return ("#b45309", "#fef3c7")
    if "FULL_RANK" in v or "CONTINUAL" in v:
        return ("#1d4ed8", "#dbeafe")
    return ("#334155", "#f1f5f9")


def generate_forensic_card_svg(doc: dict[str, Any]) -> str:
    """
    Render a crisp, dark-slate standalone 1200x520 SVG forensic summary card for ANY
    tensor-xray receipt (Safetensors diff, GGUF diff, Cross-Format diff, GGUF/ST inspect,
    PEFT QR-SVD, or Subspace leak audit). Pure XML, zero external assets.
    """
    schema = str(doc.get("schema_version", ""))
    sha = _html.escape(str(doc.get("sha256") or doc.get("canonical_sha256") or "unsealed")[:16])

    # Extract title, subtitle, verdict, left bars, and right telemetry rows by receipt type
    title = "tensor-xray Forensic Receipt"
    subtitle = f"SHA-256 {sha}"
    verdict = "VERIFIED_SCAN"
    left_heading = "A. Sampled Tensor Relative L2 Weight Shift"
    right_heading = "B. Spectral SVD & Forensic Telemetry"
    bars: list[tuple[str, float, str]] = []  # (label, pct_0_100, display_text)
    rows: list[str] = []
    callout_title = "Forensic Verdict"
    callout_lines: list[str] = []

    if "gguf_inspect" in schema:
        sm = doc.get("summary", {})
        src = sm.get("source") or (doc.get("source") or {}).get("spec", "gguf")
        anchors = doc.get("anchor_profiles") or doc.get("anchor_samples") or []
        bytes_read = int(sm.get("header_bytes_fetched", 0)) + sum(int(a.get("raw_bytes", 0)) for a in anchors)
        title = f"GGUF Inspect: {src}"
        verdict = f"{str(sm.get('architecture', 'GGUF')).upper()} | {sm.get('effective_bpw', '?')} BPW"
        subtitle = (
            f"Params: {sm.get('total_params_b', 0)}B | Tensors: {sm.get('n_tensors', 0)} | "
            f"Shards: {sm.get('n_shards', 0)} | Bytes Read: {bytes_read:,} | SHA {sha}"
        )
        left_heading = "A. Quantization Mix (Parameter Share %)"
        qbrk = sm.get("quant_breakdown") or {}
        if qbrk:
            for qname, info in list(qbrk.items())[:8]:
                pct = float(info.get("param_share_pct", 0.0))
                bars.append((str(qname), pct, f"{info.get('tensors', 0)}t ({pct:.1f}%)"))
        else:
            qmix = sm.get("quant_mix_by_tensors") or {}
            total_t = max(sum(int(v) for v in qmix.values()), 1)
            for qname, cnt in list(qmix.items())[:8]:
                pct = 100.0 * int(cnt) / total_t
                bars.append((str(qname), pct, f"{cnt} ({pct:.1f}%)"))
        callout_title = f"Architecture: {sm.get('architecture', 'unknown')} ({sm.get('block_count', '?')} layers, d={sm.get('embedding_length', '?')})"
        callout_lines = [
            f"Vocab size: {sm.get('vocab_size', 'n/a')} | Total size: {sm.get('total_tensor_gib', sm.get('total_weight_gib', '?'))} GiB",
            f"Zero-download inspect read {bytes_read:,} bytes in {sm.get('parse_seconds', doc.get('elapsed_s', 0))}s (0 MB GPU VRAM).",
        ]
        for a in anchors[:6]:
            svd = a.get("svd") or {}
            rows.append(
                f"{_short_tensor(a.get('tensor', ''), 22):22s} | {str(a.get('ggml_type', '')):>6s} | "
                f"frob={float(a.get('frob_norm', 0)):7.2f} | PR={str(svd.get('participation_ratio', '-')):>6s}"
            )

    elif "safetensors_inspect" in schema:
        sm = doc.get("summary", {})
        title = f"Safetensors Inspect: {doc.get('source', 'model')}"
        verdict = f"{sm.get('total_params_b', 0)}B | {sm.get('n_shards', 0)} SHARDS"
        subtitle = (
            f"Tensors: {sm.get('n_tensors', 0)} | Size: {sm.get('total_weight_gib', 0)} GiB | "
            f"Bytes Read: {doc.get('bytes_downloaded_total', 0):,} | SHA {sha}"
        )
        left_heading = "A. Tensor Dtype Distribution"
        dmix = sm.get("dtype_mix") or {}
        total_t = max(sum(int(v) for v in dmix.values()), 1)
        for dname, cnt in list(dmix.items())[:8]:
            pct = 100.0 * int(cnt) / total_t
            bars.append((str(dname), pct, f"{cnt} ({pct:.1f}%)"))
        callout_title = f"Mode: {doc.get('mode', 'local')} | Total Params: {sm.get('total_params_b', 0)}B"
        callout_lines = [
            f"Shards: {sm.get('n_shards', 0)} | Total Weight Footprint: {sm.get('total_weight_gib', 0)} GiB",
            f"Read {doc.get('bytes_downloaded_total', 0):,} bytes in {doc.get('elapsed_s', 0)}s on CPU.",
        ]
        for a in (doc.get("anchor_samples") or [])[:6]:
            svd = a.get("svd") or {}
            rows.append(
                f"{_short_tensor(a.get('tensor', ''), 22):22s} | {str(a.get('dtype', '')):>6s} | "
                f"frob={float(a.get('frob_norm', 0)):7.2f} | PR={str(svd.get('participation_ratio', '-')):>6s}"
            )

    elif "peft" in schema:
        sm = doc.get("summary", {})
        title = f"PEFT/LoRA QR-SVD MRI: {doc.get('repo_id', 'adapter')}"
        verdict = f"LORA r={doc.get('r', '?')} | EFF-RANK {sm.get('mean_effective_shannon_rank', 0):.2f}"
        subtitle = (
            f"Base: {doc.get('base_model_name_or_path', 'unknown')} | Pairs: {doc.get('pairs_xrayed', 0)}/{doc.get('total_lora_pairs_in_adapter', 0)} | "
            f"Bandwidth Saved: {doc.get('bandwidth_saved_pct', 0)}% | SHA {sha}"
        )
        left_heading = "A. Exact Factored Delta-W Frobenius Energy by Layer"
        mri = doc.get("layer_mri") or []
        max_f = max([float(x.get("frobenius_norm", 0.0)) for x in mri] + [1e-6])
        for item in mri[:8]:
            frob = float(item.get("frobenius_norm", 0.0))
            lbl = f"L{item.get('layer', '?')}.{item.get('module', '')}"[:26]
            bars.append((lbl, 100.0 * frob / max_f, f"{frob:.3f} (erank {item.get('effective_shannon_rank', 0):.1f})"))
        callout_title = f"Exact Thin-QR SVD (Zero Dense Materialization)"
        callout_lines = [
            f"Rank r={doc.get('r')}, alpha={doc.get('lora_alpha')}, scale={doc.get('effective_scale')} | Utilization: {sm.get('mean_rank_utilization_pct', 0)}%",
            f"Mean Top-1 Energy: {float(sm.get('mean_top1_energy_share', 0))*100:.2f}% | Bytes Read: {doc.get('bytes_fetched', 0):,}",
        ]
        for item in mri[:6]:
            lbl = f"L{item.get('layer', '?')}.{item.get('module', '')}"[:20]
            rows.append(
                f"{lbl:20s} | frob={float(item.get('frobenius_norm', 0)):6.3f} | "
                f"erank={float(item.get('effective_shannon_rank', 0)):4.1f} | top1={float(item.get('top1_energy_share', 0))*100:5.1f}%"
            )

    elif "subspace_audit" in schema:
        title = f"Subspace Leak Audit: {doc.get('base_repo', 'base')} -> {doc.get('target_repo', 'target')}"
        verdict = "SUBSPACE_LEAK_AUDIT"
        subtitle = (
            f"lm_head: {doc.get('lm_head_key', '?')} | Bytes Read: {doc.get('total_bytes_fetched', 0):,} | "
            f"Elapsed: {doc.get('elapsed_s', 0)}s | SHA {sha}"
        )
        left_heading = "A. Quantization Noise Share of Protected-Subspace Leak (%)"
        tmap = doc.get("tensors") or {}
        for tname, rep in list(tmap.items())[:8]:
            leaks = rep.get("subspace_leaks") or {}
            first_k = next(iter(leaks), None)
            if first_k is not None:
                lv = leaks[first_k]
                qn = float(lv.get("quant_noise_share_of_leak_pct", 0.0))
                bars.append((f"{_short_tensor(tname, 18)}:{first_k[:7]}", min(qn, 100.0), f"{qn:.1f}% q-noise"))
            svd = rep.get("svd") or {}
            op = rep.get("blind_surgery_operator") or {}
            rows.append(
                f"{_short_tensor(tname, 20):20s} | top1={float(svd.get('top1_energy_frac', 0))*100:5.1f}% | "
                f"PR={float(svd.get('participation_ratio', 0)):5.2f} | alpha={float(op.get('alpha_eff_est', 0)):5.2f}"
            )
        callout_title = "Surgery vs. Quantization Re-Injection Attribution"
        callout_lines = [
            f"Audited {len(tmap)} tensor(s) against tokenizer subspaces discovered from tokenizer.json.",
            "Separates rank-1 surgery projection leak from post-quantization FP8/MXFP4 rounding re-injection.",
        ]

    else:
        # Diff receipt (Safetensors vs Safetensors, GGUF vs GGUF, or Cross-Format)
        base_lbl = (
            doc.get("base")
            or doc.get("base_repo")
            or (doc.get("base_summary") or {}).get("source")
            or (doc.get("base_source") or {}).get("spec")
            or "base"
        )
        targ_lbl = (
            doc.get("target")
            or (doc.get("target_summary") or {}).get("source")
            or (doc.get("target_source") or {}).get("spec")
            or "target"
        )
        short_base = str(base_lbl).replace("@main", "")
        short_targ = str(targ_lbl).replace("@main", "")
        if ":" in short_targ:
            short_targ = short_targ.split(":", 1)[1]
        title = f"{short_base} -> {short_targ}"
        prov = doc.get("provenance_verdict")
        verdict = (prov.get("classification") if isinstance(prov, dict) else None) or str(doc.get("verdict", "DIFF_COMPLETE"))
        sd = doc.get("shard_diff") or {}
        nwd = doc.get("non_weight_diff") or {}
        tsum = doc.get("target_summary") or {}
        if sd:
            if int(sd.get("changed_shards", 0)) == 0 and (int(sd.get("added_shards", 0)) > 0 or int(sd.get("removed_shards", 0)) > 0):
                shard_txt = f"Re-sharded (+{sd.get('added_shards', 0)}/-{sd.get('removed_shards', 0)} shards)"
            else:
                shard_txt = f"Shards Changed: {sd.get('changed_shards', 0)}/{sd.get('total_shards', 0)} ({sd.get('changed_gib', 0)} GiB)"
            subtitle = f"{shard_txt} | Non-Weight Diffs: {nwd.get('n_changed', 0)} | SHA {sha}"
        elif doc.get("aligned_tensor_count") is not None:
            subtitle = (
                f"Cross-Format Safetensors->GGUF | Aligned: {doc.get('aligned_tensor_count')} tensors | "
                f"Median Cos: {doc.get('median_cosine')} | BPW: {tsum.get('effective_bpw', '?')} | Elapsed: {doc.get('elapsed_seconds', 0)}s | SHA {sha}"
            )
        else:
            cd = doc.get("catalog_diff") or {}
            subtitle = (
                f"Shared Tensors: {cd.get('shared_tensors', len(doc.get('tensors') or []))} | "
                f"Quant Changed: {cd.get('quant_type_changed_count', 0)} | Elapsed: {doc.get('elapsed_seconds', doc.get('elapsed_s', 0))}s | SHA {sha}"
            )

        tensors = [t for t in (doc.get("tensors") or []) if isinstance(t, dict)][:8]
        max_rel = max([float(t.get("rel_l2_delta", 0.0)) * 100.0 for t in tensors] + [1.0])
        for t in tensors:
            tname = t.get("tensor") or t.get("gguf_tensor") or t.get("hf_tensor") or "?"
            rel_pct = float(t.get("rel_l2_delta", 0.0)) * 100.0
            bars.append((_short_tensor(tname, 26), 100.0 * rel_pct / max(max_rel * 1.1, 1.0), f"{rel_pct:.2f}%"))

        callout_title = f"Automatic Verdict: {verdict}"
        if isinstance(prov, dict) and prov.get("summary"):
            summary_text = str(prov["summary"])
            callout_lines = [summary_text[:74], summary_text[74:148]]
        elif doc.get("aligned_tensor_count") is not None:
            callout_lines = [
                f"Aligned {doc.get('aligned_tensor_count')} tensors (BF16 Safetensors vs {tsum.get('effective_bpw', '?')} BPW GGUF).",
                f"Median cosine {doc.get('median_cosine')} | Max top-1 delta {float(doc.get('max_delta_top1_energy', 0))*100:.2f}% (isotropic quant noise).",
            ]
        else:
            callout_lines = [
                f"Streamed {len(tensors)} tensor(s) with zero full-checkpoint download.",
                "Pure NumPy CPU forensics (0 MB GPU VRAM).",
            ]

        for t in tensors[:6]:
            sw = t.get("svd_delta_w") or {}
            tname = t.get("tensor") or t.get("gguf_tensor") or t.get("hf_tensor") or "?"
            op = t.get("surgery_operator") or {}
            if sw:
                rows.append(
                    f"{_short_tensor(tname, 19):19s} | PR {float(sw.get('participation_ratio', 0)):5.1f} | "
                    f"k95={int(sw.get('k95', 0)):4d} | top1={float(sw.get('top1_energy_frac', 0))*100:5.1f}%"
                )
            elif op:
                rows.append(f"{_short_tensor(tname, 20):20s} | op={op.get('operator_class', '-')}")
            else:
                rows.append(f"{_short_tensor(tname, 20):20s} | cos={float(t.get('cosine', 1.0)):.5f}")

        ll = doc.get("static_logit_lens")
        if isinstance(ll, dict) and ll.get("directions") and len(rows) < 6:
            d0 = ll["directions"][0]
            pos = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_positive") or [])[:3])
            neg = ", ".join(str(x.get("token") or x.get("token_repr") or x.get("token_id")) for x in (d0.get("top_negative") or [])[:3])
            rows.append(f"Logit-Lens d0: +[{pos[:22]}] / -[{neg[:22]}]")

    W, H = 1200, 520
    badge_bg, badge_fg = _badge_color(verdict)
    title_trim = title if len(title) <= 62 else title[:59] + "..."
    sub_trim = subtitle if len(subtitle) <= 118 else subtitle[:115] + "..."

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI,Inter,system-ui,sans-serif">',
        '  <defs>',
        '    <linearGradient id="hdrGrad" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#0b1220"/>',
        '      <stop offset="60%" stop-color="#111c33"/>',
        '      <stop offset="100%" stop-color="#172540"/>',
        '    </linearGradient>',
        '    <linearGradient id="barGrad" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#06b6d4"/>',
        '      <stop offset="100%" stop-color="#6366f1"/>',
        '    </linearGradient>',
        '  </defs>',
        f'  <rect width="{W}" height="{H}" rx="14" fill="#090e1a" stroke="#1e293b" stroke-width="1.5"/>',
        f'  <rect x="0" y="0" width="{W}" height="82" rx="14" fill="url(#hdrGrad)"/>',
        f'  <rect x="0" y="68" width="{W}" height="14" fill="url(#hdrGrad)"/>',
        '  <line x1="0" y1="82" x2="1200" y2="82" stroke="#22d3ee" stroke-opacity="0.35" stroke-width="1.2"/>',
        '  <rect x="24" y="16" width="110" height="22" rx="6" fill="#083344" stroke="#22d3ee" stroke-width="1"/>',
        '  <text x="79" y="31" text-anchor="middle" fill="#67e8f9" font-size="11" font-weight="800" letter-spacing="0.06em">TENSOR-XRAY</text>',
        f'  <text x="148" y="33" fill="#f8fafc" font-size="16" font-weight="800">{_html.escape(title_trim)}</text>',
        f'  <text x="24" y="62" fill="#94a3b8" font-size="10.8" font-family="Consolas,monospace">{_html.escape(sub_trim)}</text>',
        f'  <rect x="844" y="20" width="332" height="36" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-opacity="0.3"/>',
        f'  <text x="1010" y="42" text-anchor="middle" fill="{badge_fg}" font-size="10.8" font-weight="800">{_html.escape(verdict[:36])}</text>',
        # Left panel
        '  <rect x="24" y="100" width="636" height="378" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>',
        f'  <text x="42" y="128" fill="#e2e8f0" font-size="13.5" font-weight="700">{_html.escape(left_heading)}</text>',
    ]

    for i, (lbl, pct, disp) in enumerate(bars[:8]):
        yy = 152 + i * 38
        bw = max(6.0, min(pct, 100.0) * 2.75)
        svg.append(
            f'  <text x="236" y="{yy + 13}" text-anchor="end" fill="#cbd5e1" font-size="10.5" font-family="Consolas,monospace">{_html.escape(lbl)}</text>'
        )
        svg.append(f'  <rect x="248" y="{yy + 1}" width="275" height="16" rx="4" fill="#1e293b"/>')
        svg.append(f'  <rect x="248" y="{yy + 1}" width="{bw:.1f}" height="16" rx="4" fill="url(#barGrad)"/>')
        svg.append(
            f'  <text x="532" y="{yy + 13}" fill="#67e8f9" font-size="10.5" font-weight="700" font-family="Consolas,monospace">{_html.escape(disp)}</text>'
        )

    if not bars:
        svg.append('  <text x="42" y="176" fill="#64748b" font-size="12">No sampled 2D tensors in this receipt.</text>')

    # Right panel
    svg.extend([
        '  <rect x="678" y="100" width="498" height="378" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>',
        f'  <text x="696" y="128" fill="#e2e8f0" font-size="13.5" font-weight="700">{_html.escape(right_heading)}</text>',
        '  <rect x="696" y="144" width="462" height="82" rx="8" fill="#172554" fill-opacity="0.45" stroke="#38bdf8" stroke-opacity="0.35"/>',
        f'  <text x="710" y="166" fill="#7dd3fc" font-size="12" font-weight="800">{_html.escape(callout_title[:62])}</text>',
        f'  <text x="710" y="188" fill="#e2e8f0" font-size="10.5">{_html.escape((callout_lines[0] if len(callout_lines) > 0 else "")[:74])}</text>',
        f'  <text x="710" y="208" fill="#94a3b8" font-size="10.5">{_html.escape((callout_lines[1] if len(callout_lines) > 1 else "")[:74])}</text>',
        '  <text x="696" y="252" fill="#94a3b8" font-size="10.5" font-weight="700" font-family="Consolas,monospace">SIGNAL BREAKDOWN</text>',
    ])

    for i, rline in enumerate(rows[:6]):
        yy = 278 + i * 30
        svg.append(f'  <rect x="696" y="{yy - 14}" width="462" height="22" rx="4" fill="#1e293b" fill-opacity="0.55"/>')
        svg.append(
            f'  <text x="704" y="{yy + 1}" fill="#e2e8f0" font-size="10" font-family="Consolas,monospace">{_html.escape(rline[:68])}</text>'
        )

    svg.extend([
        '  <text x="24" y="502" fill="#64748b" font-size="10.5" font-family="Consolas,monospace">tensor-xray v1.0.1 | Pure NumPy | Zero Full-Checkpoint Download | 0 MB GPU VRAM</text>',
        f'  <text x="1176" y="502" text-anchor="end" fill="#64748b" font-size="10.5" font-family="Consolas,monospace">Verified Seal: {sha}</text>',
        '</svg>',
    ])
    return "\n".join(svg)


def generate_forensic_html_report(doc: dict[str, Any], svg_markup: str | None = None) -> str:
    """Render a standalone dark-slate HTML+SVG forensic report for any tensor-xray receipt."""
    svg = svg_markup or generate_forensic_card_svg(doc)
    schema = _html.escape(str(doc.get("schema_version", "tensor_xray.receipt")))
    sha = _html.escape(str(doc.get("sha256") or doc.get("canonical_sha256") or "unsealed"))
    base_lbl = _html.escape(
        str(
            doc.get("base")
            or doc.get("base_repo")
            or (doc.get("base_summary") or {}).get("source")
            or (doc.get("summary") or {}).get("source")
            or doc.get("source")
            or doc.get("repo_id")
            or "checkpoint"
        )
    )
    targ_lbl = _html.escape(
        str(
            doc.get("target")
            or (doc.get("target_summary") or {}).get("source")
            or (doc.get("target_source") or {}).get("spec")
            or ""
        )
    )
    heading = f"{base_lbl} &rarr; {targ_lbl}" if targ_lbl else base_lbl

    t_rows: list[str] = []
    for t in (doc.get("tensors") or doc.get("anchor_samples") or []):
        if not isinstance(t, dict):
            continue
        sw = t.get("svd_delta_w") or t.get("svd") or {}
        tname = t.get("tensor") or t.get("gguf_tensor") or t.get("hf_tensor") or ""
        dtype = t.get("dtype") or t.get("ggml_type") or f"{t.get('base_type', '')}->{t.get('target_type', '')}"
        rel_val = f"{float(t['rel_l2_delta'])*100:.2f}%" if "rel_l2_delta" in t else "-"
        cos_val = f"{float(t['cosine']):.5f}" if "cosine" in t else "-"
        t_rows.append(
            "<tr>"
            f"<td><code>{_html.escape(str(tname))}</code></td>"
            f"<td><code>{_html.escape(str(dtype))}</code></td>"
            f"<td><code>{_html.escape(str(t.get('shape', '')))}</code></td>"
            f"<td><code>{rel_val}</code></td>"
            f"<td><code>{cos_val}</code></td>"
            f"<td><code>{sw.get('participation_ratio', '-')}</code></td>"
            f"<td><code>{sw.get('k95', '-')}</code></td>"
            f"<td><code>{round(float(sw.get('top1_energy_frac', 0.0))*100, 2) if 'top1_energy_frac' in sw else '-'}</code></td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>tensor-xray Forensic Report: {heading}</title>
  <style>
    body {{ margin:0; font-family:Inter,'Segoe UI',system-ui,sans-serif; background:#050814; color:#e2e8f0; line-height:1.6; }}
    .wrap {{ max-width:1120px; margin:32px auto; padding:32px 36px; background:#0b1220; border:1px solid #1e293b; border-radius:16px; box-shadow:0 20px 50px rgba(0,0,0,0.45); }}
    .eyebrow {{ display:inline-block; font-size:11px; font-weight:800; letter-spacing:0.08em; text-transform:uppercase; color:#67e8f9; background:#083344; border:1px solid #22d3ee55; padding:4px 12px; border-radius:999px; }}
    h1 {{ font-size:24px; margin:14px 0 6px; color:#f8fafc; }}
    h2 {{ font-size:16px; margin:24px 0 10px; color:#7dd3fc; border-bottom:1px solid #1e293b; padding-bottom:6px; }}
    .fig {{ margin:18px 0; }}
    .fig svg {{ width:100%; height:auto; display:block; border-radius:12px; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin:14px 0; }}
    th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #1e293b; }}
    th {{ background:#0f172a; color:#94a3b8; font-weight:700; }}
    code {{ font-family:'JetBrains Mono',Consolas,monospace; font-size:12px; color:#a5f3fc; background:#0f172a; padding:2px 6px; border-radius:4px; }}
    .foot {{ margin-top:24px; padding-top:12px; border-top:1px solid #1e293b; font-size:12px; color:#64748b; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="eyebrow">tensor-xray v1.0.1 &middot; {schema}</div>
    <h1>Weight Forensic Audit: <code>{heading}</code></h1>
    <div class="fig">{svg}</div>
    <h2>Cryptographic Receipt Seal</h2>
    <p>Canonical SHA-256: <code>{sha}</code></p>
    <h2>Sampled Tensor Telemetry</h2>
    <table>
      <thead>
        <tr><th>Tensor</th><th>Type</th><th>Shape</th><th>Rel-L2</th><th>Cosine</th><th>SVD PR</th><th>k95</th><th>Top-1 (%)</th></tr>
      </thead>
      <tbody>
        {"".join(t_rows) or '<tr><td colspan="8">See sealed JSON receipt for full per-layer breakdown.</td></tr>'}
      </tbody>
    </table>
    <div class="foot">Generated by <code>tensor-xray</code> (MIT License, James Jackson). Static weight forensics only: receipts prove weight-matrix geometry and integrity, not live benchmark accuracy.</div>
  </div>
</body>
</html>
"""
