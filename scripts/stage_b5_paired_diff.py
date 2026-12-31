"""Stage B5: Utterance-level paired comparison between baseline and fine-tuned 4-exam predictions."""
import argparse
import json
import pathlib

from asr_eval_utils import CJK_CHAR_RE, WORK, levenshtein, load_jsonl, tokenize_mixed


def paired_utterance_diff(base_path: pathlib.Path, ft_path: pathlib.Path, filter_fn=None) -> dict:
    base_rows = {r["uid"]: r for r in load_jsonl(base_path)}
    ft_rows = {r["uid"]: r for r in load_jsonl(ft_path)}
    common = sorted(set(base_rows.keys()) & set(ft_rows.keys()))
    if filter_fn is not None:
        common = [u for u in common if filter_fn(base_rows[u])]

    improved = 0
    tied = 0
    regressed = 0
    diffs = []
    for u in common:
        b = base_rows[u]
        f = ft_rows[u]
        rt = tokenize_mixed(b["ref"])
        b_err = levenshtein(rt, tokenize_mixed(b["hyp"]))
        f_err = levenshtein(rt, tokenize_mixed(f["hyp"]))
        denom = max(1, len(rt))
        delta_err = f_err - b_err
        if delta_err < 0:
            improved += 1
        elif delta_err > 0:
            regressed += 1
        else:
            tied += 1

        rc = len(CJK_CHAR_RE.findall(b["ref"]))
        bc = len(CJK_CHAR_RE.findall(b["hyp"]))
        fc = len(CJK_CHAR_RE.findall(f["hyp"]))
        b_swal = (rc >= 2) and (bc == 0 or bc < 0.3 * rc)
        f_swal = (rc >= 2) and (fc == 0 or fc < 0.3 * rc)

        diffs.append({
            "uid": u,
            "duration": b.get("duration", 0.0),
            "base_err": b_err,
            "ft_err": f_err,
            "delta_err": delta_err,
            "delta_mer": round(delta_err / denom, 4),
            "base_lang": b.get("detected_lang", ""),
            "ft_lang": f.get("detected_lang", ""),
            "base_swallow": b_swal,
            "ft_swallow": f_swal,
            "ref": b["ref"],
            "base_hyp": b["hyp"],
            "ft_hyp": f["hyp"],
        })

    # Top 15 genuinely improved (most negative delta_err, prioritizing cured swallow_zh)
    imp_list = sorted([d for d in diffs if d["delta_err"] < 0], key=lambda x: (x["delta_err"], -int(x["base_swallow"] and not x["ft_swallow"])))[:15]
    # Top 10 genuinely regressed (most positive delta_err)
    reg_list = sorted([d for d in diffs if d["delta_err"] > 0], key=lambda x: -x["delta_err"])[:10]
    return {
        "n_paired": len(common),
        "improved": improved,
        "tied": tied,
        "regressed": regressed,
        "top_improved_15": imp_list,
        "top_regressed_10": reg_list,
    }


def flat_row(name: str, b: dict, f: dict, metric_key: str) -> dict:
    bv = b.get(metric_key)
    fv = f.get(metric_key)
    dv = round(fv - bv, 3) if (bv is not None and fv is not None) else None
    return {"suite": name, "metric": metric_key, "base": bv, "ft": fv, "delta": dv}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(WORK / "eval_frozen" / "baseline_preds"))
    parser.add_argument("--ft-dir", default=str(WORK / "eval_frozen" / "ft_run1_preds"))
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    base_dir = pathlib.Path(args.base_dir)
    ft_dir = pathlib.Path(args.ft_dir)
    out_json = pathlib.Path(args.out_json) if args.out_json else (ft_dir / "paired_comparison.json")

    bs = json.loads((base_dir / "summary_metrics.json").read_text(encoding="utf-8"))["suites"]
    fs = json.loads((ft_dir / "summary_metrics.json").read_text(encoding="utf-8"))["suites"]

    rows = [
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "mer_pct"),
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "cer_pct"),
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "en_word_recall_pct"),
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "lang_misclass_en_pct"),
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "swallow_zh_pct"),
        flat_row("cs_MIX_bare", bs["cs_test_bare"]["MIX"], fs["cs_test_bare"]["MIX"], "repeat_loop_count"),
        flat_row("cs_MIX_force_zh", bs["cs_test_force_zh"]["MIX"], fs["cs_test_force_zh"]["MIX"], "mer_pct"),
        flat_row("cs_MIX_force_zh", bs["cs_test_force_zh"]["MIX"], fs["cs_test_force_zh"]["MIX"], "en_word_recall_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "mer_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "en_word_recall_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "lang_misclass_en_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "swallow_zh_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "distractor_hallucination_rate_pct"),
        flat_row("cs_MIX_hotwords", bs["cs_test_mix_hotwords"], fs["cs_test_mix_hotwords"], "true_hotword_recall_pct"),
        flat_row("cs_MIX_mask_v2", bs["cs_test_mix_logit_mask"], fs["cs_test_mix_logit_mask"], "mer_pct"),
        flat_row("cs_MIX_mask_v2", bs["cs_test_mix_logit_mask"], fs["cs_test_mix_logit_mask"], "foreign_script_utts"),
        flat_row("cs_CN_bare", bs["cs_test_bare"]["CN"], fs["cs_test_bare"]["CN"], "cer_pct"),
        flat_row("cs_CN_bare", bs["cs_test_bare"]["CN"], fs["cs_test_bare"]["CN"], "foreign_script_utts"),
        flat_row("cs_CN_force_zh", bs["cs_test_force_zh"]["CN"], fs["cs_test_force_zh"]["CN"], "cer_pct"),
        flat_row("cs_EN_bare", bs["cs_test_bare"]["EN"], fs["cs_test_bare"]["EN"], "mer_pct"),
        flat_row("ascend_mixed_bare", bs["ascend_test_bare"]["mixed"], fs["ascend_test_bare"]["mixed"], "mer_pct"),
        flat_row("ascend_mixed_bare", bs["ascend_test_bare"]["mixed"], fs["ascend_test_bare"]["mixed"], "cer_pct"),
        flat_row("ascend_mixed_bare", bs["ascend_test_bare"]["mixed"], fs["ascend_test_bare"]["mixed"], "en_word_recall_pct"),
        flat_row("ascend_mixed_bare", bs["ascend_test_bare"]["mixed"], fs["ascend_test_bare"]["mixed"], "lang_misclass_en_pct"),
        flat_row("ascend_mixed_bare", bs["ascend_test_bare"]["mixed"], fs["ascend_test_bare"]["mixed"], "swallow_zh_pct"),
        flat_row("ascend_mixed_force_zh", bs["ascend_test_force_zh"]["mixed"], fs["ascend_test_force_zh"]["mixed"], "mer_pct"),
        flat_row("ascend_zh_bare", bs["ascend_test_bare"]["zh"], fs["ascend_test_bare"]["zh"], "cer_pct"),
        flat_row("ascend_en_bare", bs["ascend_test_bare"]["en"], fs["ascend_test_bare"]["en"], "mer_pct"),
        flat_row("emilia_zh_bare", bs["emilia_zh_test_bare"], fs["emilia_zh_test_bare"], "cer_pct"),
        flat_row("emilia_zh_bare_dig", bs["emilia_zh_test_bare"]["digit_subset"], fs["emilia_zh_test_bare"]["digit_subset"], "digit_span_recall_pct"),
        flat_row("emilia_zh_force_zh", bs["emilia_zh_test_force_zh"], fs["emilia_zh_test_force_zh"], "cer_pct"),
        flat_row("emilia_en_bare", bs["emilia_en_test_bare"], fs["emilia_en_test_bare"], "mer_pct"),
        flat_row("emilia_en_bare_dig", bs["emilia_en_test_bare"]["digit_subset"], fs["emilia_en_test_bare"]["digit_subset"], "digit_span_recall_pct"),
    ]

    paired = {
        "cs_test_bare_MIX": paired_utterance_diff(base_dir / "cs_test_bare.jsonl", ft_dir / "cs_test_bare.jsonl", lambda r: r.get("tag") == "<MIX>"),
        "ascend_test_bare_mixed": paired_utterance_diff(base_dir / "ascend_test_bare.jsonl", ft_dir / "ascend_test_bare.jsonl", lambda r: r.get("language") == "mixed"),
        "emilia_zh_test_bare": paired_utterance_diff(base_dir / "emilia_zh_test_bare.jsonl", ft_dir / "emilia_zh_test_bare.jsonl"),
        "emilia_en_test_bare": paired_utterance_diff(base_dir / "emilia_en_test_bare.jsonl", ft_dir / "emilia_en_test_bare.jsonl"),
    }

    report = {"base_dir": str(base_dir), "ft_dir": str(ft_dir), "metric_deltas": rows, "paired_diffs": paired}
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== BASELINE vs FT COMPARISON ===", flush=True)
    for r in rows:
        dv_s = f"{r['delta']:+}" if r["delta"] is not None else "N/A"
        print(f"  {r['suite']:22s} | {r['metric']:33s} | {str(r['base']):>7s} -> {str(r['ft']):>7s} (delta {dv_s})", flush=True)
    for k, v in paired.items():
        print(f"  Paired {k:22s}: improved={v['improved']}, tied={v['tied']}, regressed={v['regressed']}", flush=True)
    print(f"Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
