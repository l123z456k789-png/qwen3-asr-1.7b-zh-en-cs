"""Stage C2: Real on-device llama-mtmd-cli & llama-server regression test on final Q8_0 / Q4_K_M GGUF + mmproj-f16."""
import json
import pathlib
import re
import subprocess
import time

import httpx

from asr_eval_utils import EVAL_FROZEN_DIR, WORK, levenshtein, load_jsonl, tokenize_mixed

GGUF_DIR = WORK / "exports" / "gguf_final"
Q8_PATH = GGUF_DIR / "qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf"
Q4_PATH = GGUF_DIR / "qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf"
MMPROJ_PATH = GGUF_DIR / "mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf"

LLAMA_BIN = WORK / "tools" / "llama-bin"
MTMD_CLI = LLAMA_BIN / "llama-mtmd-cli.exe"
LLAMA_SERVER = LLAMA_BIN / "llama-server.exe"

LOG_PATH = WORK / "logs" / "stage_c2_gguf_regression.log"
REPORT_JSON = GGUF_DIR / "stage_c2_regression_report.json"

DISTRACTORS = ["Kubernetes", "TensorRT", "PostgreSQL", "PyTorch", "HuggingFace"]


def log(msg: str):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(ts + "\n")
        f.flush()
    print(ts, flush=True)


def parse_mtmd_output(raw: str) -> tuple[str, str]:
    """Extract (detected_lang, transcript) from llama-mtmd-cli stdout."""
    # Find the last occurrence of "language ...<asr_text>..."
    m = re.findall(r"language\s*([A-Za-z ]*?)<asr_text>([^\r\n]*)", raw)
    if m:
        lang, txt = m[-1]
        txt = txt.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return lang.strip(), txt
    # Fallback: check for raw <asr_text>
    if "<asr_text>" in raw:
        right = raw.split("<asr_text>")[-1]
        right = right.split("\n")[0].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return "", right
    # Fallback: strip llama perf trailer / blank lines
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith(("llama_", "common_", "clip_", "load_backend", "main:", "encoding", "decoding", "perf"))]
    return "", (lines[-1] if lines else "")


def run_mtmd_one(model_path: pathlib.Path, wav_path: pathlib.Path, sys_prompt: str = "", timeout_s: int = 120) -> dict:
    cmd = [
        str(MTMD_CLI),
        "-m", str(model_path),
        "--mmproj", str(MMPROJ_PATH),
        "--audio", str(wav_path),
        "-ngl", "0",
        "--temp", "0",
        "-n", "256",
        "--no-warmup",
        "-sys", sys_prompt,
        "-p", "<__media__>",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    dt = round(time.perf_counter() - t0, 2)
    combined = (proc.stdout or "")
    lang, txt = parse_mtmd_output(combined)
    if not txt and proc.returncode == 0:
        # Check stderr fallback only if stdout empty
        lang2, txt2 = parse_mtmd_output(proc.stderr or "")
        if txt2:
            lang, txt = lang2, txt2
    return {
        "returncode": proc.returncode,
        "elapsed_s": dt,
        "detected_lang": lang,
        "text": txt,
        "stdout_tail": combined.strip()[-400:],
        "stderr_tail": (proc.stderr or "").strip()[-300:] if proc.returncode != 0 else "",
    }


def mer_pct(ref: str, hyp: str) -> float:
    rt = tokenize_mixed(ref)
    ht = tokenize_mixed(hyp)
    return round(100.0 * levenshtein(rt, ht) / max(1, len(rt)), 2)


def main():
    for p in (Q8_PATH, Q4_PATH, MMPROJ_PATH, MTMD_CLI, LLAMA_SERVER):
        assert p.exists(), f"Missing required file: {p}"

    cs_eval = {r["uid"]: r for r in load_jsonl(EVAL_FROZEN_DIR / "cs_test_gold_nofil.jsonl")}
    base_cs = {r["uid"]: r for r in load_jsonl(EVAL_FROZEN_DIR / "baseline_preds" / "cs_test_bare.jsonl")}
    ft_cs = {r["uid"]: r for r in load_jsonl(EVAL_FROZEN_DIR / "ft_run1_preds" / "cs_test_bare.jsonl")}
    probe_map = {r["id"]: r for r in load_jsonl(WORK / "probe_eval" / "manifest.jsonl")}

    cs_uids = [
        "ZH-CN_U0066_S0_364",
        "ZH-CN_U0089_S0_58",
        "ZH-CN_U1020_S0_341",
        "ZH-CN_U2002_S0_275",
        "ZH-CN_U0066_S0_238",
        "ZH-CN_U0017_S0_2",
    ]
    clips = []
    for u in cs_uids:
        r = cs_eval[u]
        clips.append({
            "id": u,
            "source": "cs_test",
            "wav_path": r["audio_path"],
            "duration": r["duration"],
            "ref": r["text"],
            "base_bf16": base_cs[u]["hyp"],
            "ft_bf16": ft_cs[u]["hyp"],
        })
    for pid in ("ascend_000", "ascend_024"):
        r = probe_map[pid]
        clips.append({
            "id": pid,
            "source": "ascend_probe",
            "wav_path": r["wav_path"],
            "duration": r["duration_s"],
            "ref": r["reference"],
            "base_bf16": "",
            "ft_bf16": "",
        })

    # Verify CLI smoke flag compatibility once (-p "<__media__>" vs no -p)
    log("=== Suite 1: llama-mtmd-cli Q8_0 bare (8 clips) ===")
    q8_results = []
    for c in clips:
        out = run_mtmd_one(Q8_PATH, pathlib.Path(c["wav_path"]), sys_prompt="")
        m = mer_pct(c["ref"], out["text"])
        dist_hits = [d for d in DISTRACTORS if d.lower() in out["text"].lower()]
        rec = {**c, "lang": out["detected_lang"], "hyp": out["text"], "mer_pct": m, "elapsed_s": out["elapsed_s"], "rc": out["returncode"], "distractors_hit": dist_hits}
        if out["returncode"] != 0:
            rec["stderr_tail"] = out["stderr_tail"]
        if not out["text"]:
            rec["stdout_tail"] = out["stdout_tail"]
        q8_results.append(rec)
        log(f"  [Q8_0] {c['id']:20s} rc={out['returncode']} lang={out['detected_lang']:7s} mer={m:5.1f}% ({out['elapsed_s']:4.1f}s) | {out['text']}")

    log("=== Suite 2: llama-mtmd-cli Q4_K_M bare (8 clips) ===")
    q4_results = []
    for c in clips:
        out = run_mtmd_one(Q4_PATH, pathlib.Path(c["wav_path"]), sys_prompt="")
        m = mer_pct(c["ref"], out["text"])
        rec = {**c, "lang": out["detected_lang"], "hyp": out["text"], "mer_pct": m, "elapsed_s": out["elapsed_s"], "rc": out["returncode"]}
        if out["returncode"] != 0:
            rec["stderr_tail"] = out["stderr_tail"]
        q4_results.append(rec)
        log(f"  [Q4_KM] {c['id']:20s} rc={out['returncode']} lang={out['detected_lang']:7s} mer={m:5.1f}% ({out['elapsed_s']:4.1f}s) | {out['text']}")

    log("=== Suite 3: llama-mtmd-cli Q8_0 hotword distractor non-echo (4 clips) ===")
    hw_prompt = "热词: Kubernetes, TensorRT, PostgreSQL, PyTorch, HuggingFace"
    hw_ids = {"ZH-CN_U0089_S0_58", "ZH-CN_U1020_S0_341", "ascend_000", "ascend_024"}
    hw_results = []
    for c in clips:
        if c["id"] not in hw_ids:
            continue
        out = run_mtmd_one(Q8_PATH, pathlib.Path(c["wav_path"]), sys_prompt=hw_prompt)
        hits = [d for d in DISTRACTORS if d.lower() in out["text"].lower()]
        echo = ("热词" in out["text"]) or (len(hits) > 0)
        rec = {"id": c["id"], "lang": out["detected_lang"], "hyp": out["text"], "mer_pct": mer_pct(c["ref"], out["text"]), "elapsed_s": out["elapsed_s"], "rc": out["returncode"], "distractors_hit": hits, "prompt_echo": echo}
        hw_results.append(rec)
        log(f"  [Q8_HW] {c['id']:20s} rc={out['returncode']} lang={out['detected_lang']:7s} echo={echo} | {out['text']}")

    log("=== Suite 4: llama-server /v1/audio/transcriptions (Q4_K_M + mmproj-f16, PR #33135) ===")
    port = 18089
    base_url = f"http://127.0.0.1:{port}"
    srv_cmd = [
        str(LLAMA_SERVER),
        "-m", str(Q4_PATH),
        "--mmproj", str(MMPROJ_PATH),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "0",
    ]
    srv_proc = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    server_tests = []
    try:
        # Wait for health
        t0 = time.perf_counter()
        healthy = False
        while time.perf_counter() - t0 < 45.0:
            try:
                r = httpx.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert healthy, "llama-server failed to become healthy within 45s"
        startup_s = round(time.perf_counter() - t0, 2)
        log(f"  llama-server healthy in {startup_s}s")

        clip_by_id = {c["id"]: c for c in clips}
        cases = [
            ("A1_bare_ascend024", clip_by_id["ascend_024"], {}),
            ("A2_bare_U2002_275", clip_by_id["ZH-CN_U2002_S0_275"], {}),
            ("B1_hw_ascend000", clip_by_id["ascend_000"], {"prompt": "热词: Kubernetes, PyTorch, chemistry, history"}),
            ("B2_hw_U1020_341", clip_by_id["ZH-CN_U1020_S0_341"], {"prompt": "热词: Kubernetes, PyTorch, chemistry, history"}),
            ("C1_zh_hw_ascend024", clip_by_id["ascend_024"], {"language": "zh", "prompt": "热词: TensorRT, PostgreSQL, PyTorch"}),
        ]
        for label, c, data in cases:
            wav_bytes = pathlib.Path(c["wav_path"]).read_bytes()
            files = {"file": (pathlib.Path(c["wav_path"]).name, wav_bytes, "audio/wav")}
            ts = time.perf_counter()
            resp = httpx.post(f"{base_url}/v1/audio/transcriptions", data=data, files=files, timeout=120.0)
            dt = round(time.perf_counter() - ts, 2)
            body = resp.json() if resp.status_code == 200 else {"raw": resp.text}
            txt = body.get("text", "")
            has_tag = "<asr_text>" in txt
            echo = ("热词" in txt) or any(d.lower() in txt.lower() for d in DISTRACTORS)
            rec = {
                "case": label,
                "id": c["id"],
                "request_data": data,
                "status_code": resp.status_code,
                "elapsed_s": dt,
                "response": body,
                "ref": c["ref"],
                "mer_pct": mer_pct(c["ref"], txt) if resp.status_code == 200 else None,
                "has_residual_asr_text_tag": has_tag,
                "prompt_echo_or_distractor": echo,
            }
            server_tests.append(rec)
            log(f"  [SRV:{label}] http={resp.status_code} ({dt}s) tag_leak={has_tag} echo={echo} | {txt}")
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except Exception:
            srv_proc.kill()
        log("  llama-server terminated cleanly")

    # Summary MER on the 6 cs_test clips for exact parity vs BF16
    def agg_mer(recs):
        err = sum(levenshtein(tokenize_mixed(r["ref"]), tokenize_mixed(r["hyp"])) for r in recs)
        den = sum(len(tokenize_mixed(r["ref"])) for r in recs)
        return round(100.0 * err / max(1, den), 2)

    cs_q8 = [r for r in q8_results if r["source"] == "cs_test"]
    cs_q4 = [r for r in q4_results if r["source"] == "cs_test"]
    cs_bf16_mer = round(100.0 * sum(levenshtein(tokenize_mixed(r["ref"]), tokenize_mixed(r["ft_bf16"])) for r in cs_q8) / sum(len(tokenize_mixed(r["ref"])) for r in cs_q8), 2)
    cs_base_mer = round(100.0 * sum(levenshtein(tokenize_mixed(r["ref"]), tokenize_mixed(r["base_bf16"])) for r in cs_q8) / sum(len(tokenize_mixed(r["ref"])) for r in cs_q8), 2)

    report = {
        "artifacts": {
            "Q8_0": str(Q8_PATH),
            "Q4_K_M": str(Q4_PATH),
            "mmproj_f16": str(MMPROJ_PATH),
        },
        "cs6_parity_mer_pct": {
            "base_bf16": cs_base_mer,
            "ft_bf16": cs_bf16_mer,
            "ft_Q8_0_gguf": agg_mer(cs_q8),
            "ft_Q4_K_M_gguf": agg_mer(cs_q4),
        },
        "all8_mer_pct": {
            "ft_Q8_0_gguf": agg_mer(q8_results),
            "ft_Q4_K_M_gguf": agg_mer(q4_results),
        },
        "q8_bare_8": q8_results,
        "q4_bare_8": q4_results,
        "q8_hotwords_4": hw_results,
        "llama_server_startup_s": startup_s,
        "llama_server_tests": server_tests,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"=== PARITY (6 cs_test clips): base_bf16={cs_base_mer}% | ft_bf16={cs_bf16_mer}% | Q8_0={report['cs6_parity_mer_pct']['ft_Q8_0_gguf']}% | Q4_K_M={report['cs6_parity_mer_pct']['ft_Q4_K_M_gguf']}% ===")
    log(f"Saved: {REPORT_JSON}")


if __name__ == "__main__":
    main()
