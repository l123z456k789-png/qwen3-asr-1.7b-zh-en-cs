"""Stage A4: Strict zero-leakage assertion across all prepared train/dev pools vs frozen eval sets + C-drive audit."""
import json
import os
import pathlib
from datetime import datetime

from asr_eval_utils import EVAL_FROZEN_DIR, WORK, load_jsonl, verify_eval_frozen_sha256

PREP_DIR = WORK / "prepared"
REPORT_JSON = PREP_DIR / "stage_a4_leakage_report.json"


def norm_path(p: str | None) -> str:
    if not p:
        return ""
    return os.path.normcase(os.path.normpath(p))


def check_c_drive_caches() -> dict:
    home = pathlib.Path(os.environ.get("USERPROFILE") or pathlib.Path.home())
    local_app = pathlib.Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    targets = [
        str(home / ".cache"),
        str(local_app / "uv"),
        str(local_app / "pip"),
        str(home / ".modelscope"),
        str(home / ".huggingface"),
    ]
    out = {}
    for t in targets:
        p = pathlib.Path(t)
        if not p.exists():
            out[t] = {"exists": False}
            continue
        items = list(p.iterdir())
        latest = max(items, key=lambda x: x.stat().st_mtime) if items else None
        out[t] = {
            "exists": True,
            "count": len(items),
            "latest_name": latest.name if latest else None,
            "latest_mtime": datetime.fromtimestamp(latest.stat().st_mtime).isoformat(timespec="seconds") if latest else None,
        }
    return out


def main():
    sha = verify_eval_frozen_sha256(EVAL_FROZEN_DIR)

    # Load frozen eval sets
    cs_test = load_jsonl(EVAL_FROZEN_DIR / "cs_test_gold_nofil.jsonl")
    asc_test = load_jsonl(EVAL_FROZEN_DIR / "ascend_test.jsonl")
    emi_zh_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_zh_test.jsonl")
    emi_en_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_en_test.jsonl")

    cs_test_spks = {r["speaker"] for r in cs_test}
    cs_test_uids = {r["uid"] for r in cs_test}
    cs_test_paths = {norm_path(r.get("audio_path")) for r in cs_test if r.get("audio_path")}

    emi_zh_test_grps = {r["group_id"] for r in emi_zh_test}
    emi_zh_test_uids = {r["uid"] for r in emi_zh_test}
    emi_zh_test_paths = {norm_path(r.get("audio_path")) for r in emi_zh_test if r.get("audio_path")}

    emi_en_test_grps = {r["group_id"] for r in emi_en_test}
    emi_en_test_uids = {r["uid"] for r in emi_en_test}
    emi_en_test_paths = {norm_path(r.get("audio_path")) for r in emi_en_test if r.get("audio_path")}

    pools = {
        "cs_train_clean_ready": PREP_DIR / "cs_train_clean_ready.jsonl",
        "cs_train_fil_accepted": PREP_DIR / "cs_train_fil_accepted.jsonl",
        "cs_dev_clean_ready": PREP_DIR / "cs_dev_clean_ready.jsonl",
        "emilia_zh_scored": PREP_DIR / "emilia_zh_scored.jsonl",
        "emilia_zh_dev": PREP_DIR / "emilia_zh_dev.jsonl",
        "emilia_en_scored": PREP_DIR / "emilia_en_scored.jsonl",
        "emilia_en_dev": PREP_DIR / "emilia_en_dev.jsonl",
    }

    checks = {}
    all_pass = True
    for name, fp in pools.items():
        assert fp.exists(), f"Missing prepared pool: {fp}"
        rows = load_jsonl(fp)
        asc_rows = [r for r in rows if str(r.get("source", "")).lower().startswith("ascend")]
        uids = {r["uid"] for r in rows}
        paths = {norm_path(r.get("audio_path")) for r in rows if r.get("audio_path")}

        res = {"rows": len(rows), "ascend_rows": len(asc_rows)}
        if len(asc_rows) != 0:
            all_pass = False

        if name.startswith("cs_"):
            spks = {r["speaker"] for r in rows}
            ov_spk = spks & cs_test_spks
            ov_uid = uids & cs_test_uids
            ov_path = paths & cs_test_paths
            res["speaker_overlap"] = len(ov_spk)
            res["uid_overlap"] = len(ov_uid)
            res["path_overlap"] = len(ov_path)
            assert len(ov_spk) == 0, f"{name} speaker overlap with cs_test: {ov_spk}"
            assert len(ov_uid) == 0, f"{name} uid overlap with cs_test"
            assert len(ov_path) == 0, f"{name} path overlap with cs_test"
        elif name.startswith("emilia_zh_"):
            grps = {r["group_id"] for r in rows}
            ov_grp = grps & emi_zh_test_grps
            ov_uid = uids & emi_zh_test_uids
            ov_path = paths & emi_zh_test_paths
            res["group_id_overlap"] = len(ov_grp)
            res["uid_overlap"] = len(ov_uid)
            res["path_overlap"] = len(ov_path)
            assert len(ov_grp) == 0, f"{name} group_id overlap with emilia_zh_test: {ov_grp}"
            assert len(ov_uid) == 0, f"{name} uid overlap with emilia_zh_test"
            assert len(ov_path) == 0, f"{name} path overlap with emilia_zh_test"
        elif name.startswith("emilia_en_"):
            grps = {r["group_id"] for r in rows}
            ov_grp = grps & emi_en_test_grps
            ov_uid = uids & emi_en_test_uids
            ov_path = paths & emi_en_test_paths
            res["group_id_overlap"] = len(ov_grp)
            res["uid_overlap"] = len(ov_uid)
            res["path_overlap"] = len(ov_path)
            assert len(ov_grp) == 0, f"{name} group_id overlap with emilia_en_test: {ov_grp}"
            assert len(ov_uid) == 0, f"{name} uid overlap with emilia_en_test"
            assert len(ov_path) == 0, f"{name} path overlap with emilia_en_test"

        checks[name] = res

    # Also check train vs dev isolation
    cs_tr_spks = {r["speaker"] for r in load_jsonl(pools["cs_train_clean_ready"])} | {r["speaker"] for r in load_jsonl(pools["cs_train_fil_accepted"])}
    cs_dv_spks = {r["speaker"] for r in load_jsonl(pools["cs_dev_clean_ready"])}
    ez_tr_grps = {r["group_id"] for r in load_jsonl(pools["emilia_zh_scored"])}
    ez_dv_grps = {r["group_id"] for r in load_jsonl(pools["emilia_zh_dev"])}
    ee_tr_grps = {r["group_id"] for r in load_jsonl(pools["emilia_en_scored"])}
    ee_dv_grps = {r["group_id"] for r in load_jsonl(pools["emilia_en_dev"])}

    train_dev_ov = {
        "cs_speaker_overlap": len(cs_tr_spks & cs_dv_spks),
        "emilia_zh_group_overlap": len(ez_tr_grps & ez_dv_grps),
        "emilia_en_group_overlap": len(ee_tr_grps & ee_dv_grps),
    }
    assert all(v == 0 for v in train_dev_ov.values()), f"train/dev overlap detected: {train_dev_ov}"

    c_drive = check_c_drive_caches()
    report = {
        "status": "PASS" if all_pass else "FAIL",
        "frozen_sha256": sha,
        "pool_vs_frozen_eval": checks,
        "train_vs_dev_isolation": train_dev_ov,
        "c_drive_cache_check": c_drive,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A4] LEAKAGE ASSERT: {report['status']}", flush=True)
    for k, v in checks.items():
        print(f"  {k:24s}: {v}", flush=True)
    print(f"  train_vs_dev_isolation  : {train_dev_ov}", flush=True)
    print(f"  C-drive caches          : {c_drive}", flush=True)
    assert all_pass, "Leakage assertion failed!"


if __name__ == "__main__":
    main()
