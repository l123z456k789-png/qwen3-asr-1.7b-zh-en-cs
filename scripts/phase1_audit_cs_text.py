import json
import os
import pathlib
import re
from collections import Counter

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
IDX = WORK / "raw" / "cs_dialogue" / "index"
OUT = WORK / "tmp" / "cs_text_audit.json"


def normalize_text(txt: str) -> str:
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r'[\s，。！？,.!?、；："\'“”‘’（）()\[\]{}—…\-]+', "", txt)
    return txt.lower()


def main():
    info_path = IDX / "data/index/total_information/Information_Index.txt"
    info_lines = info_path.read_text(encoding="utf-8").splitlines()
    meta = {}
    for line in info_lines[1:]:
        parts = line.split("\t")
        if len(parts) < 9:
            continue
        spk, gender, age, region, device, topic, wav_id, tag = parts[:8]
        script = "\t".join(parts[8:])
        uid = wav_id[:-4] if wav_id.endswith(".wav") else wav_id
        meta[uid] = {
            "spk": spk,
            "gender": gender,
            "age": age,
            "region": region,
            "device": device,
            "topic": topic,
            "tag": tag,
            "script": script,
        }

    splits = {}
    spks = {}
    texts_norm = {}
    text_raw_exact = {}
    split_stats = {}

    for s in ["train", "dev", "test"]:
        rows = []
        for line in (IDX / f"data/index/short_wav/{s}/text").read_text(encoding="utf-8").splitlines():
            uid, txt = line.split(" ", 1)
            rows.append((uid, txt))
        splits[s] = rows
        spks[s] = set(meta[uid]["spk"] for uid, _ in rows if uid in meta)
        texts_norm[s] = Counter(normalize_text(txt) for _, txt in rows)
        text_raw_exact[s] = Counter(txt.strip() for _, txt in rows)
        tag_c = Counter(meta[uid]["tag"] for uid, _ in rows if uid in meta)
        missing_meta = sum(1 for uid, _ in rows if uid not in meta)
        split_stats[s] = {
            "count": len(rows),
            "unique_spks": len(spks[s]),
            "missing_meta": missing_meta,
            "tags": dict(tag_c),
        }
        print(f"[{s}] n={len(rows)}, unique_spks={len(spks[s])}, missing_meta={missing_meta}, tags={dict(tag_c)}")

    # Check speaker overlap
    spk_overlaps = {}
    print("\n=== Speaker Overlaps ===")
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        ov = sorted(spks[a] & spks[b])
        spk_overlaps[f"{a}_{b}"] = ov
        print(f"  {a} & {b}: {len(ov)} -> {ov[:15]}")

    # Check session ID overlap from uid (e.g. ZH-CN_U0001_S0_2 -> ZH-CN_U0001_S0)
    def session_of(uid):
        return "_".join(uid.split("_")[:-1])

    sess = {s: set(session_of(uid) for uid, _ in splits[s]) for s in splits}
    print("\n=== Session Overlaps ===")
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        ov = sorted(sess[a] & sess[b])
        print(f"  {a} & {b}: {len(ov)}")

    # Check conversation pair overlap (Information_Index? check uid Uxxxx)
    def spk_from_uid(uid):
        m = re.search(r"_U(\d+)_", uid)
        return m.group(1) if m else uid
    uid_spks = {s: set(spk_from_uid(uid) for uid, _ in splits[s]) for s in splits}
    print("\n=== UID Speaker Overlaps ===")
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        ov = sorted(uid_spks[a] & uid_spks[b])
        print(f"  {a} & {b}: {len(ov)}")

    # Check text overlap
    text_overlaps = {}
    print("\n=== Normalized Text Overlaps ===")
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        ov = set(texts_norm[a]) & set(texts_norm[b])
        ov_len6 = sorted([x for x in ov if len(x) >= 6])
        ov_len10 = sorted([x for x in ov if len(x) >= 10])
        text_overlaps[f"{a}_{b}"] = {
            "total": len(ov),
            "len_ge_6": len(ov_len6),
            "len_ge_10": len(ov_len10),
            "samples_len_ge_10": ov_len10[:10],
        }
        print(f"  {a} & {b}: total={len(ov)}, len>=6={len(ov_len6)}, len>=10={len(ov_len10)}")
        for x in ov_len10[:5]:
            print(f"    ov10: {x}")

    # Inline tags analysis
    all_rows = [(s, uid, txt) for s in ["train", "dev", "test"] for uid, txt in splits[s]]
    tag_re = re.compile(r"<[^>]+>")
    tag_cnt = Counter()
    for _, _, txt in all_rows:
        for m in tag_re.findall(txt):
            tag_cnt[m] += 1
    info_tag_cnt = Counter()
    for m in meta.values():
        for t in tag_re.findall(m["script"]):
            info_tag_cnt[t] += 1
    print("\n=== All <...> tags in short_wav/text ===")
    for k, v in tag_cnt.most_common(30):
        print(f"  {k}: {v}")
    print("=== All <...> tags in Information_Index script ===")
    for k, v in info_tag_cnt.most_common(30):
        print(f"  {k}: {v}")

    # Check text vs Information_Index script differences
    diff_samples = []
    for s, uid, txt in all_rows:
        if uid in meta and txt.strip() != meta[uid]["script"].strip():
            diff_samples.append((s, uid, txt, meta[uid]["script"]))
    print(f"\n=== short_wav/text != Information_Index script: {len(diff_samples)} / {len(all_rows)} ===")
    for s, uid, t1, t2 in diff_samples[:5]:
        print(f"  [{uid}]\n    text  : {t1}\n    script: {t2}")

    # Fillers & <FIL/> co-occurrence
    filler_stats = {}
    print("\n=== Fillers & Tag Rates ===")
    for kw in ["<FIL/>", "<SPK/>", "<NON/>", "嗯", "呃", "啊", "哦", "唉", "哎", "那个", "就是说", "uh", "um", "like", "you know"]:
        if kw.isascii() and kw.isalpha():
            pat = re.compile(r"\b" + re.escape(kw) + r"\b", re.I)
            c = sum(1 for _, _, txt in all_rows if pat.search(txt))
        else:
            c = sum(1 for _, _, txt in all_rows if kw in txt)
        filler_stats[kw] = c
        print(f"  {kw!r:12s}: {c:6d} ({c/len(all_rows)*100:5.2f}%)")

    # Specifically inspect <FIL/> context: what chars immediately precede and follow <FIL/>
    fil_rows = [(s, uid, txt) for s, uid, txt in all_rows if "<FIL/>" in txt]
    fil_adj_filler = 0
    fil_same_utt_filler = 0
    fil_neighbors = Counter()
    fil_word_before = Counter()
    fil_word_after = Counter()
    for _, _, txt in fil_rows:
        if any(w in txt for w in ["嗯", "呃", "啊", "哦", "哎", "额"]):
            fil_same_utt_filler += 1
        for m in re.finditer(r"(.{0,4})<FIL/>(.{0,4})", txt):
            pre, post = m.group(1), m.group(2)
            if any(w in pre[-2:] or w in post[:2] for w in ["嗯", "呃", "啊", "哦", "哎", "额"]):
                fil_adj_filler += 1
            fil_word_before[pre[-1:] if pre else "^"] += 1
            fil_word_after[post[:1] if post else "$"] += 1
            fil_neighbors[f"{pre[-2:]}|<FIL/>|{post[:2]}"] += 1

    print(f"\n=== <FIL/> Detailed Analysis (rows={len(fil_rows)}) ===")
    total_fil_occ = sum(txt.count("<FIL/>") for _, _, txt in fil_rows)
    print(f"  total <FIL/> occurrences: {total_fil_occ}")
    print(f"  rows with <FIL/> AND any of 嗯/呃/啊/哦/哎/额: {fil_same_utt_filler} ({fil_same_utt_filler/max(1,len(fil_rows))*100:.2f}%)")
    print(f"  <FIL/> occ immediately adjacent (±2 chars) to 嗯/呃/啊/哦/哎/额: {fil_adj_filler} ({fil_adj_filler/max(1,total_fil_occ)*100:.2f}%)")
    print("  top chars before <FIL/>:", fil_word_before.most_common(12))
    print("  top chars after  <FIL/>:", fil_word_after.most_common(12))
    print("  top neighbor patterns:", fil_neighbors.most_common(12))

    # Compare filler rate in rows WITH <FIL/> vs WITHOUT <FIL/>
    non_fil_rows = [(s, uid, txt) for s, uid, txt in all_rows if "<FIL/>" not in txt]
    for w in ["嗯", "呃", "啊", "额", "uh", "um"]:
        if w.isascii():
            pat = re.compile(r"\b" + w + r"\b", re.I)
            c_with = sum(1 for _, _, t in fil_rows if pat.search(t))
            c_without = sum(1 for _, _, t in non_fil_rows if pat.search(t))
        else:
            c_with = sum(1 for _, _, t in fil_rows if w in t)
            c_without = sum(1 for _, _, t in non_fil_rows if w in t)
        print(f"  {w!r} rate: in <FIL/> rows={c_with}/{len(fil_rows)} ({c_with/max(1,len(fil_rows))*100:.2f}%), in non-<FIL/> rows={c_without}/{len(non_fil_rows)} ({c_without/max(1,len(non_fil_rows))*100:.2f}%)")

    # Spaced acronyms, digits, case, punctuation
    spaced_acro = []
    has_digit = 0
    has_cn_num = 0
    has_upper_word = 0
    has_all_lower_en = 0
    has_cjk_punct = 0
    has_ascii_punct = 0
    has_no_end_punct = 0
    for s, uid, txt in all_rows:
        m = re.findall(r"(?<![A-Za-z])(?:[A-Z]\s+){1,}[A-Z](?![A-Za-z])", txt)
        if m:
            spaced_acro.append((uid, m, txt))
        if re.search(r"\d", txt):
            has_digit += 1
        if re.search(r"[零一二三四五六七八九十百千万亿两]", txt):
            has_cn_num += 1
        if re.search(r"\b[A-Z]{2,}\b", txt):
            has_upper_word += 1
        if re.search(r"\b[a-z]{2,}\b", txt):
            has_all_lower_en += 1
        if re.search(r"[，。！？、；：“”‘’]", txt):
            has_cjk_punct += 1
        if re.search(r"[,.!?;:]", txt):
            has_ascii_punct += 1
        clean_end = re.sub(r"<[^>]+>", "", txt).strip()
        if clean_end and clean_end[-1] not in "。！？.!?":
            has_no_end_punct += 1

    print("\n=== Formatting Stats ===")
    print(f"  spaced single uppercase (e.g. 'I B M' / 'A I'): {len(spaced_acro)} ({len(spaced_acro)/len(all_rows)*100:.2f}%)")
    for uid, m, txt in spaced_acro[:8]:
        print(f"    [{uid}] {m} -> {txt}")
    print(f"  Arabic digits \\d: {has_digit} ({has_digit/len(all_rows)*100:.2f}%)")
    print(f"  Chinese numerals: {has_cn_num} ({has_cn_num/len(all_rows)*100:.2f}%)")
    print(f"  ALL-CAPS EN >=2 chars: {has_upper_word} ({has_upper_word/len(all_rows)*100:.2f}%)")
    print(f"  lowercase EN >=2 chars: {has_all_lower_en} ({has_all_lower_en/len(all_rows)*100:.2f}%)")
    print(f"  CJK punct: {has_cjk_punct} ({has_cjk_punct/len(all_rows)*100:.2f}%)")
    print(f"  ASCII punct: {has_ascii_punct} ({has_ascii_punct/len(all_rows)*100:.2f}%)")
    print(f"  No ending punct: {has_no_end_punct} ({has_no_end_punct/len(all_rows)*100:.2f}%)")

    # Collect sample texts (raw, unedited!)
    mix_fil_samples = []
    mix_clean_samples = []
    cn_samples = []
    for s, uid, txt in all_rows:
        tag = meta.get(uid, {}).get("tag", "")
        if tag == "<MIX>" and "<FIL/>" in txt and len(txt) >= 25 and len(mix_fil_samples) < 12:
            mix_fil_samples.append({"split": s, "uid": uid, "tag": tag, "text": txt})
        elif tag == "<MIX>" and "<FIL/>" not in txt and "<SPK/>" not in txt and "<NON/>" not in txt and len(txt) >= 25 and len(mix_clean_samples) < 6:
            mix_clean_samples.append({"split": s, "uid": uid, "tag": tag, "text": txt})
        elif tag == "<CN>" and len(txt) >= 20 and len(cn_samples) < 2:
            cn_samples.append({"split": s, "uid": uid, "tag": tag, "text": txt})

    # Also grab some samples where <FIL/> is inside CS sentence with English & Chinese around it
    result = {
        "split_stats": split_stats,
        "speaker_overlaps": spk_overlaps,
        "text_overlaps": text_overlaps,
        "tags_in_text": dict(tag_cnt.most_common(30)),
        "tags_in_info": dict(info_tag_cnt.most_common(30)),
        "diff_text_vs_info_count": len(diff_samples),
        "filler_stats": filler_stats,
        "fil_analysis": {
            "fil_rows": len(fil_rows),
            "fil_total_occ": total_fil_occ,
            "fil_same_utt_filler": fil_same_utt_filler,
            "fil_adj_filler": fil_adj_filler,
            "top_before": fil_word_before.most_common(12),
            "top_after": fil_word_after.most_common(12),
        },
        "formatting": {
            "spaced_acro_count": len(spaced_acro),
            "spaced_acro_samples": spaced_acro[:8],
            "has_digit": has_digit,
            "has_cn_num": has_cn_num,
            "has_upper_word": has_upper_word,
            "has_all_lower_en": has_all_lower_en,
            "has_cjk_punct": has_cjk_punct,
            "has_ascii_punct": has_ascii_punct,
            "has_no_end_punct": has_no_end_punct,
        },
        "samples": {
            "mix_fil_12": mix_fil_samples,
            "mix_clean_6": mix_clean_samples,
            "cn_2": cn_samples,
        },
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved audit JSON to {OUT}")


if __name__ == "__main__":
    main()
