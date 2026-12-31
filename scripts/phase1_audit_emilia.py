"""Audit extracted Emilia-YODAS ZH & EN subsets (counts, hours, groups, trad-char, punct, fillers, samples)."""
import json
import os
import pathlib
import re
from collections import Counter

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
EMI = WORK / "raw" / "emilia_yodas"
OUT = WORK / "tmp" / "emilia_audit.json"

# Common Traditional-only Chinese chars (subset sufficient for reliable heuristic rate estimation;
# we avoid ambiguous chars like 后/发/面/台/只/里/干/松/范/余)
TRAD_ONLY_RE = re.compile(
    r"[這個們來為說時會過學對還開實動國業關間電經發機產長點種體處無現話應動點見開與給從進將"
    r"當總該義問讓並員車馬風鳥魚書畫圖語識記買賣價錢銀鐵鋼鏡鐘門問開關聞聽聲頭臉眼耳鼻"
    r"飛食飲飯飽館養餘餓體骨髮鮮麗鹽麵黃黑龍齊齒黨點數覺網線紅綠藍白總經紀組結絡續維練"
    r"織統絕緊終繼級約納純紙級紛細紹條雙隻難雜雞離雲零霧霜露靜響頂項順須預頓領顆題額風"
    r"嗎呢吧啊呀哦嗯啦哩喔唷哪誰這裏邊進運動達遠近過還邊選錯銀針錄錯鐵鍋長門]"
)
# Tighter Traditional-only set (strictly NOT in simplified GB2312)
STRICT_TRAD_CHARS = set(
    "這個們來為說時會過學對還開實動國業關間電經機產長點種體處無現話應見與給從進將"
    "當總該義問讓並員車馬風鳥魚書畫圖語識記買賣價錢銀鐵鋼鏡鐘門聞聽聲頭臉眼耳鼻"
    "飛飲飯飽館養餓骨鮮麗鹽麵黃龍齊齒黨數覺網線紅綠藍總紀組結絡續維練"
    "織統絕緊終繼級約納純紙紛細紹條雙隻難雜雞離雲霧靜響頂項順須預頓領顆題額"
    "嗎"  # placeholder removed below
)
# Remove simplified chars that slipped in!
STRICT_TRAD_SET = set(
    "這個們來為說時會過學對還開實動國業關間電經機產點種體處無現話應見與給從進將"
    "當總該義問讓並員車馬風鳥魚書畫圖語識記買賣價錢銀鐵鋼鏡鐘門聞聽聲頭臉眼"
    "飛飲飯飽館養餓鮮麗鹽麵龍齊齒黨數覺網線紅綠藍紀組結絡續維練織統絕緊終繼"
    "級約納純紙紛細紹條雙隻難雜雞離雲靜響頂項順須預頓領顆題額廣東台灣華語"
    "堯廠慶寫專審層屬歲歸殘殺氣匯漢決況準溫滅燈營爭獨獅獄環畫畢異發療監督"
    "確禮離窮競筆節類糧緊縣縫縮缺羅職聯勝腦腳腸膽臨舉舊莊華營葉萬著蓋藥處"
    "虛號蟲衛裝補製複規親觀觸訴詞詳誤認誘說請論諸證講謝謹識變讓貝負財貧貨"
    "貫貴買貸費貼賀資賈賦質賭賴贊贏趕趙趨跡踐蹈踴身輕載輸轉農這通速連週進"
    "逸達違遙遞遠適遷選遺鄰鄭鄉配醫採釋量鑑鑽閃閉開閑閣閥隊際陸陳陰陽隱雙"
    "雪雷需靈震麵音頁風飄館馬驅驗高髮鬥魚鳥鶴黃齊齒龍龜"
)
# Subtract any char that happens to be identical in simplified Chinese
SIMP_SAME = set("嗎吗问啊长点发话开见给从将当该义问并电")
# Better: use unicode-encoded strict trad-only chars commonly appearing in Emilia ZH
STRICT_TRAD_RE = re.compile(
    r"[這個們來為說時會過學對還開實動國業關間電經機產長點種體處無現話應見與給從進將當總該義"
    r"讓並員車馬風鳥魚書畫圖語識記買賣價錢銀鐵鋼鏡鐘門聞聽聲頭臉眼飛飲飯飽館養餓鮮麗鹽麵龍"
    r"齊齒黨數覺網線紅綠藍紀組結絡續維練織統絕緊終繼級約納純紙紛細紹條雙隻難雜雞離雲靜響"
    r"頂項順須預頓領顆題額廣東灣華語堯廠慶寫專審層屬歲歸殘殺氣匯漢決況準溫滅燈營爭獨獅環"
    r"畢異療督確禮窮競筆節類糧縣縫縮缺羅職聯勝腦腳腸膽臨舉舊莊萬著蓋藥虛號蟲衛裝補製複規"
    r"親觀觸訴詞詳誤認誘請論諸證講謝謹變貝負財貧貨貫貴貸費貼賀資賈賦質賭賴贊贏趕趙趨跡踐"
    r"輕載輸轉連週逸違遙遞遠適遷選遺鄰鄭鄉配醫採釋鑑鑽閃閉閑閣閥隊際陸陳陰陽隱震飄驅驗髮]"
)
STRICT_TRAD_RE = re.compile(
    r"[這個們來為說時會過學對還開實動國業關間電經機產點種體處無現話應見與給從進將當總該義"
    r"讓並員車馬風鳥魚書畫圖語識記買賣價錢銀鐵鋼鏡鐘聞聽聲頭臉眼飛飲飯飽館養餓鮮麗鹽麵龍"
    r"齊齒黨數覺網線紅綠藍紀組結絡續維練織統絕緊終繼級約納純紙紛細紹條雙隻難雜雞離雲靜響"
    r"頂項順須預頓領顆題額堯廠慶寫專審層屬歲歸殘殺氣匯漢決況準溫滅燈營爭獨獅環畢異療督確"
    r"禮窮競筆節類糧縣縫縮缺羅職聯勝腦腳腸膽臨舉舊莊萬著蓋藥虛號蟲衛裝補製複規親觀觸訴詞"
    r"詳誤認誘請論諸證講謝謹變貝負財貧貨貫貴貸費貼賀資賈賦質賭賴贊贏趕趙趨跡踐輕載輸轉連"
    r"週逸違遙遞遠適遷選遺鄰鄭鄉醫採釋鑑鑽閃閉閑閣閥隊際陸陳陰陽隱震飄驅驗髮]"
)


def detect_trad_gbk(text: str) -> list:
    """Any CJK char that encodes in Big5 but NOT in GB2312 (true Traditional-only chars!)."""
    hits = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            try:
                ch.encode("gb2312")
            except UnicodeEncodeError:
                hits.append(ch)
    return hits


def main():
    summary = {}
    for lang in ["ZH", "EN"]:
        mp = EMI / lang / "manifest.jsonl"
        if not mp.exists():
            print(f"[{lang}] manifest missing!")
            continue
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        total_sec = sum(r["duration"] for r in rows)
        groups = set(r["group_id"] for r in rows)
        shards = Counter(r["shard"] for r in rows)
        durs = [r["duration"] for r in rows]
        dns = [r["dnsmos"] for r in rows]

        info = {
            "count": len(rows),
            "total_sec": round(total_sec, 2),
            "total_hours": round(total_sec / 3600.0, 3),
            "unique_groups": len(groups),
            "shards_used": dict(sorted(shards.items())),
            "dur_min": round(min(durs), 2) if durs else 0,
            "dur_max": round(max(durs), 2) if durs else 0,
            "dur_gt_30": sum(1 for d in durs if d > 30.0),
            "dnsmos_min": round(min(dns), 3) if dns else 0,
            "dnsmos_mean": round(sum(dns) / len(dns), 3) if dns else 0,
        }

        if lang == "ZH":
            trad_rows = 0
            mixed_punct_rows = 0
            ascii_punct_rows = 0
            cjk_punct_rows = 0
            filler_rows = 0
            trad_samples = []
            dirty_punct_samples = []
            for r in rows:
                t = r["text"]
                th = detect_trad_gbk(t)
                has_cjk_p = bool(re.search(r"[，。！？、；：“”‘’]", t))
                has_asc_p = bool(re.search(r"[,.!?;:]", t))
                if th:
                    trad_rows += 1
                    if len(trad_samples) < 3 and len(t) >= 20:
                        trad_samples.append({"uid": r["uid"], "duration": round(r["duration"], 2), "dnsmos": round(r["dnsmos"], 3), "trad_chars": sorted(set(th)), "text": t})
                if has_cjk_p:
                    cjk_punct_rows += 1
                if has_asc_p:
                    ascii_punct_rows += 1
                if has_cjk_p and has_asc_p:
                    mixed_punct_rows += 1
                    if len(dirty_punct_samples) < 3 and len(t) >= 20 and r["uid"] not in {s["uid"] for s in trad_samples}:
                        dirty_punct_samples.append({"uid": r["uid"], "duration": round(r["duration"], 2), "dnsmos": round(r["dnsmos"], 3), "text": t})
                if any(w in t for w in ["嗯", "呃", "啊", "哦", "哎"]):
                    filler_rows += 1

            info["trad_rows_non_gb2312"] = trad_rows
            info["trad_pct"] = round(trad_rows / max(1, len(rows)) * 100, 2)
            info["cjk_punct_pct"] = round(cjk_punct_rows / max(1, len(rows)) * 100, 2)
            info["ascii_punct_pct"] = round(ascii_punct_rows / max(1, len(rows)) * 100, 2)
            info["mixed_punct_rows"] = mixed_punct_rows
            info["mixed_punct_pct"] = round(mixed_punct_rows / max(1, len(rows)) * 100, 2)
            info["zh_filler_pct"] = round(filler_rows / max(1, len(rows)) * 100, 2)
            # Pick 5 showcase samples (dirty trad/punct first!)
            samples = (trad_samples[:3] + dirty_punct_samples[:2])
            if len(samples) < 5:
                seen = {s["uid"] for s in samples}
                for r in rows:
                    if r["uid"] not in seen and len(r["text"]) >= 20:
                        samples.append({"uid": r["uid"], "duration": round(r["duration"], 2), "dnsmos": round(r["dnsmos"], 3), "text": r["text"]})
                        if len(samples) >= 5:
                            break
            info["samples_5"] = samples
        else:
            filler_re = re.compile(r"\b(uh|um|er|ah|hmm|you know|i mean|like)\b", re.I)
            strict_filler_re = re.compile(r"\b(uh|um|er|hmm)\b", re.I)
            broad_cnt = 0
            strict_cnt = 0
            like_yk_cnt = 0
            kw_counts = Counter()
            filler_samples = []
            clean_samples = []
            for r in rows:
                t = r["text"]
                has_b = bool(filler_re.search(t))
                has_s = bool(strict_filler_re.search(t))
                if has_b:
                    broad_cnt += 1
                    for m in filler_re.findall(t.lower()):
                        kw_counts[m] += 1
                if has_s:
                    strict_cnt += 1
                    if len(filler_samples) < 3 and len(t) >= 35:
                        filler_samples.append({"uid": r["uid"], "duration": round(r["duration"], 2), "dnsmos": round(r["dnsmos"], 3), "text": t})
                if re.search(r"\b(you know|like)\b", t, re.I):
                    like_yk_cnt += 1
                if not has_b and len(clean_samples) < 2 and 40 <= len(t) <= 180:
                    clean_samples.append({"uid": r["uid"], "duration": round(r["duration"], 2), "dnsmos": round(r["dnsmos"], 3), "text": t})
            info["en_strict_filler_rows"] = strict_cnt
            info["en_strict_filler_pct"] = round(strict_cnt / max(1, len(rows)) * 100, 2)
            info["en_broad_filler_rows"] = broad_cnt
            info["en_broad_filler_pct"] = round(broad_cnt / max(1, len(rows)) * 100, 2)
            info["en_you_know_or_like_pct"] = round(like_yk_cnt / max(1, len(rows)) * 100, 2)
            info["en_filler_keyword_counts"] = dict(kw_counts.most_common())
            info["samples_5"] = (filler_samples[:3] + clean_samples[:2])

        summary[lang] = info
        print(f"[{lang}]", json.dumps({k: v for k, v in info.items() if k != "samples_5"}, ensure_ascii=False))

    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Emilia audit to {OUT}")


if __name__ == "__main__":
    main()
