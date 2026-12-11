"""أخبار الشركات من Google News (عربي + إنجليزي) → مؤشرات للموديل.

قاعدة ذهبية: المؤشر بتاع يوم D بيتحسب من الأخبار اللي اتنشرت **قبل الساعة 2:00 يوم D** بس
(نفس لحظة القرار) — مفيش أي خبر من المستقبل.

التخزين: data/news/<SYMBOL>.json  →  [{"t": عنوان, "src": مصدر, "ts": وقت النشر UTC ISO, "lang": ar/en}]
"""
from __future__ import annotations

import html as _html
import json
import re
import threading
import time
import urllib.parse as up
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import requests

from . import config

NEWS_DIR = config.DATA_DIR / "news"
NEWS_DIR.mkdir(exist_ok=True)
NAMES_PATH = config.DATA_DIR / "names_ar.json"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_lock = threading.Lock()

# ───────────── أسماء الشركات بالعربي (نفس الأسامي القصيرة اللي في ثاندر) ─────────────


def arabic_names(refresh: bool = False) -> dict[str, str]:
    if NAMES_PATH.exists() and not refresh:
        return json.loads(NAMES_PATH.read_text(encoding="utf-8"))
    body = {"columns": ["name", "description"], "range": [0, 600],
            "filter": [{"left": "type", "operation": "equal", "right": "stock"}], "options": {"lang": "ar"}}
    r = requests.post("https://scanner.tradingview.com/egypt/scan", json=body, timeout=20)
    r.raise_for_status()
    out = {}
    for item in r.json()["data"]:
        sym, desc = item["d"]
        if desc and re.search(r"[؀-ۿ]", desc):
            out[sym] = desc.strip()
    out.update({k: v for k, v in config.NAMES.items() if k not in out})
    NAMES_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


_EN_JUNK = r"\b(s\.?a\.?e\.?|sae|co\.?|company|corp\.?|corporation|group|holding|holdings|for|and|the|plc|ltd|inc|egypt|egyptian|&)\b"


def _short_en(desc: str) -> str:
    s = re.sub(r"\(.*?\)|-.*$", " ", desc or "")
    s = re.sub(_EN_JUNK, " ", s, flags=re.I)
    words = [w for w in re.sub(r"[^\w\s]", " ", s).split() if len(w) > 1]
    return " ".join(words[:3])


def queries(sym: str, ar: dict[str, str], en: dict[str, str]) -> list[tuple[str, str]]:
    """(لغة، جملة البحث). الاسم بين علامات تنصيص + كلمة بورصة عشان نقلل الأخبار الغلط."""
    q = []
    if sym in ar:
        q.append(("ar", f'"{ar[sym]}" (سهم OR البورصة OR أرباح OR الشركة)'))
    short = _short_en(en.get(sym, ""))
    if short:
        q.append(("en", f'"{short}" (EGX OR shares OR stock OR Egypt)'))
    return q


# ───────────── الجلب ─────────────
def _rss(query: str, lang: str, after: str | None = None, before: str | None = None) -> list[dict] | None:
    q = query + (f" after:{after}" if after else "") + (f" before:{before}" if before else "")
    hl = "ar&gl=EG&ceid=EG:ar" if lang == "ar" else "en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={up.quote(q)}&hl={hl}"
    for attempt in range(6):
        try:
            r = requests.get(url, headers=UA, timeout=25)
            if r.status_code == 200:
                break
            if r.status_code in (429, 503):
                time.sleep(90 * (attempt + 1))   # جوجل قفل مؤقتًا («Sorry») — نستنى ونعيد نفس الفترة
                continue
            return None
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
    else:
        return None
    out = []
    for block in re.findall(r"<item>(.*?)</item>", r.text, re.S):
        t = re.search(r"<title>(.*?)</title>", block, re.S)
        d = re.search(r"<pubDate>(.*?)</pubDate>", block, re.S)
        s = re.search(r"<source[^>]*>(.*?)</source>", block, re.S)
        if not (t and d):
            continue
        title = _html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", t.group(1))).strip()
        src = _html.unescape(s.group(1)).strip() if s else ""
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        try:
            ts = parsedate_to_datetime(d.group(1)).astimezone(tz=None)
        except (TypeError, ValueError):
            continue
        out.append({"t": title, "src": src, "ts": pd.Timestamp(ts).tz_convert("UTC").isoformat(), "lang": lang})
    return out


def _path(sym: str):
    return NEWS_DIR / f"{sym}.json"


def load(sym: str) -> list[dict]:
    p = _path(sym)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _save(sym: str, items: list[dict]):
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["ts"]):
        key = re.sub(r"\W+", "", it["t"])[:80]
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    _path(sym).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def _windows(start: str, end: str, months: int):
    a = pd.Timestamp(start)
    end = pd.Timestamp(end)
    while a < end:
        b = min(a + pd.DateOffset(months=months), end)
        yield a, b
        a = b


def backfill(sym: str, ar: dict, en: dict, start: str = "2021-06-01", months: int = 6, pause: float = 3.0) -> int:
    """يجيب أرشيف أخبار السهم على فترات (جوجل بيرجّع 100 خبر بالكتير في البحث الواحد — لو اتملت نقسم الفترة)."""
    items = load(sym)
    end = (pd.Timestamp.now() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for lang, q in queries(sym, ar, en):
        stack = list(_windows(start, end, months))
        while stack:
            a, b = stack.pop(0)
            got = _rss(q, lang, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"))
            time.sleep(pause)
            if got is None:
                continue
            if len(got) >= 95 and (b - a).days > 12:      # الفترة اتملت → قسّمها نصين
                mid = a + (b - a) / 2
                stack[:0] = [(a, mid.normalize()), (mid.normalize(), b)]
                continue
            items += got
    with _lock:
        _save(sym, items)
    return len(load(sym))


def update(sym: str, ar: dict, en: dict) -> int:
    """آخر أسبوع بس — للتحديث اليومي."""
    items = load(sym)
    for lang, q in queries(sym, ar, en):
        got = _rss(q + " when:7d", lang)
        if got:
            items += got
    _save(sym, items)
    return len(items)


def update_many(symbols, workers: int = 1, full: bool = False, start: str = "2021-06-01", progress=None):
    from . import data
    ar, en = arabic_names(), data.english_names()
    done = 0
    fn = (lambda s: backfill(s, ar, en, start)) if full else (lambda s: update(s, ar, en))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for s, n in zip(symbols, ex.map(fn, symbols)):
            done += 1
            if progress:
                progress(done / len(symbols), s, n)


# ───────────── تصنيف الخبر ─────────────
EVENTS = {
    "earn": r"أرباح|ربح|نتائج أعمال|القوائم المالية|صافي الربح|إيرادات|profit|earnings|results|revenue",
    "div": r"توزيع|كوبون|كوبونات|dividend|payout",
    "bonus": r"مجاني|مجانية|تجزئة|bonus share|stock split|split",
    "capital": r"زيادة رأس(?: ال)?مال|اكتتاب|rights issue|capital increase",
    "deal": r"استحواذ|صفقة|اندماج|عقد|تعاقد|مشروع جديد|توسع|acqui|merger|deal|contract|agreement|stake",
    "bad": r"خسائر|خسارة|تراجع أرباح|انخفاض أرباح|غرامة|إيقاف|وقف التداول|شطب|تحقيق|دعوى|loss|losses|fine|suspend|delist|lawsuit|probe",
}
_EV = {k: re.compile(v, re.I) for k, v in EVENTS.items()}
POS = re.compile(r"ارتفاع|نمو|قفز|زيادة|يرتفع|تصدر الارتفاعات|أعلى|قياسي|rise|jump|surge|growth|record|gain", re.I)
NEG = re.compile(r"تراجع|انخفاض|هبوط|خسائر|يتراجع|تصدر الانخفاضات|أدنى|fall|drop|decline|plunge|loss", re.I)


_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي"})
_KEYS_CACHE: dict[str, list[str]] = {}
# كلمات عامة متنفعش لوحدها كاسم شركة (فوري = «فوري» بمعنى حالًا، البنك = أي بنك …)
_AR_COMMON = {"البنك", "بنك", "المصريه", "مصر", "العربيه", "الدوليه", "الوطنيه", "القاهره", "الاسكندريه", "الدلتا",
              "للاستثمار", "للتنميه", "الشركه", "القابضه", "العامه", "المتحده", "الاهلي", "فوري", "للاتصالات"}
_EN_COMMON = {"commercial", "golden", "telecom", "national", "egyptian", "international", "united", "delta", "general",
              "arab", "cairo", "alexandria", "misr", "egypt", "investment", "investments", "development", "industries"}


def _norm(s: str) -> str:
    return re.sub(r"[ً-ْـ]", "", str(s)).translate(_AR_NORM).lower()


def _keys(sym: str) -> list[str]:
    """الكلمات اللي لازم تظهر في عنوان الخبر عشان نعتبره عن الشركة دي (مش خبر عام عن السوق)."""
    if sym in _KEYS_CACHE:
        return _KEYS_CACHE[sym]
    from . import data
    keys = [sym.lower()]
    ar = arabic_names().get(sym, "")
    if ar:
        keys.append(_norm(ar))
        words = [w for w in _norm(ar).split() if len(w) >= 5 and w not in _AR_COMMON]
        if words and len(_norm(ar).split()) > 1:
            keys.append(words[0])
    en = _short_en(data.english_names().get(sym, ""))
    if en:
        keys.append(en.lower())
        first = en.split()[0].lower()
        if len(first) >= 5 and first not in _EN_COMMON:
            keys.append(first)
    keys = [k for k in keys if k not in _AR_COMMON]
    _KEYS_CACHE[sym] = keys
    return keys


def frame(sym: str, relevant_only: bool = True) -> pd.DataFrame:
    items = load(sym)
    if not items:
        return pd.DataFrame(columns=["ts", "t"] + list(EVENTS) + ["tone"])
    df = pd.DataFrame(items)
    if relevant_only:
        keys = _keys(sym)
        df = df[df["t"].map(lambda t: any(k in _norm(t) for k in keys))]
        if df.empty:
            return pd.DataFrame(columns=["ts", "t"] + list(EVENTS) + ["tone"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None)
    for k, rx in _EV.items():
        df[k] = df["t"].str.contains(rx).astype(int)
    df["tone"] = df["t"].str.count(POS) - df["t"].str.count(NEG)
    return df.sort_values("ts")


NEWS_FEATURES = ["news_1d", "news_5d", "news_surge", "news_tone5", "ev_earn5", "ev_div5", "ev_bonus5",
                 "ev_capital5", "ev_deal5", "ev_bad5", "news_days_since"]


def features(sym: str, dates: pd.Series, decision_hour: int = 14) -> pd.DataFrame:
    """مؤشرات الأخبار لكل يوم قرار — من الأخبار اللي اتنشرت قبل الساعة 2:00 في اليوم ده بس."""
    dates = pd.to_datetime(pd.Series(dates)).dt.normalize()
    out = pd.DataFrame(index=dates.index, columns=NEWS_FEATURES, dtype=float)
    df = frame(sym)
    if df.empty:
        out[:] = 0.0
        out["news_days_since"] = 365.0
        return out
    ts = df["ts"].to_numpy(dtype="datetime64[ns]")
    cut = (dates + pd.Timedelta(hours=decision_hour)).to_numpy(dtype="datetime64[ns]")

    def window(days):
        lo = np.searchsorted(ts, cut - np.timedelta64(days, "D"), side="right")
        hi = np.searchsorted(ts, cut, side="left")
        return lo, hi

    cs = {c: np.concatenate([[0], df[c].cumsum().to_numpy()]) for c in list(EVENTS) + ["tone"]}
    lo1, hi = window(1)
    lo5, _ = window(5)
    lo60, _ = window(60)
    n1, n5, n60 = hi - lo1, hi - lo5, hi - lo60
    out["news_1d"] = n1
    out["news_5d"] = n5
    out["news_surge"] = n5 / (n60 / 12 + 0.5)           # الأخبار الأسبوع ده مقارنة بالمعتاد
    out["news_tone5"] = cs["tone"][hi] - cs["tone"][lo5]
    for k in EVENTS:
        out[f"ev_{k}5"] = cs[k][hi] - cs[k][lo5]
    last = ts[np.maximum(hi - 1, 0)]
    since = (cut - last) / np.timedelta64(1, "D")
    out["news_days_since"] = np.where(hi > 0, np.minimum(since, 365.0), 365.0)
    return out.astype(float)


def add_to_panel(panel: pd.DataFrame, date_col: str = "ctx_date") -> pd.DataFrame:
    """يضيف مؤشرات الأخبار لكل صف (سهم، يوم)."""
    parts = []
    for sym, g in panel.groupby("symbol"):
        f = features(sym, g[date_col])
        f.index = g.index
        parts.append(f)
    return panel.join(pd.concat(parts)) if parts else panel


def recent(sym: str, n: int = 8) -> pd.DataFrame:
    df = frame(sym)
    return df.tail(n).iloc[::-1] if len(df) else df
