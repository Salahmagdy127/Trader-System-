"""سجل الترشيحات (اختبار حي): كل يوم البرنامج بيسجّل أعلى الأسهم، وبعد ما المدة تخلص بيحسب حصل إيه فعلًا.

ده أهم مقياس ثقة: ترشيحات اتسجلت *قبل* ما النتيجة تبان، بموديل ماشافش الأيام دي خالص.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, features as F

PATH = config.DATA_DIR / "journal.json"
TOP_N = 5


def load() -> list[dict]:
    if not PATH.exists():
        return []
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def record(snap: pd.DataFrame, decision_complete: bool) -> int:
    """يسجّل أعلى TOP_N لجلسة الترتيب — بس لو بيانات الساعة 2:00 كاملة (مش ترتيب مبدئي)."""
    if not decision_complete or snap.empty:
        return 0
    date = str(pd.Timestamp(snap.attrs["date"]).date())
    rows = load()
    if any(r["date"] == date for r in rows):
        return 0
    top = snap[snap["الترتيب"].notna()].nsmallest(TOP_N, "الترتيب")
    for _, r in top.iterrows():
        rows.append({"date": date, "rank": int(r["الترتيب"]), "symbol": r["السهم"], "prob": float(r["الاحتمالية"]),
                     "price_2pm": float(r["السعر"]), "verdict": r["الحكم"],
                     "recorded_at": str(pd.Timestamp.now(tz=config.TZ))[:16]})
    PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(top)


def evaluate(clean: dict) -> pd.DataFrame:
    """نتيجة كل ترشيح: دخول على سعر إقفال يوم الترشيح، وخروج بالهدف/الوقف/المدة."""
    c = config.SWING
    out = []
    for r in load():
        d = clean.get(r["symbol"])
        res = {**r, "status": "⏳ لسه", "net": np.nan, "entry": np.nan}
        date = pd.Timestamp(r["date"])
        if d is not None and date in d.index:
            lab = F.swing_labels(d, c["target_pct"], c["stop_pct"], c["horizon"], "close")
            if date in lab.index and pd.notna(lab.at[date, "trade_ret"]):
                ret = float(lab.at[date, "trade_ret"])
                res["net"] = ret - config.COST_PCT
                res["entry"] = float(d.at[date, "last"]) if "last" in d else float(d.at[date, "close"])
                res["status"] = "🎯 هدف" if lab.at[date, "label"] == 1 else ("🛑 وقف" if ret <= -c["stop_pct"] + 1e-9 else "⏱️ انتهت المدة")
        out.append(res)
    df = pd.DataFrame(out)
    for col in ("net", "entry"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
