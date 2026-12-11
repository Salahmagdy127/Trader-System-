"""تحويل الموديلات لقرار واضح + «ليه؟».

الحكم الأساسي (سوينج): السهم ده صالح النهارده؟
  🟢 صالح    — من أعلى 3 في ترتيب اليوم (تاريخيًا: ~55% كسبان، ~+1% صافي للصفقة)
  🟡 راقب    — ترتيب 4–25 (موجب بس أضعف)
  🔴 بلاش    — ترتيب 26+ (تاريخيًا خسران بعد التكلفة) أو فيه مانع (سيولة / حد أقصى)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features as F, model

AR = {  # أسماء العوامل بالعربي للشرح
    "ret1": "تغير النهارده", "ret3": "أداء 3 أيام", "ret5": "أداء أسبوع", "ret10": "أداء أسبوعين",
    "ret20": "أداء شهر", "ret60": "أداء 3 شهور", "dist_ma20": "البعد عن متوسط 20", "dist_ma50": "البعد عن متوسط 50",
    "dist_ma200": "البعد عن متوسط 200", "ma20_slope": "ميل متوسط 20", "atr_pct": "التذبذب (ATR)",
    "vol20": "التذبذب الشهري", "range_pct": "مدى حركة النهارده", "close_pos": "مكان الإغلاق في مدى اليوم",
    "body_pct": "جسم شمعة النهارده", "gap_prev": "فجوة الافتتاح", "rvol_d": "الحجم النسبي النهارده",
    "rvol_d5": "الحجم النسبي أسبوع", "log_value20": "السيولة", "dist_high20": "البعد عن قمة شهر",
    "dist_high60": "البعد عن قمة 3 شهور", "dist_high250": "البعد عن قمة سنة", "dist_low20": "البعد عن قاع شهر",
    "up_days10": "أيام صاعدة من 10", "rsi14": "RSI", "streak": "أيام متتالية", "idx_ret1": "المؤشر النهارده",
    "idx_ret5": "المؤشر أسبوع", "idx_ret20": "المؤشر شهر", "idx_dist_ma50": "المؤشر فوق/تحت متوسط 50",
    "rs5": "قوة نسبية أسبوع", "rs20": "قوة نسبية شهر", "xs_breadth": "اتساع السوق (نسبة الأسهم الخضرا)",
    "xs_rank_ret5": "ترتيبه في أداء الأسبوع", "xs_rank_rvol": "ترتيبه في الحجم", "xs_rank_ret1": "ترتيبه في أداء النهارده",
    "last_hr_ret": "حركة آخر ساعة", "vwap_dist_d": "الإغلاق مقابل VWAP اليوم", "dow": "يوم الأسبوع",
}


def market_status(now: pd.Timestamp | None = None) -> tuple[str, str]:
    """(الحالة، رسالة). الحالة: closed_weekend / pre / open / closing / after"""
    now = now or pd.Timestamp.now(tz=config.TZ)
    if now.dayofweek in (4, 5):
        return "closed_weekend", "السوق مقفول (إجازة آخر الأسبوع)"
    t = now.hour * 60 + now.minute
    if t < 10 * 60:
        return "pre", "السوق لسه مفتحش — الجلسة 10:00"
    if t < 14 * 60:
        return "open", "السوق مفتوح 🟢 — الترشيحات مبدئية وبتثبت قرب القفل"
    if t <= 14 * 60 + 30:
        return "closing", "⏰ وقت التنفيذ — آخر نص ساعة في الجلسة"
    return "after", "الجلسة خلصت"


def verdict(rank: int | None, row: pd.Series) -> tuple[str, str, str]:
    """(الحكم، اللون، السبب)"""
    if row.get("log_value20", 0) < np.log1p(config.SWING["min_value_mn"] * 1e6):
        return "🔴 بلاش", "red", "سيولة ضعيفة — ممكن متعرفش تبيع"
    if row.get("ret1", 0) >= 15:   # الحد الأقصى 20% — بعد 15% المخاطرة/العائد وحشين والتنفيذ صعب
        return "🔴 بلاش", "red", "قريب من الحد الأقصى — مفيش بايعين وغالبًا هتشتري غالي"
    if rank is None:
        return "🔴 بلاش", "red", "خارج الترتيب"
    if rank <= 3:
        return "🟢 صالح", "green", f"ترتيبه #{rank} في السوق النهارده"
    if rank <= 25:
        return "🟡 راقب", "orange", f"ترتيبه #{rank} — إيجابي بس مش من الأقوى"
    return "🔴 بلاش", "red", f"ترتيبه #{rank} — الأسهم في المستوى ده تاريخيًا خسرانة بعد التكلفة"


def explain(bundle, X: pd.DataFrame, top: int = 4) -> list[tuple[list, list]]:
    """أكتر العوامل اللي رفعت/نزّلت الاحتمالية (SHAP من LightGBM)."""
    feats = bundle["features"]
    clf = bundle["clf"]
    Xf = X[feats].astype(float)
    contrib = (clf.contributions(Xf) if hasattr(clf, "contributions")
               else clf.booster_.predict(Xf, pred_contrib=True))[:, :-1]
    out = []
    for row_c, (_, row) in zip(contrib, X.iterrows()):
        order = np.argsort(row_c)
        pos = [(AR.get(feats[i], feats[i]), float(row[feats[i]]), float(row_c[i])) for i in order[::-1][:top] if row_c[i] > 0]
        neg = [(AR.get(feats[i], feats[i]), float(row[feats[i]]), float(row_c[i])) for i in order[:top] if row_c[i] < 0]
        out.append((pos, neg))
    return out


def swing_snapshot(panel: pd.DataFrame, bundle) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ترتيب كل الأسهم على آخر يوم متاح + الحكم + السجل التاريخي لترتيبه. panel = F.daily_panel(clean)."""
    last = panel["ctx_date"].max()
    today = panel[panel["ctx_date"] == last].copy()
    today["dow"] = model.next_session(today["ctx_date"]).dt.dayofweek
    today["prob"] = model.predict_proba(bundle, today)
    eligible = today["log_value20"] >= np.log1p(config.SWING["min_value_mn"] * 1e6)
    today["rank"] = np.nan
    today.loc[eligible, "rank"] = today.loc[eligible, "prob"].rank(ascending=False, method="first")
    today = today.sort_values(["rank", "prob"], ascending=[True, False], na_position="last").reset_index(drop=True)
    names = {**data_names(), **config.NAMES}
    rows = []
    for _, r in today.iterrows():
        rank = int(r["rank"]) if pd.notna(r["rank"]) else None
        v, color, why = verdict(rank, r)
        rec = model.rank_record(bundle, rank) if rank else None
        rows.append({
            "الترتيب": rank, "السهم": r["symbol"], "الاسم": names.get(r["symbol"], r["symbol"]),
            "السعر": r["close"], "التغير %": r["ret1"], "الاحتمالية": r["prob"], "الحكم": v,
            "السبب": why, "تاريخيًا كسبان": rec["win_rate"] if rec else np.nan,
            "تاريخيًا صافي %": rec["avg_net_ret"] if rec else np.nan,
            "RVOL": r["rvol_d"], "RSI": r["rsi14"], "أسبوع %": r["ret5"], "_color": color,
        })
    out = pd.DataFrame(rows)
    out.attrs["date"] = last
    return out, today   # (جدول العرض، المؤشرات الخام لكل سهم — للشرح)


def data_names() -> dict:
    """الاسم العربي القصير (زي ثاندر) لو موجود، وإلا الإنجليزي."""
    from . import data, news
    names = data.english_names()
    try:
        names.update(news.arabic_names())
    except Exception:
        pass
    return names


# ─────────────── لحظي (تجريبي) ───────────────
def intraday_view(sym: str, m15: dict, dpanel: pd.DataFrame, idx_15, bundle, sessions: int = 2) -> pd.DataFrame | None:
    """شموع 15 دقيقة لآخر جلسات + احتمالية الموديل اللحظي (على الشموع المكتملة بس)."""
    if sym not in m15:
        return None
    cutoff = m15[sym].index.normalize().unique()[-(sessions + 25):][0]
    recent = {s: df[df.index >= cutoff] for s, df in m15.items() if len(df) and df.index[-1] >= cutoff}
    idx_r = idx_15[idx_15.index >= cutoff] if idx_15 is not None else None
    ds = model.build_intraday_dataset(recent, "15m", {}, idx_r, None, 1, 1, with_labels=False, dpanel=dpanel)
    ds = ds[ds["symbol"] == sym].set_index("ts")
    full = F.intraday_features(m15[sym][m15[sym].index >= cutoff], "15m", F.index_intraday(idx_r, "15m"))
    days = full["date"].unique()[-sessions:]
    full = full[full["date"].isin(days)].copy()
    full["prob"] = np.nan
    if bundle is not None and len(ds):
        # الشمعة اللي لسه ماقفلتش متتحسبش (الموديل متدرب على شموع مكتملة)
        now = pd.Timestamp.now(tz=config.TZ).tz_localize(None)
        done = ds[ds.index + pd.Timedelta(minutes=15) <= now]
        done = done[done.index.isin(full.index)]
        if len(done):
            full.loc[done.index, "prob"] = model.predict_proba(bundle, done)
    return full
