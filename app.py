"""رادار الأسهم — ترشيحات يومية لأسهم ثاندر.   شغّله:  streamlit run app.py"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from egx_trader import config, data, features as F, journal, model, news, portfolio, signals

st.set_page_config(page_title="رادار الأسهم", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")


def html(s: str):
    """HTML من غير مسافات في أول السطر ولا سطور فاضية (Markdown بيبوّظهم)."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ═══════════════════════ الشكل ═══════════════════════
html("""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
--bg:#f4f5f7; --card:#ffffff; --soft:#f7f8fa; --line:#e6e8ec; --text:#1d2433; --muted:#6b7280; --faint:#9aa1ad;
--g:#0f8f63; --gbg:#e8f5ef; --r:#c63d3d; --rbg:#fcedec; --a:#9a6208; --abg:#fdf3e1; --b:#2457c5; --bbg:#ebf1fd;
}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, h1, h2, h3, h4, h5,
[data-testid="stWidgetLabel"], [data-baseweb] { font-family:'IBM Plex Sans Arabic', sans-serif !important; }
.stApp { background:var(--bg); }
[data-testid="stMainBlockContainer"] { direction:rtl; text-align:right; max-width:1240px; padding-top:1.2rem; padding-bottom:4rem; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], .stAppDeployButton, footer { display:none !important; }
header[data-testid="stHeader"] { background:transparent; height:2.2rem; }
h1, h2, h3, h4 { color:var(--text); }
.topbar { display:flex; justify-content:space-between; align-items:center; gap:16px; margin:0 0 14px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:12px; }
.logo { width:44px; height:44px; border-radius:13px; background:var(--g); color:#fff; display:grid; place-items:center; font-size:1.35rem; }
.brand .t { font-size:1.35rem; font-weight:700; color:var(--text); line-height:1.3; }
.brand .s { font-size:.85rem; color:var(--muted); }
.today { font-size:.88rem; color:var(--muted); background:var(--card); border:1px solid var(--line); padding:6px 14px; border-radius:999px; }
div[data-testid="stSegmentedControl"], .stSegmentedControl { direction:rtl; }
[data-testid="stButtonGroup"] { direction:rtl; }
[data-testid="stButtonGroup"] button { border-radius:12px !important; font-weight:600; padding:6px 16px; }
.hello { font-size:1.5rem; font-weight:700; color:var(--text); margin:18px 0 2px; }
.lead { color:var(--muted); font-size:.98rem; margin:0 0 14px; line-height:1.9; }
.sec { display:flex; align-items:baseline; justify-content:space-between; margin:26px 0 10px; }
.sec .h { font-size:1.12rem; font-weight:700; color:var(--text); }
.sec .n { font-size:.85rem; color:var(--muted); }
.note { display:flex; gap:10px; align-items:flex-start; padding:12px 16px; border-radius:14px; font-size:.95rem; line-height:1.9; margin:0 0 6px; color:var(--text); }
.note.g { background:var(--gbg); } .note.b { background:var(--bbg); } .note.a { background:var(--abg); }
.box { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px 20px; box-shadow:0 1px 2px rgba(16,24,40,.04); margin-bottom:12px; }
.box h4 { margin:0 0 10px; font-size:1rem; font-weight:700; padding:0; }
.pk { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
.pk-h { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.sym { font-size:1.3rem; font-weight:700; color:var(--text); letter-spacing:.5px; }
.nm { font-size:.85rem; color:var(--muted); min-height:2.6em; line-height:1.3; margin-top:2px; }
.badge { font-size:.8rem; font-weight:700; padding:3px 10px; border-radius:999px; white-space:nowrap; }
.badge.g { background:var(--gbg); color:var(--g); } .badge.a { background:var(--abg); color:var(--a); } .badge.r { background:var(--rbg); color:var(--r); }
.pr { display:flex; align-items:baseline; gap:8px; margin:10px 0 12px; }
.pr .v { font-size:1.6rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.up { color:var(--g); } .dn { color:var(--r); }
.chg { font-size:.9rem; font-weight:600; }
.mt { display:flex; justify-content:space-between; font-size:.86rem; color:var(--muted); }
.mt b { color:var(--text); font-size:.95rem; }
.bar { height:8px; background:#eceef2; border-radius:99px; overflow:hidden; margin:6px 0 2px; }
.bar i { display:block; height:100%; background:var(--g); border-radius:99px; }
.lv3 { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:14px; }
.lv { background:var(--soft); border-radius:12px; padding:8px 6px; text-align:center; }
.lv .k { font-size:.75rem; color:var(--muted); } .lv .x { font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.lv.g .x { color:var(--g); } .lv.r .x { color:var(--r); }
.ft { margin-top:12px; font-size:.84rem; color:var(--muted); }
.ft b { color:var(--text); }
.empty { background:var(--card); border:1px dashed #d5d9e0; border-radius:18px; padding:28px; text-align:center; color:var(--muted); line-height:1.9; }
.stat { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin:6px 0 8px; }
.st { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:14px 16px; }
.st .l { font-size:.84rem; color:var(--muted); } .st .v { font-size:1.45rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.st .s { font-size:.8rem; color:var(--faint); }
.head { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; }
.head .big { font-size:2rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.row { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px solid #f0f1f4; font-size:.93rem; }
.row:last-child { border-bottom:none; }
.row .k { color:var(--muted); } .row .x { font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; }
.row .x.up { color:var(--g); } .row .x.dn { color:var(--r); }
.why { display:flex; gap:8px; align-items:center; padding:7px 0; border-bottom:1px solid #f0f1f4; font-size:.92rem; }
.why:last-child { border-bottom:none; }
.cmp { width:100%; border-collapse:separate; border-spacing:0; background:var(--card); border:1px solid var(--line); border-radius:18px; overflow:hidden; direction:rtl; }
.cmp th, .cmp td { padding:11px 14px; text-align:center; border-bottom:1px solid #f0f1f4; font-size:.93rem; font-variant-numeric:tabular-nums; }
.cmp tr:last-child td { border-bottom:none; }
.cmp th { background:var(--soft); font-weight:700; color:var(--text); }
.cmp td.k { text-align:right; color:var(--muted); font-weight:500; white-space:nowrap; }
.cmp td.best { background:var(--gbg); color:var(--g); font-weight:700; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-inline-end:6px; vertical-align:middle; }
.small { font-size:.82rem; color:var(--faint); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:16px; overflow:hidden; background:var(--card); }
[data-testid="stPlotlyChart"] { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:10px 6px 4px; }
[data-testid="stExpander"] details { border-radius:16px; border-color:var(--line); background:var(--card); }
[data-testid="stForm"] { background:var(--card); border-color:var(--line); border-radius:18px; }
.stButton > button, .stFormSubmitButton > button { border-radius:12px; font-weight:600; }
div[role="radiogroup"] { direction:rtl; gap:14px; }
label[data-baseweb="checkbox"] { gap:12px; }
[data-baseweb="tag"] { background:var(--gbg) !important; color:var(--g) !important; border-radius:10px !important; }
[data-baseweb="tag"] span, [data-baseweb="tag"] svg { color:var(--g) !important; fill:var(--g) !important; }
</style>
""")

GREEN, RED, BLUE, AMBER, GRAY = "#0f8f63", "#c63d3d", "#2457c5", "#c27c0e", "#9aa1ad"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # ألوان المقارنة بترتيب ثابت (مختبرة لعمى الألوان)
C = config.SWING
TP_S, SL_S = f"+{C['target_pct']:g}%", f"−{C['stop_pct']:g}%"
DAYS_AR = {6: "الأحد", 0: "الاتنين", 1: "التلات", 2: "الأربع", 3: "الخميس", 4: "الجمعة", 5: "السبت"}


def ltr(txt) -> str:
    """الأرقام بعلامات (+5%) بتتقلب جوه النص العربي — نعزلها."""
    return f"<bdi dir='ltr'>{txt}</bdi>"


def pct(v, d=2) -> str:
    return ltr(f"{v:+.{d}f}%")


def tone(v) -> str:
    return "up" if v > 0 else ("dn" if v < 0 else "")


def note(kind: str, icon: str, text: str):
    html(f'<div class="note {kind}"><span>{icon}</span><div>{text}</div></div>')


def sec(title: str, sub: str = ""):
    html(f'<div class="sec"><span class="h">{title}</span><span class="n">{sub}</span></div>')


def stats(items):
    """items: [(label, value, sub)]"""
    cells = "".join(f'<div class="st"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                    for l, v, s in items)
    html(f'<div class="stat">{cells}</div>')


def badge(verdict: str) -> str:
    cls = "g" if "صالح" in verdict else ("a" if "راقب" in verdict else "r")
    word = "فرصة" if cls == "g" else ("راقب" if cls == "a" else "ابعد")
    return f'<span class="badge {cls}">{word}</span>'


def style_fig(fig, height=460):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Sans Arabic, sans-serif", color="#4b5563", size=12), height=height,
                      margin=dict(l=6, r=52, t=34, b=6), hoverlabel=dict(font_family="IBM Plex Sans Arabic", bgcolor="#fff"),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#f0f1f4", zeroline=False, showline=False)
    fig.update_yaxes(gridcolor="#f0f1f4", zeroline=False, side="right")
    return fig


# ═══════════════════════ البيانات ═══════════════════════
def load_state(refresh: bool = False):
    ss = st.session_state
    if refresh or "clean" not in ss:
        syms = data.universe()
        if data.load_cached(config.INDEX_SYMBOL, "1d") is None:
            # أول تشغيل (فولدر data فاضي): ننزّل التاريخ كله — يومي + ساعة + ربع ساعة
            for iv in ("1d", "1h", "15m"):
                bar = st.progress(0.0, text=f"أول تشغيل: بينزّل بيانات {iv}...")
                data.update_many(syms + [config.INDEX_SYMBOL], iv, workers=5,
                                 progress=lambda p, s, iv=iv: bar.progress(p, text=f"أول تشغيل ({iv}): {s} ..."))
                bar.empty()
            if data.load_cached(config.INDEX_SYMBOL, "1d") is None:
                st.error("مقدرش ينزّل الأسعار — اتأكد من النت وجرّب تاني.")
                st.stop()
            ss.fetched = pd.Timestamp.now(tz=config.TZ)
        if refresh:
            bar = st.progress(0.0, text="بيحدّث الأسعار...")
            # شموع 15 دقيقة كفاية: الشمعة اليومية بتتبني منها (الإغلاق والحجم متطابقين مع اليومي)
            data.update_many(syms + [config.INDEX_SYMBOL], "15m", workers=14,
                             progress=lambda p, s: bar.progress(p, text=f"بيحدّث {s} ..."))
            bar.empty()
            ss.fetched = pd.Timestamp.now(tz=config.TZ)
        elif "fetched" not in ss:
            # أول فتحة: آخر مرة اتجابت فيها أسعار = وقت آخر تعديل لملف المؤشر
            p = config.DATA_DIR / f"{config.INDEX_SYMBOL}_15m.pkl"
            ss.fetched = (pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").tz_convert(config.TZ)
                          if p.exists() else pd.Timestamp("2000-01-01", tz=config.TZ))
        daily, hourly, m15 = data.load_all(syms, "1d"), data.load_all(syms, "1h"), data.load_all(syms, "15m")
        ss.m15 = m15
        ss.idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
        ss.idx_15 = data.load_cached(config.INDEX_SYMBOL, "15m")
        idx_intra = model.merge_intraday(data.load_cached(config.INDEX_SYMBOL, "1h"), ss.idx_15)
        intra = {s: model.merge_intraday(hourly.get(s), m15.get(s)) for s in set(hourly) | set(m15)}
        ss.clean = model.clean_all(daily, hourly, m15)
        # المؤشرات «زي ما كانت الساعة 2:00» — نفس اللي الموديل اتدرب عليه بالظبط
        ss.panel = F.daily_panel_asof(ss.clean, intra, F.clean_daily(ss.idx_d, idx_intra), idx_intra)
        ss.pop("panel_final", None)
        ss.updated = pd.Timestamp.now(tz=config.TZ)
        ss.pop("snap", None)


REFRESH_MIN = 15   # التحديث التلقائي كل ربع ساعة، على مواعيد الساعة (… 1:45، 2:00، 2:15 …)


def is_trading_day(t: pd.Timestamp) -> bool:
    return t.dayofweek not in (4, 5)


def last_session_close(now: pd.Timestamp) -> pd.Timestamp:
    """آخر وقت البيانات فيه بقت نهائية: 3:00 العصر في آخر يوم تداول (الأحد–الخميس) عدّى."""
    t = now.normalize() + pd.Timedelta(hours=15)
    while t > now or not is_trading_day(t):
        t -= pd.Timedelta(days=1)
    return t


def refresh_due() -> bool:
    ss = st.session_state
    if not ss.get("auto", True) or "fetched" not in ss:
        return False
    now = pd.Timestamp.now(tz=config.TZ)
    if ss.fetched >= now.floor(f"{REFRESH_MIN}min"):
        return False                      # اتحدّث في ربع الساعة دي خلاص
    in_session = is_trading_day(now) and 9 * 60 + 45 <= now.hour * 60 + now.minute <= 15 * 60
    # وقت الجلسة: كل ربع ساعة. براها: مرة واحدة بس لو الأسعار أقدم من قفل آخر جلسة
    return in_session or ss.fetched < last_session_close(now)


def next_refresh(now: pd.Timestamp) -> pd.Timestamp:
    """ميعاد التحديث التلقائي الجاي: كل ربع ساعة من 9:45 لـ 3:00 في أيام التداول."""
    for k in range(8):
        d = now.normalize() + pd.Timedelta(days=k)
        if not is_trading_day(d):
            continue
        start, end = d + pd.Timedelta(hours=9, minutes=45), d + pd.Timedelta(hours=15)
        c = start if k else max(start, now.ceil(f"{REFRESH_MIN}min"))
        if c <= end:
            return c
    return now


def next_decision(now: pd.Timestamp) -> pd.Timestamp:
    """ميعاد الترتيب النهائي الجاي: 2:00 الضهر في يوم تداول."""
    for k in range(8):
        t = now.normalize() + pd.Timedelta(days=k, hours=F.DECISION_HOUR)
        if is_trading_day(t) and t > now:
            return t
    return now


def when(t: pd.Timestamp, now: pd.Timestamp) -> str:
    day = "النهارده" if t.normalize() == now.normalize() else (
        "بكرة" if t.normalize() == now.normalize() + pd.Timedelta(days=1) else DAYS_AR[t.dayofweek])
    h = t.hour % 12 or 12
    return f"{day} الساعة {h}:{t.minute:02d} {'ص' if t.hour < 12 else 'م'}"


load_state()
if refresh_due():
    load_state(refresh=True)
ss = st.session_state
ss.setdefault("cap", 100_000)
ss.setdefault("maxpos", 5)
ss.setdefault("auto", True)
ss.setdefault("risk", 1.0)


def stake_amount() -> float:
    """حجم الصفقة = الأقل بين (رأس المال ÷ عدد الأسهم) و(أقصى خسارة مقبولة ÷ مسافة الوقف) — قاعدة إدارة المخاطر."""
    return min(ss.cap / ss.maxpos, ss.cap * (ss.risk / 100) / (C["stop_pct"] / 100))
swing, swing_rep = model.load("swing")
intra, intra_rep = model.load("intraday")


@st.fragment(run_every=30)
def auto_refresh_watch():
    # بيصحى كل 30 ثانية؛ لو جه ميعاد التحديث يعيد تشغيل الصفحة كلها (والتحميل نفسه بيحصل فوق)
    if refresh_due():
        st.rerun()


auto_refresh_watch()


def decision_complete(sdate) -> bool:
    """الترتيب نهائي لو الجلسة بتاعته عدّت الساعة 2:00."""
    now = pd.Timestamp.now(tz=config.TZ).tz_localize(None)
    return sdate < now.normalize() or now.hour >= F.DECISION_HOUR


def snapshot():
    """ترتيب أسهم ثاندر بس (بالجنيه، ومن غير الأسهم اللي المستخدم شالها)."""
    if "snap" not in ss:
        allowed = set(data.thndr_universe())
        panel = ss.panel[ss.panel["symbol"].isin(allowed)]
        ss.snap, ss.snap_raw = signals.swing_snapshot(panel, swing)
        journal.record(ss.snap, decision_complete(ss.snap.attrs["date"]))
    return ss.snap


# ═══════════════════════ الشريط العلوي + التنقل ═══════════════════════
now = pd.Timestamp.now(tz=config.TZ)
html(f"""<div class="topbar"><div class="brand"><div class="logo">📈</div><div>
<div class="t">رادار الأسهم</div><div class="s">ترشيحات يومية للأسهم المتاحة على ثاندر</div></div></div>
<div class="today">{DAYS_AR[now.dayofweek]} {ltr(f"{now:%Y-%m-%d}")}</div></div>""")

PAGES = ["🏠 الرئيسية", "🔍 تحليل سهم", "⚖️ مقارنة", "💼 صفقاتي", "📊 النتايج", "⚙️ الإعدادات"]
if ss.get("nav") is None:
    ss.nav = ss.get("last_nav", PAGES[0])
page = st.segmented_control("التنقل", PAGES, key="nav", label_visibility="collapsed")
ss.last_nav = page


def go_to(target: str, **state):
    """تتنادي من on_click — بتغيّر الصفحة قبل ما الصفحة تترسم."""
    def _cb():
        ss.nav = target
        for k, v in state.items():
            ss[k] = v
    return _cb


if swing is None:
    note("a", "⚠️", "الموديل لسه متدربش — افتح <b>الإعدادات</b> واضغط «تحديث كامل + إعادة تدريب».")
    if page != PAGES[5]:
        st.stop()


# ═══════════════════════ عدّاد التحديث ═══════════════════════
def countdown_strip():
    mstate, mtxt = signals.market_status(now)
    nxt, dec = next_refresh(now), next_decision(now)
    upd = ss.fetched
    live = mstate in ("open", "closing")
    mdot = "#0f8f63" if live else ("#c27c0e" if mstate == "pre" else "#9aa1ad")
    mtxt = mtxt.replace("🟢", "").replace("⏰", "").split("—")[0].strip()
    if not ss.get("auto", True):
        r_html = '<div class="v" style="font-size:1rem">التحديث التلقائي مقفول</div><div class="s">تقدر تشغّله من الإعدادات</div>'
        r_ms = 0
    else:
        r_html = f'<div class="v" id="r">--:--</div><div class="s">{when(nxt, now)}</div><div class="bar"><i id="rb"></i></div>'
        r_ms = int(nxt.value // 1_000_000)
    if mstate == "closing":
        d_html = '<div class="v" style="color:#0f8f63">⏰ دلوقتي</div><div class="s">وقت الشراء لحد 2:25</div>'
        d_ms = 0
    else:
        d_html = f'<div class="v" id="d">--:--</div><div class="s">{when(dec, now)}</div>'
        d_ms = int(dec.value // 1_000_000)
    st.iframe(f"""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box}} body{{margin:0;font-family:'IBM Plex Sans Arabic',sans-serif;direction:rtl;background:transparent}}
.g{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}
.c{{background:#fff;border:1px solid #e6e8ec;border-radius:16px;padding:12px 16px;min-height:104px}}
.l{{font-size:13px;color:#6b7280;display:flex;align-items:center;gap:6px}}
.v{{font-size:26px;font-weight:700;color:#1d2433;font-variant-numeric:tabular-nums;line-height:1.5}} .v small{{font-size:16px;font-weight:600;color:#6b7280}}
.s{{font-size:12.5px;color:#9aa1ad}}
.bar{{height:5px;background:#eceef2;border-radius:9px;overflow:hidden;margin-top:6px}}
.bar i{{display:block;height:100%;width:0;background:#2457c5;border-radius:9px;transition:width .9s linear}}
.dot{{width:9px;height:9px;border-radius:50%;background:{mdot};display:inline-block}}
.live{{animation:p 1.6s infinite}} @keyframes p{{0%{{box-shadow:0 0 0 0 rgba(15,143,99,.5)}}70%{{box-shadow:0 0 0 8px rgba(15,143,99,0)}}100%{{box-shadow:none}}}}
.m{{font-size:18px;font-weight:700;color:#1d2433;margin-top:4px;line-height:1.5}}
@media (max-width:700px){{.g{{grid-template-columns:1fr}}}}
</style>
<div class="g">
<div class="c"><div class="l"><span class="dot {'live' if live else ''}"></span>حالة السوق</div>
<div class="m">{mtxt}</div><div class="s">آخر تحديث للأسعار: {when(upd, now)}</div></div>
<div class="c"><div class="l">🔄 تحديث الأسعار الجاي بعد</div>{r_html}</div>
<div class="c"><div class="l">🎯 الترتيب النهائي (2:00) بعد</div>{d_html}</div>
</div>
<script>
const R={r_ms}, D={d_ms}, WIN={REFRESH_MIN * 60 * 1000};
const pad=n=>String(n).padStart(2,'0');
function fmt(ms){{ if(ms<=0) return null; let s=Math.floor(ms/1000), d=Math.floor(s/86400); s%=86400;
  const t=pad(Math.floor(s/3600))+':'+pad(Math.floor(s%3600/60))+':'+pad(s%60);
  const tt='<bdi dir=ltr>'+t+'</bdi>'; if(!d) return tt;
  const dw = d==1?'يوم':(d==2?'يومين':d+' أيام'); return '<small>'+dw+' و </small>'+tt; }}
function tick(){{ const n=Date.now();
  const r=document.getElementById('r'); if(r){{ const f=fmt(R-n); r.innerHTML=f||'بيحدّث دلوقتي…';
    const b=document.getElementById('rb'); if(b){{ const left=Math.max(0,R-n); b.style.width=(left>WIN?0:100*(1-left/WIN))+'%'; }} }}
  const d=document.getElementById('d'); if(d){{ d.innerHTML=fmt(D-n)||'دلوقتي'; }} }}
tick(); setInterval(tick,1000);
</script>""", height=118)


# ═══════════════════════ رسومات ═══════════════════════
def daily_chart(d: pd.DataFrame, sym: str, levels: dict):
    d = d.tail(160)
    ma = {n: ss.clean[sym]["close"].rolling(n).mean().reindex(d.index) for n in (20, 50)}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.78, .22], vertical_spacing=.03)
    x = d.index.strftime("%y-%m-%d")
    o = d["open"].fillna(d["close"].shift())
    fig.add_trace(go.Candlestick(x=x, open=o, high=d["high"].fillna(d["close"]), low=d["low"].fillna(d["close"]),
                                 close=d["close"], name=sym, increasing_line_color=GREEN, decreasing_line_color=RED,
                                 increasing_fillcolor=GREEN, decreasing_fillcolor=RED), 1, 1)
    for n, col in ((20, BLUE), (50, AMBER)):
        fig.add_trace(go.Scatter(x=x, y=ma[n], name=f"متوسط {n} يوم", line=dict(color=col, width=2)), 1, 1)
    for name, (lvl, col) in levels.items():
        fig.add_hline(y=lvl, line=dict(color=col, width=1.4, dash="dot"), annotation_text=f"{name} {lvl:.2f}",
                      annotation_position="top left", annotation_font_color="#4b5563", row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=d["volume"], marker_color=np.where(d["close"] >= o, "#9fd8c3", "#efb4b4"),
                         name="الحجم", showlegend=False), 2, 1)
    style_fig(fig, 520)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=.3)
    fig.update_xaxes(type="category", nticks=8)
    return fig


def intraday_chart(f: pd.DataFrame, sym: str, thr: float):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.6, .18, .22], vertical_spacing=.03)
    x = f.index.strftime("%m-%d %H:%M")
    fig.add_trace(go.Candlestick(x=x, open=f["open"], high=f["high"], low=f["low"], close=f["close"], name=sym,
                                 increasing_line_color=GREEN, decreasing_line_color=RED,
                                 increasing_fillcolor=GREEN, decreasing_fillcolor=RED), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["vwap"], name="VWAP", line=dict(color=AMBER, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["ema9"], name="EMA9", line=dict(color=BLUE, width=2)), 1, 1)
    fig.add_trace(go.Bar(x=x, y=f["volume"], marker_color=np.where(f["close"] >= f["open"], "#9fd8c3", "#efb4b4"),
                         name="الحجم", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=f["prob"], name="احتمالية لحظية", fill="tozeroy", line=dict(color=BLUE, width=2),
                             fillcolor="rgba(36,87,197,.10)"), 3, 1)
    fig.add_hline(y=thr, line=dict(color=GREEN, dash="dash", width=1), row=3, col=1)
    style_fig(fig, 520)
    fig.update_yaxes(tickformat=".0%", range=[0, .6], row=3, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=.3)
    fig.update_xaxes(type="category", nticks=8)
    return fig


def pick_card(r, stake: float) -> str:
    price, chg, prob = float(r["السعر"]), float(r["التغير %"]), float(r["الاحتمالية"])
    qty = int(stake // price) if price else 0
    return f"""<div class="pk"><div class="pk-h"><div><div class="sym">{r['السهم']}</div>
<div class="nm"><bdi>{r['الاسم']}</bdi></div></div>{badge(r['الحكم'])}</div>
<div class="pr"><span class="v">{price:.2f}</span><span class="chg {tone(chg)}">{pct(chg)}</span><span class="small">النهارده</span></div>
<div class="mt"><span>فرصة يوصل {ltr(TP_S)} قبل {ltr(SL_S)}</span><b>{prob:.0%}</b></div>
<div class="bar"><i style="width:{min(prob / .6, 1) * 100:.0f}%"></i></div>
<div class="lv3"><div class="lv"><div class="k">اشتري عند</div><div class="x">{price:.2f}</div></div>
<div class="lv g"><div class="k">الهدف</div><div class="x">{price * (1 + C['target_pct'] / 100):.2f}</div></div>
<div class="lv r"><div class="k">الوقف</div><div class="x">{price * (1 - C['stop_pct'] / 100):.2f}</div></div></div>
<div class="ft">الكمية المقترحة ≈ <b>{qty:,}</b> سهم ({stake:,.0f} ج) · أقصى مدة {C['horizon']} جلسات</div></div>"""


def breadth_strip(snap):
    """نَفَس السوق: الطالعة مقابل النازلة + اللي عملت أعلى/أدنى سعر في 52 أسبوع (مؤشرات العمق)."""
    up, down = int((snap["التغير %"] > 0).sum()), int((snap["التغير %"] < 0).sum())
    hi = lo = 0
    for s in snap["السهم"]:
        c = ss.clean.get(s, pd.DataFrame()).get("close")
        if c is None or len(c) < 120:
            continue
        c = c.dropna()
        prev = c.iloc[-251:-1]
        hi += bool(c.iloc[-1] >= prev.max())
        lo += bool(c.iloc[-1] <= prev.min())
    idx = float(ss.snap_raw["idx_ret1"].iloc[0]) if "idx_ret1" in ss.snap_raw and len(ss.snap_raw) else 0.0
    if idx > 0 and down > up:
        read = "المؤشر طالع بس الأسهم النازلة أكتر — الصعود <b>ضعيف</b> وماشي على أسهم قليلة."
    elif idx < 0 and up > down:
        read = "المؤشر نازل بس أغلب الأسهم طالعة — ممكن يكون في <b>تحسّن</b> جاي."
    elif up >= down:
        read = "أغلب الأسهم طالعة — نَفَس السوق <b>كويس</b>."
    else:
        read = "أغلب الأسهم نازلة — نَفَس السوق <b>ضعيف</b>، خلّي بالك."
    read += (" وأسهم بتعمل قمم سنوية جديدة أكتر من القيعان." if hi > lo else
             " وأسهم بتكسر قيعانها السنوية أكتر من اللي بتعمل قمم." if lo > hi else "")
    sec("🌡️ نَفَس السوق", "آخر جلسة")
    stats([("المؤشر EGX30", f'<span class="{tone(idx)}">{pct(idx)}</span>', ""),
           ("طالعة / نازلة", f'<span class="up">{up}</span> / <span class="dn">{down}</span>', f"من {len(snap)} سهم"),
           ("أعلى سعر في سنة", f"{hi}", "سهم عمل قمة جديدة"),
           ("أدنى سعر في سنة", f"{lo}", "سهم كسر قاعه")])
    html(f'<div class="small" style="margin-bottom:4px">{read}</div>')


def execution_box(price: float, target: float, stop: float, qty: int):
    """خطوات التنفيذ على ثاندر — أمر بسعر محدد بدل سعر السوق، وأمر بيع عند الهدف، والوقف بالمراقبة."""
    html(f"""<div class="box"><h4>📱 إزاي تنفّذها على ثاندر</h4>
<div class="why">1️⃣ <span>بين 2:00 و2:25: أمر <b>شراء بسعر محدد</b> عند ≈ <b>{price:.2f}</b> ({qty:,} سهم)، صالح لـ<b>يوم واحد</b>.</span></div>
<div class="why">2️⃣ <span>أول ما يتنفّذ: أمر <b>بيع بسعر محدد</b> عند الهدف <b class="up">{target:.2f}</b>، صالح <b>لحد الإلغاء</b>.</span></div>
<div class="why">3️⃣ <span>سجّل الصفقة في «صفقاتي». لو السهم قفل تحت <b class="dn">{stop:.2f}</b> → بيع.</span></div>
<div class="why">4️⃣ <span>بعد {C['horizon']} جلسات من غير هدف ولا وقف → بيع حتى لو خسران.
<b>متتحولش لمستثمر طويل الأجل</b> عشان السهم نزل.</span></div>
<div class="small" style="margin-top:6px">ليه سعر محدد؟ أمر «سعر السوق» بياخد من كذا عرض لحد ما يكمّل كميتك، وفي الأسهم قليلة السيولة متوسطك بيطلع أغلى.</div>
</div>""")


# ═══════════════════════ 1) الرئيسية ═══════════════════════
def page_home():
    snap = snapshot()
    sdate = snap.attrs["date"]
    mstate, _ = signals.market_status(now)
    today = now.tz_localize(None).normalize()
    countdown_strip()

    picks = snap[snap["الحكم"].str.contains("صالح")]
    if sdate == today and mstate == "closing":
        note("g", "✅", "<b>ده وقت الشراء.</b> الترتيب نهائي — اشتري الفرص اللي تحت على ثاندر دلوقتي لحد 2:25.")
    elif sdate == today and mstate == "open":
        note("b", "ℹ️", "الجلسة شغالة والترتيب <b>مبدئي</b>. الترتيب النهائي الساعة 2:00 — سيب الصفحة مفتوحة وهتتحدّث لوحدها.")
    else:
        note("a", "🕑", f"الترتيب ده من جلسة <b>{DAYS_AR[sdate.dayofweek]} {ltr(f'{sdate:%Y-%m-%d}')}</b> اللي خلصت. "
                        "الشراء بيبقى <b>في نفس يوم الترشيح</b> بين 2:00 و2:25 — استنى ترتيب الجلسة الجاية.")

    breadth_strip(snap)

    sec("🎯 فرص النهارده", f"{len(picks)} من {len(snap)} سهم على ثاندر")
    if picks.empty:
        html('<div class="empty">مفيش فرص قوية النهارده.<br><b>عدم الشراء قرار كمان</b> — شوف قايمة كل الأسهم تحت.</div>')
    else:
        sectors = data.sectors()
        sec_counts = picks["السهم"].map(lambda s: sectors.get(s, "")).value_counts()
        dup = sec_counts[(sec_counts >= 2) & (sec_counts.index != "")]
        if len(dup):
            note("a", "🧺", f"أكتر من فرصة في نفس القطاع (<b>{'، '.join(dup.index)}</b>). "
                            "متحطش فلوسك كلها في قطاع واحد — لو هتشتري أكتر من سهم، نوّع.")
        stake = stake_amount()
        cols = st.columns(3, gap="small")
        for i, (_, r) in enumerate(picks.head(6).iterrows()):
            with cols[i % 3]:
                html(pick_card(r, stake))
                st.button("تفاصيل السهم ←", key=f"open_{r['السهم']}", width="stretch",
                          on_click=go_to(PAGES[1], sel_sym=r["السهم"]))
        if len(picks) >= 2:
            st.button("⚖️ قارن الفرص دي ببعض", on_click=go_to(PAGES[2], cmp=list(picks["السهم"].head(4))))

    sec("📋 كل الأسهم", "مرتبة من الأقوى للأضعف")
    f1, f2 = st.columns([1, 2])
    with f1:
        q = st.text_input("ابحث", placeholder="🔎 ابحث باسم السهم أو الرمز", label_visibility="collapsed")
    with f2:
        flt = st.segmented_control("الفلتر", ["الكل", "فرصة", "راقب", "ابعد"], default="الكل", key="flt",
                                   label_visibility="collapsed")
    view = snap.copy()
    key = {"فرصة": "صالح", "راقب": "راقب", "ابعد": "بلاش"}.get(flt or "الكل")
    if key:
        view = view[view["الحكم"].str.contains(key)]
    if q:
        view = view[view["السهم"].str.contains(q.upper()) | view["الاسم"].str.contains(q, case=False)]
    view = view.assign(الحكم=view["الحكم"].str.replace("صالح", "فرصة").str.replace("بلاش", "ابعد"))
    st.dataframe(view[["الترتيب", "السهم", "الاسم", "الحكم", "السعر", "التغير %", "أسبوع %", "الاحتمالية"]],
                 hide_index=True, width="stretch", height=min(42 + 35 * len(view), 560), column_config={
                     "الترتيب": st.column_config.NumberColumn("#", format="%d", width="small"),
                     "السهم": st.column_config.TextColumn(width="small"),
                     "السعر": st.column_config.NumberColumn(format="%.2f"),
                     "التغير %": st.column_config.NumberColumn("النهارده %", format="%+.2f"),
                     "أسبوع %": st.column_config.NumberColumn("أسبوع %", format="%+.1f"),
                     "الاحتمالية": st.column_config.ProgressColumn("فرصة الهدف", format="percent", min_value=0, max_value=0.6),
                 })
    html('<div class="small">أداة مساعدة مبنية على اختبار تاريخي — مش نصيحة استثمارية.</div>')


# ═══════════════════════ 2) تحليل سهم ═══════════════════════
def page_stock():
    snap = snapshot()
    names = snap.set_index("السهم")["الاسم"]
    options = list(snap["السهم"])
    if ss.get("sel_sym") not in options:
        ss.sel_sym = options[0]
    sym = st.selectbox("السهم", options, key="sel_sym", format_func=lambda s: f"{s} — {names[s]}",
                       label_visibility="collapsed")
    r = snap.set_index("السهم").loc[sym]
    prow = ss.snap_raw.set_index("symbol").loc[[sym]]
    p = prow.iloc[0]
    rank = int(r["الترتيب"]) if pd.notna(r["الترتيب"]) else None
    rec = model.rank_record(swing, rank) if rank else None
    price, chg, prob = float(r["السعر"]), float(r["التغير %"]), float(r["الاحتمالية"])
    target, stop = price * (1 + C["target_pct"] / 100), price * (1 - C["stop_pct"] / 100)
    sector = data.sectors().get(sym, "")

    html(f"""<div class="box"><div class="head"><div>
<div style="display:flex;gap:10px;align-items:center"><span class="sym" style="font-size:1.6rem">{sym}</span>{badge(r['الحكم'])}</div>
<div class="nm" style="min-height:0"><bdi>{r['الاسم']}</bdi>{' · ' + sector if sector else ''}</div></div>
<div style="text-align:left"><div class="big">{price:.2f} <span class="chg {tone(chg)}" style="font-size:1rem">{pct(chg)}</span></div>
<div class="small">{r['السبب']}</div></div></div>
<div class="mt" style="margin-top:14px"><span>فرصة يوصل {ltr(TP_S)} قبل ما ينزل {ltr(SL_S)} خلال {C['horizon']} جلسات</span>
<b>{prob:.0%} <span class="small">(المتوسط {swing_rep['base_rate']:.0%})</span></b></div>
<div class="bar"><i style="width:{min(prob / .6, 1) * 100:.0f}%"></i></div></div>""")

    side, main = st.columns([1, 2], gap="medium")
    with side:
        stake = stake_amount()
        qty = int(stake // price) if price else 0
        hist =(f'<div class="row"><span class="k">نفس الترتيب تاريخيًا</span><span class="x">كسب {rec["win_rate"]:.0%} '
                f'· {pct(rec["avg_net_ret"])}</span></div>') if rec else ""
        html(f"""<div class="box"><h4>📝 خطة الصفقة</h4>
<div class="row"><span class="k">اشتري عند</span><span class="x">≈ {price:.2f}</span></div>
<div class="row"><span class="k">الهدف (بيع بمكسب)</span><span class="x up">{target:.2f}</span></div>
<div class="row"><span class="k">الوقف (بيع بخسارة)</span><span class="x dn">{stop:.2f}</span></div>
<div class="row"><span class="k">أقصى مدة</span><span class="x">{C['horizon']} جلسات</span></div>
<div class="row"><span class="k">الكمية</span><span class="x">{qty:,} سهم ≈ {qty * price:,.0f} ج</span></div>
<div class="row"><span class="k">أقصى خسارة متوقعة</span><span class="x dn">≈ {qty * (price - stop):,.0f} ج</span></div>{hist}</div>""")
        if "صالح" in r["الحكم"]:
            execution_box(price, target, stop, qty)
        pos, neg = signals.explain(swing, prow)[0]
        rows = "".join(f"<div class='why'><span class='up'>▲</span>{n}</div>" for n, _, _ in pos)
        rows += "".join(f"<div class='why'><span class='dn'>▼</span>{n}</div>" for n, _, _ in neg)
        html(f'<div class="box"><h4>🤔 ليه الحكم ده؟</h4>{rows}</div>')
        checks = [
            ("فوق متوسط 50 يوم", p["dist_ma50"] > 0), ("فوق متوسط 200 يوم", p["dist_ma200"] > 0),
            ("مش متشبع شراء (RSI أقل من 70)", p["rsi14"] < 70), ("سيولة كويسة (20 مليون/يوم أو أكتر)", p["log_value20"] >= np.log1p(20e6)),
            ("أقوى من السوق الشهر ده", p["rs20"] > 0), ("السوق نفسه في اتجاه صاعد", p["idx_dist_ma50"] > 0),
        ]
        rows = "".join(f"<div class='why'>{'✅' if ok else '➖'} {label}</div>" for label, ok in checks)
        html(f'<div class="box"><h4>📐 الصورة الفنية</h4>{rows}<div class="small" style="margin-top:6px">للمعلومية — الحكم جاي من الموديل.</div></div>')
    with main:
        view = st.segmented_control("الشارت", ["يومي (6 شهور)", "لحظي 15 دقيقة (تجريبي)"], default="يومي (6 شهور)",
                                    key="chart_view", label_visibility="collapsed")
        if (view or "يومي").startswith("يومي"):
            st.plotly_chart(daily_chart(ss.clean[sym], sym, {"الهدف": (target, GREEN), "الوقف": (stop, RED)}),
                            width="stretch", config={"displayModeBar": False})
        else:
            if "panel_final" not in ss:
                ss.panel_final = F.daily_panel(ss.clean, ss.idx_d)
            f = signals.intraday_view(sym, ss.m15, ss.panel_final, ss.idx_15, intra)
            if f is None:
                note("b", "ℹ️", "مفيش بيانات 15 دقيقة للسهم ده.")
            else:
                st.plotly_chart(intraday_chart(f, sym, 0.45), width="stretch", config={"displayModeBar": False})
                note("a", "⚠️", "الموديل اللحظي <b>تجريبي</b> — استخدمه للتوقيت بس. على ثاندر من غير «ثاندر تريدر» "
                                "مش هتقدر تبيع في نفس اليوم، فمتعتمدش على المضاربة اللحظية.")
        st.button("⚖️ قارن السهم ده بغيره", on_click=go_to(PAGES[2], cmp=[sym] + [s for s in snap["السهم"].head(3) if s != sym][:2]))
        news_box(sym)


EV_LABELS = {"earn": ("أرباح/نتائج", "b"), "div": ("توزيعات", "g"), "bonus": ("مجانية/تجزئة", "g"),
             "capital": ("زيادة رأس مال", "a"), "deal": ("صفقة/عقد", "g"), "bad": ("سلبي", "r")}


def news_box(sym: str):
    df = news.recent(sym, 10)
    if df.empty:
        html('<div class="box"><h4>📰 آخر الأخبار</h4><div class="small">مفيش أخبار متسجلة للسهم ده لسه.</div></div>')
        return
    rows = ""
    for _, n in df.iterrows():
        tags = "".join(f'<span class="badge {EV_LABELS[k][1]}" style="font-size:.72rem">{EV_LABELS[k][0]}</span>'
                       for k in EV_LABELS if n.get(k, 0))
        age = (now.tz_localize(None) - n["ts"])
        ago = (f"من {int(age.total_seconds() // 3600)} ساعة" if age < pd.Timedelta(days=1)
               else f"من {age.days} يوم" if age < pd.Timedelta(days=30) else f"{n['ts']:%Y-%m-%d}")
        rows += (f'<div class="why" style="align-items:flex-start;flex-direction:column;gap:2px">'
                 f'<div>{escape(str(n["t"]))}</div><div class="small" style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">'
                 f'{escape(str(n.get("src", "")))} · {ago} {tags}</div></div>')
    html(f'<div class="box"><h4>📰 آخر الأخبار</h4>{rows}</div>')


# ═══════════════════════ 3) مقارنة ═══════════════════════
PERIODS = {"شهر": 21, "3 شهور": 63, "6 شهور": 126, "سنة": 250}


def compare_metrics(syms, snap, raw):
    s_snap, s_raw, sectors = snap.set_index("السهم"), raw.set_index("symbol"), data.sectors()
    # (الاسم، دالة القيمة، دالة العرض، الأفضل: high/low/None)
    rows = [
        ("الحكم", lambda s: s_snap.at[s, "الحكم"], lambda v: badge(v), None),
        ("فرصة يوصل الهدف", lambda s: s_snap.at[s, "الاحتمالية"], lambda v: f"{v:.0%}", "high"),
        ("الترتيب النهارده", lambda s: s_snap.at[s, "الترتيب"], lambda v: "—" if pd.isna(v) else f"#{int(v)}", "low"),
        ("السعر", lambda s: s_snap.at[s, "السعر"], lambda v: f"{v:.2f}", None),
        ("النهارده", lambda s: s_raw.at[s, "ret1"], lambda v: f'<span class="{tone(v)}">{pct(v)}</span>', "high"),
        ("أداء أسبوع", lambda s: s_raw.at[s, "ret5"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("أداء شهر", lambda s: s_raw.at[s, "ret20"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("أداء 3 شهور", lambda s: s_raw.at[s, "ret60"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("التذبذب اليومي (كل ما يقل أهدى)", lambda s: s_raw.at[s, "atr_pct"], lambda v: ltr(f"{v:.1f}%"), "low"),
        ("السيولة (متوسط تداول يومي)", lambda s: np.expm1(s_raw.at[s, "log_value20"]) / 1e6, lambda v: f"{v:,.0f} مليون ج", "high"),
        ("قوته مقابل السوق (شهر)", lambda s: s_raw.at[s, "rs20"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("RSI", lambda s: s_raw.at[s, "rsi14"], lambda v: f"{v:.0f}", None),
        ("فوق متوسط 50 يوم", lambda s: s_raw.at[s, "dist_ma50"] > 0, lambda v: "✅" if v else "➖", None),
        ("القطاع", lambda s: sectors.get(s, "—"), lambda v: f"<span class='small' style='color:#4b5563'>{v}</span>", None),
    ]
    head = "".join(f'<th><span class="dot" style="background:{SERIES[i]}"></span>{s}</th>' for i, s in enumerate(syms))
    body = ""
    for label, get, show, better in rows:
        vals = []
        for s in syms:
            try:
                vals.append(get(s))
            except Exception:
                vals.append(np.nan)
        best = None
        if better and len(syms) > 1:
            num = pd.Series([v if isinstance(v, (int, float, np.floating)) else np.nan for v in vals], dtype=float)
            if num.notna().sum() > 1:
                best = num.idxmax() if better == "high" else num.idxmin()
        cells = ""
        for i, v in enumerate(vals):
            txt = "—" if (isinstance(v, float) and np.isnan(v)) else show(v)
            cells += f'<td class="{"best" if i == best else ""}">{txt}</td>'
        body += f'<tr><td class="k">{label}</td>{cells}</tr>'
    return f'<table class="cmp"><tr><th style="text-align:right">المقارنة</th>{head}</tr>{body}</table>'


def page_compare():
    snap = snapshot()
    names = snap.set_index("السهم")["الاسم"]
    options = list(snap["السهم"])
    if not ss.get("cmp"):
        ss.cmp = options[:3]
    ss.cmp = [s for s in ss.cmp if s in options][:4]
    html('<div class="hello">⚖️ قارن بين الأسهم</div><p class="lead">اختار من 2 لـ 4 أسهم وشوف مين أقوى في كل حاجة — '
         'الخانة الخضرا هي الأفضل في الصف بتاعها.</p>')
    a, b = st.columns([3, 1.3])
    with a:
        syms = st.multiselect("الأسهم", options, key="cmp", max_selections=4,
                              format_func=lambda s: f"{s} · {' '.join(str(names[s]).split()[:2])}",
                              placeholder="اختار الأسهم...", label_visibility="collapsed")
    with b:
        per = st.segmented_control("المدة", list(PERIODS), default="3 شهور", key="cmp_per", label_visibility="collapsed")
    if len(syms) < 2:
        html('<div class="empty">اختار سهمين على الأقل عشان تقارن.</div>')
        return
    n = PERIODS.get(per or "3 شهور", 63)

    # منحنى «لو حطيت 100 جنيه» — محور واحد، كل الأسهم بتبدأ من نفس النقطة
    fig = go.Figure()
    finals = []
    for i, s in enumerate(syms):
        c = ss.clean[s]["close"].dropna().tail(n + 1)
        if c.empty:
            continue
        y = c / c.iloc[0] * 100
        finals.append((s, float(y.iloc[-1]), i))
        fig.add_trace(go.Scatter(x=c.index, y=y, name=s, mode="lines", line=dict(color=SERIES[i], width=2.2),
                                 hovertemplate=f"<b>{s}</b> %{{y:.1f}} ج<extra></extra>"))
        fig.add_trace(go.Scatter(x=[c.index[-1]], y=[y.iloc[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=9, color=SERIES[i], line=dict(color="#fff", width=2))))
        fig.add_annotation(x=c.index[-1], y=y.iloc[-1], text=f"<b>{s}</b> {y.iloc[-1] - 100:+.1f}%", showarrow=False,
                           xanchor="left", xshift=8, font=dict(color="#1d2433", size=12))
    fig.add_hline(y=100, line=dict(color="#c9ced6", width=1, dash="dot"))
    style_fig(fig, 420)
    fig.update_layout(hovermode="x unified")
    xs = [t.x for t in fig.data if len(t.x)]
    if xs:
        lo, hi = min(x[0] for x in xs), max(x[-1] for x in xs)
        fig.update_xaxes(range=[lo, hi + (hi - lo) * 0.16])   # مساحة لأسماء الأسهم آخر كل خط
    sec(f"📈 لو حطيت 100 جنيه من {per or '3 شهور'}", "كام بقوا النهارده")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if finals:
        best = max(finals, key=lambda t: t[1])
        worst = min(finals, key=lambda t: t[1])
        html(f'<div class="small" style="margin:-4px 0 6px">الأحسن في المدة دي <b style="color:#1d2433">{best[0]}</b> '
             f'({pct(best[1] - 100, 1)}) · الأضعف <b style="color:#1d2433">{worst[0]}</b> ({pct(worst[1] - 100, 1)})</div>')

    sec("📊 جنب بعض")
    html(compare_metrics(syms, snap, ss.snap_raw))
    top = snap[snap["السهم"].isin(syms)].sort_values("الاحتمالية", ascending=False).iloc[0]
    note("b", "💡", f"حسب الموديل، <b>{top['السهم']}</b> صاحب أعلى فرصة يوصل الهدف ({float(top['الاحتمالية']):.0%}) "
                   f"وحكمه «{top['الحكم'].split(' ')[-1].replace('صالح', 'فرصة').replace('بلاش', 'ابعد')}».")


# ═══════════════════════ 4) صفقاتي ═══════════════════════
def page_trades():
    html('<div class="hello">💼 صفقاتي</div><p class="lead">سجّل الأسهم اللي اشتريتها على ثاندر، والبرنامج هيقولك إمتى تبيع.</p>')
    note("b", "🧭", "<b>قواعد ثابتة:</b> اشتغل بفلوس مش هتحتاجها خلال سنة · التزم بالهدف والوقف والمدة زي ما هم · "
                    "متغيّرش صفتك وانت جوه الصفقة (مضارب يبقى مستثمر عشان السهم نزل) · إدارة المخاطر أهم من التحليل.")
    with st.form("add_trade", clear_on_submit=True):
        a, b, c, d = st.columns([1.3, 1, 1, 1])
        t_sym = a.selectbox("السهم", list(snapshot()["السهم"]))
        t_price = b.number_input("سعر الشراء", 0.0, 1e6, 0.0, 0.01, format="%.2f")
        t_qty = c.number_input("الكمية", 0, 10_000_000, 0, 1)
        t_date = d.date_input("تاريخ الشراء", now.date())
        if st.form_submit_button("➕ سجّل الصفقة"):
            if t_price <= 0 or t_qty <= 0:
                st.error("اكتب سعر الشراء والكمية الأول.")
            else:
                portfolio.add(t_sym, t_price, t_qty, str(t_date))
                st.rerun()
    trades = portfolio.load()
    open_t = [t for t in trades if t["status"] == "open"]
    sec("📂 صفقات مفتوحة", f"{len(open_t)} صفقة")
    if not open_t:
        html('<div class="empty">مفيش صفقات مفتوحة. لما تشتري سهم سجّله فوق.</div>')
    for t in open_t:
        s = portfolio.status(t, ss.clean)
        pv = s["pnl_pct"] or 0
        cls = {"red": "r", "green": "g", "orange": "a"}.get(s["color"], "a")
        html(f"""<div class="box"><div class="head"><div style="display:flex;gap:10px;align-items:center">
<span class="sym">{t['symbol']}</span><span class="badge {cls}">{s['advice']}</span></div>
<div class="big {tone(pv)}" style="font-size:1.5rem">{pct(pv) if s['pnl_pct'] is not None else '—'}</div></div>
<div class="lv3" style="grid-template-columns:repeat(auto-fit,minmax(110px,1fr))">
<div class="lv"><div class="k">اشتريت بـ</div><div class="x">{t['entry_price']:.2f}</div></div>
<div class="lv"><div class="k">دلوقتي</div><div class="x">{s['price'] or 0:.2f}</div></div>
<div class="lv g"><div class="k">الهدف</div><div class="x">{t['target']:.2f}</div></div>
<div class="lv r"><div class="k">الوقف</div><div class="x">{t['stop']:.2f}</div></div>
<div class="lv"><div class="k">جلسات عدّت</div><div class="x">{s['days']} من {C['horizon']}</div></div></div>
<div class="ft">تاريخ الشراء {ltr(t['entry_date'])}</div></div>""")
        x1, x2, _ = st.columns([1, 1, 4])
        if x1.button("✔️ بعت السهم", key="c" + t["id"]):
            portfolio.close(t["id"], s["price"] or t["entry_price"])
            st.rerun()
        with x2.popover("🗑️ امسح"):
            delete_form(t)
    closed = [t for t in trades if t["status"] == "closed"]
    if closed:
        df = pd.DataFrame(closed)
        df["الربح %"] = (df["exit_price"] / df["entry_price"] - 1) * 100 - config.COST_PCT
        sec("📁 صفقات خلصت", f"{len(df)} صفقة")
        stats([("نسبة الكسب", f"{(df['الربح %'] > 0).mean():.0%}", ""),
               ("متوسط الصفقة", pct(df["الربح %"].mean()), "بعد العمولة")])
        st.dataframe(df[["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "الربح %"]].rename(columns={
            "symbol": "السهم", "entry_date": "اشتريت", "entry_price": "بسعر", "exit_date": "بعت", "exit_price": "بسعر البيع"}),
            hide_index=True, width="stretch", column_config={"الربح %": st.column_config.NumberColumn(format="%+.2f")})
        with st.expander("🗑️ امسح صفقة متسجلة بالغلط"):
            labels = {t["id"]: f"{t['symbol']} · اشتريت {t['entry_date']} بـ {t['entry_price']:.2f}" for t in closed}
            pick = st.selectbox("الصفقة", list(labels), format_func=labels.get, key="del_closed")
            delete_form(next(t for t in closed if t["id"] == pick))


def delete_form(t: dict):
    """مسح صفقة — محمي بباسورد عشان محدش يمسح بالغلط."""
    with st.form("del_" + t["id"], clear_on_submit=True, border=False):
        st.caption(f"هتمسح صفقة {t['symbol']} نهائيًا. اكتب الباسورد للتأكيد.")
        pw = st.text_input("الباسورد", type="password", key="pw_" + t["id"])
        if st.form_submit_button("تأكيد المسح", type="primary"):
            if portfolio.delete(t["id"], pw):
                st.toast(f"اتمسحت صفقة {t['symbol']} ✔️")
                st.rerun()
            else:
                st.error("الباسورد غلط — الصفقة متمسحتش.")


# ═══════════════════════ 5) النتايج ═══════════════════════
def page_results():
    html('<div class="hello">📊 النظام شغال كويس؟</div><p class="lead">نتايج حقيقية من ترشيحات البرنامج، ومعاها اختبار الموديل على 3 سنين.</p>')
    part = st.segmented_control("القسم", ["📒 الترشيحات الحقيقية", "🧪 اختبار الموديل"], default="📒 الترشيحات الحقيقية",
                                key="res_part", label_visibility="collapsed")
    rep = swing_rep
    if (part or "📒").startswith("📒"):
        note("b", "ℹ️", "كل يوم بعد الساعة 2:00 البرنامج <b>بيسجّل أعلى 5 أسهم لوحده</b>، وبعد ما المدة تخلص بيحسب حصل إيه فعلًا. "
                        "ده أصدق اختبار، لأن الترشيح بيتسجّل قبل ما النتيجة تبان.")
        jr = journal.evaluate(ss.clean)
        if jr.empty:
            html('<div class="empty">السجل لسه فاضي — هيبدأ يسجّل أول ما تفتح البرنامج بعد الساعة 2:00 في يوم تداول.</div>')
            return
        done = jr[jr["net"].notna()]
        items = [("ترشيحات متسجلة", f"{len(jr)}", ""), ("خلصت", f"{len(done)}", f"مستني {len(jr) - len(done)}")]
        if len(done):
            top1 = done[done["rank"] == 1]
            items.append(("كسبانة", f"{(done['net'] > 0).mean():.0%}", "متوسط " + pct(done["net"].mean())))
            if len(top1):
                items.append(("السهم رقم 1 بس", f"{(top1['net'] > 0).mean():.0%}", "متوسط " + pct(top1["net"].mean())))
        stats(items)
        if len(done):
            ref = (swing.get("rank_tiers") or [{}])[0]
            html(f'<div class="small">للمقارنة، في الاختبار: السهم رقم 1 كسب {ref.get("win_rate", 0):.0%} بمتوسط '
                 f'{pct(ref.get("avg_net_ret", 0))}. محتاج 30–40 صفقة خلصانة على الأقل قبل ما تحكم.</div>')
        show_j = jr[["date", "rank", "symbol", "prob", "price_2pm", "entry", "status", "net"]].rename(columns={
            "date": "اليوم", "rank": "الترتيب", "symbol": "السهم", "prob": "الفرصة", "price_2pm": "سعر 2:00",
            "entry": "سعر الإقفال", "status": "النتيجة", "net": "صافي %"})
        for col, fmt in (("سعر الإقفال", "{:.2f}"), ("صافي %", "{:+.2f}")):
            show_j[col] = show_j[col].map(lambda v, f=fmt: "—" if pd.isna(v) else f.format(v))
        sec("السجل")
        st.dataframe(show_j.sort_values(["اليوم", "الترتيب"], ascending=[False, True]), hide_index=True, width="stretch",
                     column_config={"الفرصة": st.column_config.NumberColumn(format="percent"),
                                    "سعر 2:00": st.column_config.NumberColumn(format="%.2f")})
        return

    p1, pr = rep["portfolio"]["top1"], rep["portfolio_random"]
    stats([
        ("محفظة الموديل سنويًا", pct(p1["cagr"], 0), "أقصى هبوط " + ltr(f"{p1['max_dd']:.0f}%")),
        ("لو اخترت عشوائي", pct(pr["cagr"], 0), "أقصى هبوط " + ltr(f"{pr['max_dd']:.0f}%")),
        ("دقة الترتيب (AUC)", f"{rep['auc']:.3f}", "0.5 = عشوائي · 0.55+ = ميزة حقيقية"),
        ("وصل الهدف لو عشوائي", f"{rep['base_rate']:.0%}", "النسبة الطبيعية في السوق"),
    ])
    html(f'<div class="small">اتدرب {ltr(rep["trained_at"])} على {rep["n_samples"]:,} يوم-سهم من {rep["n_symbols"]} سهم — '
         f'واتختبر من {ltr(rep["test_from"])} لحد {ltr(rep["test_to"])} على فترات ماشافهاش.</div>')
    l, r_ = st.columns(2, gap="medium")
    with l:
        sec("💹 نمو المحفظة في الاختبار")
        fig = go.Figure()
        for key, name, col in (("top1", "الأول كل يوم", SERIES[2]), ("top3", "أول 3 كل يوم", SERIES[0])):
            cv = pd.DataFrame(rep["portfolio"][key]["curve"])
            fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name=name, line=dict(color=col, width=2)))
        cv = pd.DataFrame(pr["curve"])
        fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name="عشوائي", line=dict(color=GRAY, width=2, dash="dot")))
        style_fig(fig, 360)
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with r_:
        sec("🏅 ترتيب السهم ← متوسط المكسب")
        rt = pd.DataFrame(rep["rank_tiers"])
        fig = go.Figure(go.Bar(x=rt["tier"], y=rt["avg_net_ret"], marker_color=[GREEN if v > 0 else RED for v in rt["avg_net_ret"]],
                               text=[f"{v:+.2f}%" for v in rt["avg_net_ret"]], textposition="outside", cliponaxis=False,
                               customdata=np.c_[rt["win_rate"] * 100, rt["n"]],
                               hovertemplate="الترتيب %{x}<br>صافي %{y:+.2f}%<br>كسب %{customdata[0]:.0f}%<br>n=%{customdata[1]:,}<extra></extra>"))
        style_fig(fig, 360)
        fig.update_layout(showlegend=False, bargap=.4)
        fig.update_xaxes(type="category", title="ترتيب السهم في اليوم")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    sec("📅 كل سنة لوحدها")
    stats([(str(y), pct(v, 1), "") for y, v in p1["yearly"].items()])
    note("a", "⚠️", "<b>حدود لازم تعرفها:</b> الأسهم اللي اتشطبت مش موجودة في البيانات، والاختبار بيفترض الشراء بالسعر بالظبط، "
                    "والعائد بالجنيه في فترة تضخم، والأداء السابق مش ضمان. لو نتايجك الحقيقية بعد 30–40 صفقة أقل بوضوح من الاختبار، وقّف.")
    with st.expander("🧱 ثبات الموديل عبر الفترات"):
        st.dataframe(pd.DataFrame(rep["folds"]).rename(columns={"fold": "الفترة", "from": "من", "to": "لحد", "auc": "AUC", "base": "العشوائي"}),
                     hide_index=True, width="stretch")
    with st.expander("🐞 مشاكل اكتشفناها واتصلحت"):
        st.markdown("""
1. **Bid-Ask Bounce** — الدخول بقى على الشمعة اللي بعد الإشارة مش على إغلاقها.
2. **افتتاح TradingView اليومي مزيّف** للأسهم المصرية — الشمعة اليومية بقت بتتبني من شموع الساعة.
3. **أسهم كانت ميتة زمان** — السهم لازم يكون سايل (5 مليون/يوم أو أكتر) *وقتها*.
4. **الفجوة تحت الوقف** — الخسارة بتتحسب بسعر الفتح.
5. **الأسهم المجانية/التجزئة** — أي صفقة فيها فجوة أكبر من 20% بتتشال.
6. **الشمعة اللي لسه ماقفلتش** — بقت بتتحسب صح وقت الجلسة.
7. **معلومة مش متاحة وقت القرار** — الموديل بيشتغل على البيانات **لحد 2:00 بس**.
8. **اختبار التسريب** — على نتايج متلخبطة عشوائيًا الربح بقى ≈ صفر، يعني الميزة حقيقية. ✅
""")
    if intra_rep:
        with st.expander("⚡ الموديل اللحظي (تجريبي)"):
            st.markdown(f"AUC **{intra_rep['auc']:.3f}** — بيرتّب كويس، بس بعد تكلفة 0.4% النتيجة حوالي التعادل، "
                        "علشان كده مش بنستخدمه كإشارة شراء.")
            st.dataframe(pd.DataFrame(intra_rep["buckets"]), hide_index=True, width="stretch")


# ═══════════════════════ 6) الإعدادات ═══════════════════════
def page_settings():
    html('<div class="hello">⚙️ الإعدادات</div>')
    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(border=True):
            st.markdown("**💰 فلوسك**")
            ss.cap = st.number_input("رأس المال اللي هتستثمره (جنيه)", 1_000, 100_000_000, int(ss.cap), 5_000)
            ss.maxpos = st.number_input("أقصى عدد أسهم في نفس الوقت", 1, 10, int(ss.maxpos), 1,
                                        help="الاختبار اتعمل على 5 — كل سهم = رأس المال ÷ العدد ده")
            ss.risk = st.number_input("أقصى خسارة تقبلها في الصفقة الواحدة (% من رأس المال)", 0.25, 5.0,
                                      float(ss.risk), 0.25, format="%.2f",
                                      help="قاعدة إدارة المخاطر: حجم الصفقة = أقصى خسارة ÷ مسافة الوقف. "
                                           f"الوقف على بعد {C['stop_pct']:g}%.")
            st_amt = stake_amount()
            html(f'<div class="small">كل سهم هيتحطله حوالي <b>{st_amt:,.0f} ج</b> — لو الوقف اتضرب تخسر حوالي '
                 f'<b>{st_amt * C["stop_pct"] / 100:,.0f} ج</b> ({st_amt * C["stop_pct"] / ss.cap:.2f}% من رأس المال).</div>')
        with st.container(border=True):
            st.markdown("**🔄 تحديث الأسعار**")
            ss.auto = st.toggle("تحديث تلقائي كل ربع ساعة وقت البورصة", value=bool(ss.auto),
                                help="الأحد–الخميس 9:45–3:00. لازم الصفحة تفضل مفتوحة.")
            if st.button("حدّث الأسعار دلوقتي (حوالي دقيقة ونص)", width="stretch"):
                load_state(refresh=True)
                st.rerun()
            if st.button("📰 حدّث الأخبار (آخر أسبوع — كام دقيقة)", width="stretch"):
                bar = st.progress(0.0, text="بيجيب الأخبار...")
                news.update_many(data.universe(), workers=1,
                                 progress=lambda p, s, n: bar.progress(p, text=f"أخبار {s} ..."))
                bar.empty()
                st.success("الأخبار اتحدّثت ✅")
    with b:
        with st.container(border=True):
            st.markdown("**📱 أسهم ثاندر**")
            st.caption("البرنامج بيعرض أسهم البورصة المصرية اللي بتتداول بالجنيه بس، لأن ثاندر مش بيدعم الأسهم المقيّدة "
                       "بالدولار. لو لقيت سهم مش ظاهر عندك في ثاندر، شيله من هنا.")
            allsyms = data.universe()
            names = data.english_names()
            hidden = st.multiselect("أسهم مش موجودة عندي في ثاندر", allsyms, default=[s for s in data.thndr_hidden() if s in allsyms],
                                    format_func=lambda s: f"{s} — {names.get(s, s)}", placeholder="مفيش")
            if sorted(hidden) != sorted(data.thndr_hidden()):
                data.set_thndr_hidden(hidden)
                ss.pop("snap", None)
                st.rerun()
            html(f'<div class="small">بيتابع دلوقتي <b>{len(allsyms) - len(hidden)}</b> سهم.</div>')
        with st.expander("🧠 تحديث كامل + إعادة تدريب الموديل"):
            st.caption("بينزّل كل البيانات من الأول ويدرّب الموديلين من جديد (حوالي 10 دقايق). اعمله كل أسبوعين.")
            if st.button("ابدأ", width="stretch"):
                import train
                with st.status("شغال...", expanded=True) as s:
                    clean, m15, idx_d, idx_15, ctx = train.load_everything(update=True, log=st.write)
                    train.train_swing(clean, idx_d, ctx, log=st.write)
                    train.train_intraday(clean, m15, idx_15, idx_d, log=st.write)
                    s.update(label="خلص ✅", state="complete")
                ss.pop("clean", None)
                st.rerun()
    tguide = config.ROOT / "دليل_ثاندر.md"
    if tguide.exists():
        with st.expander("📱 دليل ثاندر — القواعد اللي النظام شغال بيها"):
            st.markdown(tguide.read_text(encoding="utf-8"))
    guide = config.ROOT / "البحث_المضاربة_اليومية.md"
    if guide.exists():
        with st.expander("📚 الدليل الكامل (إزاي النظام بيشتغل)"):
            st.markdown(guide.read_text(encoding="utf-8"))


{PAGES[0]: page_home, PAGES[1]: page_stock, PAGES[2]: page_compare, PAGES[3]: page_trades,
 PAGES[4]: page_results, PAGES[5]: page_settings}.get(page or PAGES[0], page_home)()
