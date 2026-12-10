"""رادار البورصة المصرية.   شغّله:  streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from egx_trader import config, data, features as F, journal, model, portfolio, signals

st.set_page_config(page_title="رادار البورصة المصرية", page_icon="📈", layout="wide")
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stText, button, input, label, p, h1, h2, h3, h4 { font-family: 'Cairo', sans-serif !important; }
.main .block-container, section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
.card { border-radius: 14px; padding: 16px 20px; margin: 4px 0 12px; border: 1px solid rgba(128,128,128,.25); }
.card h2 { margin: 0 0 4px; font-size: 1.8rem; }
.card .sub { opacity: .85; font-size: .95rem; line-height: 1.7; }
.green { background: rgba(22,163,74,.14); border-color: rgba(22,163,74,.55); }
.orange { background: rgba(234,179,8,.13); border-color: rgba(234,179,8,.55); }
.red { background: rgba(220,38,38,.12); border-color: rgba(220,38,38,.5); }
.gray, .blue { background: rgba(128,128,128,.10); }
.why { font-size: .92rem; padding: 2px 0; }
</style>
""", unsafe_allow_html=True)

GREEN, RED, BLUE, AMBER, GRAY = "#16a34a", "#dc2626", "#2563eb", "#d97706", "#6b7280"
C = config.SWING
TP_S, SL_S = f"+{C['target_pct']:g}%", f"−{C['stop_pct']:g}%"


def ltr(txt) -> str:
    """الأرقام بعلامات (+5%) بتتقلب جوه النص العربي — نعزلها."""
    return f"<bdi dir='ltr'>{txt}</bdi>"


# ═══════════════════════ البيانات ═══════════════════════
def load_state(refresh: bool = False):
    ss = st.session_state
    if refresh or "clean" not in ss:
        syms = data.universe()
        if refresh:
            bar = st.progress(0.0, text="بيحدّث الأسعار من TradingView...")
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


def last_session_close(now: pd.Timestamp) -> pd.Timestamp:
    """آخر وقت البيانات فيه بقت نهائية: 3:00 العصر في آخر يوم تداول (الأحد–الخميس) عدّى."""
    t = now.normalize() + pd.Timedelta(hours=15)
    while t > now or t.dayofweek in (4, 5):
        t -= pd.Timedelta(days=1)
    return t


def refresh_due() -> bool:
    ss = st.session_state
    if not ss.get("auto_refresh", True) or "fetched" not in ss:
        return False
    now = pd.Timestamp.now(tz=config.TZ)
    if ss.fetched >= now.floor(f"{REFRESH_MIN}min"):
        return False                      # اتحدّث في ربع الساعة دي خلاص
    in_session = now.dayofweek not in (4, 5) and 9 * 60 + 45 <= now.hour * 60 + now.minute <= 15 * 60
    # وقت الجلسة: كل ربع ساعة. براها: مرة واحدة بس لو الأسعار أقدم من قفل آخر جلسة
    return in_session or ss.fetched < last_session_close(now)


load_state()
if refresh_due():
    load_state(refresh=True)
ss = st.session_state
swing, swing_rep = model.load("swing")
intra, intra_rep = model.load("intraday")

# ═══════════════════════ الشريط الجانبي ═══════════════════════
with st.sidebar:
    st.header("⚙️ الإعدادات")
    mstate, mtxt = signals.market_status()
    st.markdown(f"**{mtxt}**")
    st.caption(f"آخر تحديث للأسعار: {ss.fetched:%Y-%m-%d %H:%M} · آخر جلسة في البيانات: {ss.panel['ctx_date'].max():%Y-%m-%d}")
    st.toggle("🔁 تحديث تلقائي كل ربع ساعة", key="auto_refresh", value=True,
              help="وقت الجلسة (الأحد–الخميس 9:45–3:00) بيحدّث الأسعار كل ربع ساعة على مواعيد الساعة — "
                   "يعني هيحدّث لوحده الساعة 2:00 بالظبط وقت القرار. بره الجلسة بيحدّث مرة واحدة بعد القفل. "
                   "لازم الصفحة تفضل مفتوحة في المتصفح.")

    @st.fragment(run_every=60)
    def auto_refresh_watch():
        # بيصحى كل دقيقة؛ لو جه ميعاد التحديث يعيد تشغيل الصفحة كلها (والتحميل نفسه بيحصل فوق)
        if refresh_due():
            st.rerun()

    auto_refresh_watch()
    if st.button("🔄 حدّث الأسعار دلوقتي (≈ 1.5 دقيقة)", width="stretch"):
        load_state(refresh=True)
        st.rerun()
    st.divider()
    capital = st.number_input("رأس المال (جنيه)", 1_000, 100_000_000, 100_000, 5_000)
    max_pos = st.slider("أقصى عدد صفقات مفتوحة", 1, 10, 5, help="الاختبار اتعمل على 5 — كل صفقة = رأس المال ÷ 5")
    st.divider()
    with st.expander("🧠 تحديث كامل + إعادة تدريب"):
        st.caption("بينزّل كل البيانات من الأول ويدرّب الموديلين ويعمل الاختبار من جديد (≈ 10 دقايق). اعمله كل أسبوعين.")
        if st.button("ابدأ", width="stretch"):
            import train
            with st.status("شغال...", expanded=True) as s:
                clean, m15, idx_d, idx_15, ctx = train.load_everything(update=True, log=st.write)
                train.train_swing(clean, idx_d, ctx, log=st.write)
                train.train_intraday(clean, m15, idx_15, idx_d, log=st.write)
                s.update(label="خلص ✅", state="complete")
            load_state()
            st.rerun()

if swing is None:
    st.warning("الموديل لسه متدربش — افتح «تحديث كامل + إعادة تدريب» في الشريط الجانبي.")
    st.stop()


def decision_complete(sdate) -> bool:
    """الترتيب نهائي لو الجلسة بتاعته عدّت الساعة 2:00."""
    now = pd.Timestamp.now(tz=config.TZ).tz_localize(None)
    return sdate < now.normalize() or now.hour >= F.DECISION_HOUR


def snapshot():
    if "snap" not in ss:
        ss.snap, ss.snap_raw = signals.swing_snapshot(ss.panel, swing)
        journal.record(ss.snap, decision_complete(ss.snap.attrs["date"]))
    return ss.snap


# ═══════════════════════ الرأس ═══════════════════════
st.title("📈 رادار البورصة المصرية")
st.caption(f"الموديل بيبص على السوق <b>زي ما هو الساعة 2:00</b> ويرتّب كل الأسهم السائلة: <b>احتمال السهم يوصل "
           f"{ltr(TP_S)} قبل ما ينزل {ltr(SL_S)} خلال {C['horizon']} جلسات</b> لو اشتريته بين 2:00 و2:25 (أو في مزاد سعر الإقفال). "
           "الحكم مبني على اختبار أمين على ~3 سنين ماشافهاش. <b>أداة مساعدة، مش نصيحة استثمارية.</b>",
           unsafe_allow_html=True)

tab_pick, tab_stock, tab_trades, tab_journal, tab_model, tab_guide = st.tabs(
    ["🎯 ترشيحات النهارده", "🔍 حلّل سهم", "💼 صفقاتي", "📒 سجل الترشيحات", "🧪 الموديل صادق؟", "📚 الدليل"])


# ═══════════════════════ 1) الترشيحات ═══════════════════════
with tab_pick:
    snap = snapshot()
    sdate = snap.attrs["date"]
    today = pd.Timestamp.now(tz=config.TZ).tz_localize(None).normalize()
    if sdate == today and mstate == "closing":
        st.success("⏰ **ده وقت التنفيذ** — الترتيب نهائي (بيانات لحد 2:00). اشتري الأسهم 🟢 دلوقتي لحد 2:15، "
                   "أو في مزاد/جلسة التداول على سعر الإقفال (2:15–2:30). الاتنين نتيجتهم في الاختبار واحدة.")
    elif sdate == today and mstate == "open":
        st.info("الجلسة شغالة — الترتيب **مبدئي** (بيانات لحد دلوقتي بس). القرار النهائي بعد 2:00 — سيب الصفحة مفتوحة وهتتحدّث لوحدها الساعة 2:00.")
    else:
        st.warning(f"الترتيب ده من جلسة **{sdate:%Y-%m-%d}** وفاتت. ⚠️ الميزة كلها تقريبًا في الشراء **نفس اليوم** بين 2:00 و2:25 — "
                   "الشراء على افتتاح اليوم اللي بعده كان أضعف بكتير في الاختبار. استنى ترتيب جلسة النهارده الساعة 2:00.")

    picks = snap[snap["الحكم"].str.contains("صالح")]
    tiers = {t["tier"]: t for t in swing.get("rank_tiers", [])}
    t1 = tiers.get("1", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("أسهم 🟢 صالحة النهارده", len(picks))
    c2.metric("السهم رقم 1 تاريخيًا كسب", f"{t1.get('win_rate', 0):.0%}", f"{t1.get('avg_net_ret', 0):+.2f}% للصفقة")
    pf = (swing_rep or {}).get("portfolio", {}).get("top1", {})
    c3.metric("محفظة «الأول كل يوم» سنويًا", f"{pf.get('cagr', 0):+.0f}%", f"أقصى هبوط {pf.get('max_dd', 0):.0f}%",
              delta_color="off")
    breadth = (snap["التغير %"] > 0).mean()
    c4.metric("اتساع السوق (أسهم خضرا)", f"{breadth:.0%}")

    cols = st.columns(max(1, len(picks)) if len(picks) else 1)
    for col, (_, r) in zip(cols, picks.iterrows()):
        stake = capital / max_pos
        qty = int(stake // r["السعر"]) if r["السعر"] else 0
        col.markdown(f"""<div class="card green"><h2>#{int(r['الترتيب'])} {r['السهم']}</h2>
          <div class="sub">{r['الاسم']}<br>
          السعر <b>{r['السعر']:.2f}</b> · النهارده {ltr(f"{r['التغير %']:+.2f}%")}<br>
          احتمالية الهدف <b>{r['الاحتمالية']:.0%}</b><br>
          🎯 {r['السعر'] * (1 + C['target_pct'] / 100):.2f} · 🛑 {r['السعر'] * (1 - C['stop_pct'] / 100):.2f} · ⏳ {C['horizon']} جلسات<br>
          الكمية ≈ <b>{qty:,}</b> سهم ({stake:,.0f} ج)</div></div>""", unsafe_allow_html=True)

    show = snap.drop(columns=["_color"]).copy()
    st.dataframe(show, hide_index=True, width="stretch", height=520, column_config={
        "الترتيب": st.column_config.NumberColumn(format="%d"),
        "السعر": st.column_config.NumberColumn(format="%.2f"),
        "التغير %": st.column_config.NumberColumn(format="%+.2f"),
        "الاحتمالية": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=0.7),
        "تاريخيًا كسبان": st.column_config.NumberColumn(format="percent", help="نسبة الصفقات الكسبانة لأسهم في نفس الترتيب في فترة الاختبار"),
        "تاريخيًا صافي %": st.column_config.NumberColumn(format="%+.2f", help="متوسط صافي الصفقة بعد التكلفة لنفس الترتيب"),
        "RVOL": st.column_config.NumberColumn(format="%.2f×"),
        "RSI": st.column_config.NumberColumn(format="%.0f"),
        "أسبوع %": st.column_config.NumberColumn(format="%+.1f"),
    })


# ═══════════════════════ 2) حلّل سهم ═══════════════════════
def daily_chart(d: pd.DataFrame, sym: str, levels: dict):
    d = d.tail(160)
    ma = {n: ss.clean[sym]["close"].rolling(n).mean().reindex(d.index) for n in (20, 50, 200)}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.78, .22], vertical_spacing=.03)
    x = d.index.strftime("%y-%m-%d")
    o = d["open"].fillna(d["close"].shift())
    fig.add_trace(go.Candlestick(x=x, open=o, high=d["high"].fillna(d["close"]), low=d["low"].fillna(d["close"]),
                                 close=d["close"], name=sym, increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    for n, col in ((20, BLUE), (50, AMBER), (200, GRAY)):
        fig.add_trace(go.Scatter(x=x, y=ma[n], name=f"متوسط {n}", line=dict(color=col, width=1.4)), 1, 1)
    for name, (lvl, col) in levels.items():
        fig.add_hline(y=lvl, line=dict(color=col, width=1.3, dash="dot"), annotation_text=f"{name} {lvl:.2f}",
                      annotation_position="top left", row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=d["volume"], marker_color=np.where(d["close"] >= o, GREEN, RED), opacity=.55,
                         name="الحجم"), 2, 1)
    fig.update_layout(height=560, margin=dict(l=8, r=8, t=8, b=8), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.03), hovermode="x unified")
    fig.update_xaxes(type="category", nticks=10)
    return fig


def intraday_chart(f: pd.DataFrame, sym: str, thr: float):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.6, .18, .22], vertical_spacing=.03)
    x = f.index.strftime("%m-%d %H:%M")
    fig.add_trace(go.Candlestick(x=x, open=f["open"], high=f["high"], low=f["low"], close=f["close"], name=sym,
                                 increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["vwap"], name="VWAP", line=dict(color=AMBER, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["ema9"], name="EMA9", line=dict(color=BLUE, width=1.2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["or_high"], name="أعلى الافتتاح", line=dict(color=GREEN, width=1, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["or_low"], name="أدنى الافتتاح", line=dict(color=RED, width=1, dash="dash")), 1, 1)
    fig.add_trace(go.Bar(x=x, y=f["volume"], marker_color=np.where(f["close"] >= f["open"], GREEN, RED),
                         opacity=.55, name="الحجم"), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=f["prob"], name="احتمالية لحظية", fill="tozeroy", line=dict(color=BLUE)), 3, 1)
    fig.add_hline(y=thr, line=dict(color=GREEN, dash="dash", width=1), row=3, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, .6], row=3, col=1)
    fig.update_layout(height=560, margin=dict(l=8, r=8, t=8, b=8), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.03), hovermode="x unified")
    fig.update_xaxes(type="category", nticks=10)
    return fig


with tab_stock:
    snap = snapshot()
    options = list(snap["السهم"])
    sym = st.selectbox("اختار السهم", options, format_func=lambda s: f"{s} — {snap.set_index('السهم').at[s, 'الاسم']}")
    r = snap.set_index("السهم").loc[sym]
    prow = ss.snap_raw.set_index("symbol").loc[[sym]]
    color = r["_color"]
    rank = int(r["الترتيب"]) if pd.notna(r["الترتيب"]) else None
    rec = model.rank_record(swing, rank) if rank else None
    price = float(r["السعر"])
    target, stop = price * (1 + C["target_pct"] / 100), price * (1 - C["stop_pct"] / 100)

    left, right = st.columns([1, 2.1])
    with left:
        hist = (f"<br>لما سهم كان في الترتيب ده في الاختبار: كسب <b>{rec['win_rate']:.0%}</b> من <b>{rec['n']:,}</b> صفقة، "
                f"صافي متوسط <b>{ltr(format(rec['avg_net_ret'], '+.2f') + '%')}</b>") if rec else ""
        st.markdown(f"""<div class="card {color}"><h2>{r['الحكم']}</h2>
            <div class="sub">{r['السبب']}<br>احتمالية يوصل {ltr(TP_S)} قبل {ltr(SL_S)}:
            <b style="font-size:1.4rem">{r['الاحتمالية']:.0%}</b> <span style="opacity:.7">(المتوسط العام ≈ {swing_rep['base_rate']:.0%})</span>{hist}</div></div>""",
                    unsafe_allow_html=True)
        stake = capital / max_pos
        qty = int(stake // price) if price else 0
        st.markdown(f"""
| خطة الصفقة | |
|---|---|
| ▶️ الدخول | **≈ {price:.2f}** (2:00–2:25 أو مزاد الإقفال) |
| 🎯 الهدف | **{target:.2f}** |
| 🛑 الوقف | **{stop:.2f}** |
| ⏳ أقصى مدة | **{C['horizon']} جلسات** وبعدين اقفل |
| 📦 الكمية | **{qty:,}** سهم ≈ {qty * price:,.0f} ج |
| ⚠️ أقصى خسارة | ≈ {qty * (price - stop):,.0f} ج |
""")
        pos, neg = signals.explain(swing, prow)[0]
        st.markdown("##### ليه؟")
        for name, val, c in pos:
            st.markdown(f"<div class='why'>⬆️ {name} <span style='opacity:.6'>({ltr(f'{val:.2f}')})</span></div>", unsafe_allow_html=True)
        for name, val, c in neg:
            st.markdown(f"<div class='why'>⬇️ {name} <span style='opacity:.6'>({ltr(f'{val:.2f}')})</span></div>", unsafe_allow_html=True)
        p = prow.iloc[0]
        st.markdown("##### الصورة الفنية")
        checks = [
            ("فوق متوسط 50 يوم", p["dist_ma50"] > 0), ("فوق متوسط 200 يوم", p["dist_ma200"] > 0),
            ("RSI مش متشبع شراء (< 70)", p["rsi14"] < 70), ("السيولة كويسة (≥ 20 مليون/يوم)", p["log_value20"] >= np.log1p(20e6)),
            ("أقوى من المؤشر الشهر ده", p["rs20"] > 0), ("السوق نفسه فوق متوسط 50", p["idx_dist_ma50"] > 0),
        ]
        for label, ok in checks:
            st.markdown(f"<div class='why'>{'✅' if ok else '❌'} {label}</div>", unsafe_allow_html=True)
        st.caption("الصورة الفنية للمعلومية — الحكم نفسه جاي من الموديل اللي اتختبر، مش من العلامات دي.")
    with right:
        view = st.radio("الشارت", ["يومي (6 شهور)", "لحظي 15 دقيقة (تجريبي)"], horizontal=True)
        if view.startswith("يومي"):
            st.plotly_chart(daily_chart(ss.clean[sym], sym, {"الهدف": (target, GREEN), "الوقف": (stop, RED)}),
                            width="stretch", config={"displayModeBar": False})
        else:
            if "panel_final" not in ss:
                ss.panel_final = F.daily_panel(ss.clean, ss.idx_d)
            f = signals.intraday_view(sym, ss.m15, ss.panel_final, ss.idx_15, intra)
            if f is None:
                st.info("مفيش بيانات 15 دقيقة للسهم ده.")
            else:
                st.plotly_chart(intraday_chart(f, sym, 0.45), width="stretch", config={"displayModeBar": False})
                st.caption("⚠️ الموديل اللحظي **تجريبي**: بيتوقع كويس (AUC ≈ "
                           f"{(intra_rep or {}).get('auc', 0):.2f}) بس في الاختبار كان حوالي التعادل بعد التكاليف. "
                           "استخدمه للتوقيت بس، مش كإشارة شراء لوحده. "
                           "📱 **على ثاندر من غير «ثاندر تريدر» مش هتقدر تبيع في نفس اليوم** — أي سهم تشتريه "
                           "أقرب بيع ليه الجلسة اللي بعدها، فمتعتمدش على المضاربة اللحظية.")


# ═══════════════════════ 3) صفقاتي ═══════════════════════
with tab_trades:
    with st.form("add_trade", clear_on_submit=True):
        a, b, c, d = st.columns([1.3, 1, 1, 1])
        t_sym = a.selectbox("السهم", list(snapshot()["السهم"]))
        t_price = b.number_input("سعر الشراء", 0.0, 1e6, 0.0, 0.01, format="%.2f")
        t_qty = c.number_input("الكمية", 0, 10_000_000, 0, 1)
        t_date = d.date_input("تاريخ الشراء", pd.Timestamp.now(tz=config.TZ).date())
        if st.form_submit_button("➕ سجّل صفقة") and t_price > 0:
            portfolio.add(t_sym, t_price, t_qty, str(t_date))
            st.rerun()
    trades = portfolio.load()
    open_t = [t for t in trades if t["status"] == "open"]
    if not open_t:
        st.info("مفيش صفقات مفتوحة. لما تشتري سهم سجّله هنا، والبرنامج هيقولك إمتى تخرج.")
    for t in open_t:
        s = portfolio.status(t, ss.clean)
        cls = {"red": "red", "green": "green", "orange": "orange"}.get(s["color"], "gray")
        pnl = f"{s['pnl_pct']:+.2f}%" if s["pnl_pct"] is not None else "—"
        st.markdown(f"""<div class="card {cls}"><h2>{t['symbol']} — {s['advice']}</h2>
          <div class="sub">دخول {t['entry_price']:.2f} يوم {t['entry_date']} · دلوقتي {s['price'] or 0:.2f} ({ltr(pnl)}) ·
          🎯 {t['target']:.2f} · 🛑 {t['stop']:.2f} · جلسات عدّت: {s['days']}</div></div>""", unsafe_allow_html=True)
        x1, x2, _ = st.columns([1, 1, 4])
        if x1.button("قفلت الصفقة", key="c" + t["id"]):
            portfolio.close(t["id"], s["price"] or t["entry_price"])
            st.rerun()
        if x2.button("امسح", key="d" + t["id"]):
            portfolio.delete(t["id"])
            st.rerun()
    closed = [t for t in trades if t["status"] == "closed"]
    if closed:
        df = pd.DataFrame(closed)
        df["الربح %"] = (df["exit_price"] / df["entry_price"] - 1) * 100 - config.COST_PCT
        st.markdown(f"##### الصفقات المقفولة — نسبة الكسب {(df['الربح %'] > 0).mean():.0%} · متوسط {df['الربح %'].mean():+.2f}%")
        st.dataframe(df[["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "الربح %"]], hide_index=True, width="stretch")


# ═══════════════════════ 3.5) سجل الترشيحات ═══════════════════════
with tab_journal:
    st.markdown("كل يوم بعد الساعة 2:00 البرنامج **بيسجّل أعلى 5 أسهم لوحده**، وبعد ما المدة تخلص بيحسب حصل إيه فعلًا. "
                "ده **اختبار حي** — أصدق من أي اختبار على الماضي، لأن الترشيح اتسجّل قبل ما النتيجة تبان.")
    jr = journal.evaluate(ss.clean)
    if jr.empty:
        st.info("السجل لسه فاضي — أول ما تفتح البرنامج بعد الساعة 2:00 في يوم تداول هيبدأ يسجّل.")
    else:
        done = jr[jr["net"].notna()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ترشيحات متسجلة", len(jr))
        c2.metric("خلصت", len(done))
        if len(done):
            top1 = done[done["rank"] == 1]
            c3.metric("كسبان (كل الخلصانة)", f"{(done['net'] > 0).mean():.0%}", f"{done['net'].mean():+.2f}% متوسط")
            if len(top1):
                c4.metric("السهم رقم 1 بس", f"{(top1['net'] > 0).mean():.0%}", f"{top1['net'].mean():+.2f}% · n={len(top1)}")
            ref = (swing.get("rank_tiers") or [{}])[0]
            st.caption(f"للمقارنة، في الاختبار: السهم رقم 1 كسب {ref.get('win_rate', 0):.0%} بمتوسط {ref.get('avg_net_ret', 0):+.2f}%. "
                       "محتاج على الأقل 30–40 صفقة خلصانة قبل ما تحكم.")
        show_j = jr[["date", "rank", "symbol", "prob", "price_2pm", "entry", "status", "net"]].rename(columns={
            "date": "اليوم", "rank": "الترتيب", "symbol": "السهم", "prob": "الاحتمالية", "price_2pm": "سعر 2:00",
            "entry": "سعر الإقفال", "status": "النتيجة", "net": "صافي %"})
        st.dataframe(show_j.sort_values(["اليوم", "الترتيب"], ascending=[False, True]), hide_index=True, width="stretch",
                     column_config={"الاحتمالية": st.column_config.NumberColumn(format="percent"),
                                    "سعر الإقفال": st.column_config.NumberColumn(format="%.2f"),
                                    "صافي %": st.column_config.NumberColumn(format="%+.2f")})


# ═══════════════════════ 4) الموديل صادق؟ ═══════════════════════
with tab_model:
    rep = swing_rep
    st.markdown(f"**الموديل الأساسي (سوينج)** — اتدرب {rep['trained_at']} على **{rep['n_samples']:,}** يوم-سهم من "
                f"**{rep['n_symbols']}** سهم. الاختبار: Walk-Forward على **{rep['test_from']} → {rep['test_to']}** — "
                "كل فترة الموديل اتدرب على اللي قبلها بس وماشافهاش.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC", f"{rep['auc']:.3f}", help="0.5 = عشوائي. في الأسهم، 0.55–0.60 ثابتة = ميزة حقيقية.")
    c2.metric("وصل الهدف (عشوائي)", f"{rep['base_rate']:.0%}")
    p1, pr = rep["portfolio"]["top1"], rep["portfolio_random"]
    c3.metric("محفظة الموديل سنويًا", f"{p1['cagr']:+.0f}%", f"أقصى هبوط {p1['max_dd']:.0f}%", delta_color="off")
    c4.metric("محفظة عشوائية سنويًا", f"{pr['cagr']:+.0f}%", f"أقصى هبوط {pr['max_dd']:.0f}%", delta_color="off")

    l, r_ = st.columns(2)
    with l:
        st.markdown("##### ترتيب السهم ← صافي الصفقة (بعد التكلفة)")
        rt = pd.DataFrame(rep["rank_tiers"])
        fig = go.Figure(go.Bar(x=rt["tier"], y=rt["avg_net_ret"], marker_color=[GREEN if v > 0 else RED for v in rt["avg_net_ret"]],
                               text=[f"{v:+.2f}%<br>{w:.0%} كسب<br>n={n:,}" for v, w, n in zip(rt["avg_net_ret"], rt["win_rate"], rt["n"])],
                               textposition="outside"))
        fig.update_layout(height=360, margin=dict(l=8, r=8, t=24, b=8), xaxis_title="الترتيب في اليوم", yaxis_title="صافي %")
        st.plotly_chart(fig, width="stretch")
    with r_:
        st.markdown("##### منحنى المحفظة (5 مراكز، كل صفقة 20%)")
        fig = go.Figure()
        for key, name, col in (("top1", "الأول كل يوم", GREEN), ("top3", "أول 3 كل يوم", BLUE)):
            cv = pd.DataFrame(rep["portfolio"][key]["curve"])
            fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name=name, line=dict(color=col, width=2.3)))
        cv = pd.DataFrame(pr["curve"])
        fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name="عشوائي", line=dict(color=GRAY, dash="dot")))
        fig.update_layout(height=360, margin=dict(l=8, r=8, t=24, b=8), yaxis_title="العائد التراكمي %",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
    st.markdown("##### كل سنة لوحدها (محفظة «الأول كل يوم»)")
    st.dataframe(pd.DataFrame({str(y): [f"{v:+.1f}%"] for y, v in p1["yearly"].items()}), hide_index=True, width="stretch")
    st.markdown("##### ثبات الموديل عبر الفترات")
    st.dataframe(pd.DataFrame(rep["folds"]).rename(columns={"fold": "الفترة", "from": "من", "to": "لحد", "auc": "AUC", "base": "العشوائي"}),
                 hide_index=True, width="stretch")

    st.markdown("##### 🐞 مشاكل اكتشفناها واتصلحت (عشان تعرف الأرقام دي جاية منين)")
    st.markdown("""
1. **Bid-Ask Bounce** — أول نسخة كانت بتفترض الدخول على إغلاق الشمعة اللي طلّعت الإشارة → نسبة نجاح وهمية وصلت 84%. اتصلح: الدخول على الشمعة اللي بعدها.
2. **افتتاح TradingView اليومي مزيّف** — للأسهم المصرية بيبقى = إغلاق امبارح في 86% من الأيام، والحقيقي أعلى بـ 0.38% في المتوسط. كان بيضخّم الأرباح جدًا. اتصلح: الشمعة اليومية بتتبني من شموع الساعة.
3. **أسهم كانت ميتة زمان** — أسهم سايلة النهارده كانت بتتداول بالعافية في 2020–2021 وأرباحها كانت وهمية. اتصلح: السهم لازم يكون سايل (≥ 5 مليون/يوم) *وقتها*.
4. **الفجوة تحت الوقف** — لو السهم فتح تحت الوقف، الخسارة الحقيقية أكبر من 3%. اتصلح: بنحسبها بسعر الفتح.
5. **الأسهم المجانية/التجزئة** — بتعمل قفزات وهمية. اتصلح: أي صفقة فيها فجوة > 20% بتتشال.
6. **الشمعة اللي لسه ماقفلتش** — مكانتش بتتحسب صح وقت الجلسة. اتصلح.
7. **معلومة مش متاحة وقت القرار** — الموديل كان بيستخدم سعر الإقفال وحركة آخر نص ساعة، وده مش معروف وانت بتقرر. اتصلح: الموديل بيتدرب ويشتغل على البيانات **لحد 2:00 بس** — ده الرقم الحقيقي.
8. **اختبار التسريب** — دربنا الموديل على نتايج متلخبطة عشوائيًا → الربح بقى ≈ صفر. يعني الميزة جاية من أنماط حقيقية مش من غلطة في البيانات. ✅
""")
    st.warning("**حدود لازم تعرفها:** (1) الأسهم اللي اتشطبت من البورصة مش موجودة في البيانات، وده بيحسّن النتائج شوية. "
               "(2) الاختبار بيفترض الشراء بسعر القفل بالظبط؛ الواقع فيه انزلاق بسيط. "
               "(3) العائد بالجنيه في فترة تضخم. (4) الأداء السابق مش ضمان — لو السوق اتغير الميزة ممكن تقل. "
               "راقب قسم «صفقاتي»: لو نتايجك الحقيقية بعد 30–40 صفقة أقل بوضوح من الاختبار، وقّف.")
    if intra_rep:
        with st.expander("الموديل اللحظي (تجريبي)"):
            st.markdown(f"AUC **{intra_rep['auc']:.3f}** على {intra_rep['test_from']} → {intra_rep['test_to']} — بيعرف يرتّب كويس، "
                        "بس بعد تكلفة 0.4% النتيجة حوالي التعادل، علشان كده مش بنستخدمه كإشارة شراء.")
            st.dataframe(pd.DataFrame(intra_rep["buckets"]), hide_index=True, width="stretch")


# ═══════════════════════ 5) الدليل ═══════════════════════
with tab_guide:
    guide = config.ROOT / "البحث_المضاربة_اليومية.md"
    if guide.exists():
        st.markdown(guide.read_text(encoding="utf-8"))
