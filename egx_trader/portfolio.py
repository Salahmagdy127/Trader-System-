"""متابعة صفقاتك: البرنامج بيقولك إمتى تخرج (هدف / وقف / آخر يوم) عشان الانضباط."""
from __future__ import annotations

import json
import uuid

import pandas as pd

from . import config

PATH = config.DATA_DIR / "trades.json"


def load() -> list[dict]:
    if not PATH.exists():
        return []
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save(trades: list[dict]) -> None:
    PATH.write_text(json.dumps(trades, ensure_ascii=False, indent=1), encoding="utf-8")


def add(symbol: str, entry_price: float, qty: int, entry_date: str) -> None:
    c = config.SWING
    trades = load()
    trades.append({"id": uuid.uuid4().hex[:8], "symbol": symbol, "entry_price": float(entry_price), "qty": int(qty),
                   "entry_date": entry_date, "target": round(entry_price * (1 + c["target_pct"] / 100), 3),
                   "stop": round(entry_price * (1 - c["stop_pct"] / 100), 3), "status": "open"})
    save(trades)


def close(trade_id: str, exit_price: float) -> None:
    trades = load()
    for t in trades:
        if t["id"] == trade_id:
            t.update(status="closed", exit_price=float(exit_price),
                     exit_date=str(pd.Timestamp.now(tz=config.TZ).date()))
    save(trades)


# بصمة باسورد المسح (sha256) — الباسورد نفسه مش متخزّن في الكود
DELETE_HASH = "11cf67150021838b0301bc43e15968e4485f45160af52e0119a606df9eae8209"


def password_ok(password: str) -> bool:
    import hashlib
    import hmac
    return hmac.compare_digest(hashlib.sha256((password or "").encode()).hexdigest(), DELETE_HASH)


def delete(trade_id: str, password: str) -> bool:
    """يمسح الصفقة لو الباسورد صح بس."""
    if not password_ok(password):
        return False
    save([t for t in load() if t["id"] != trade_id])
    return True


def status(trade: dict, clean: dict) -> dict:
    """الحالة الحالية + النصيحة."""
    d = clean.get(trade["symbol"])
    out = {"price": None, "pnl_pct": None, "days": None, "advice": "مفيش بيانات", "color": "gray"}
    if d is None or d.empty:
        return out
    since = d[d.index > pd.Timestamp(trade["entry_date"])]
    price = float(d["close"].iloc[-1])
    days = len(since)
    hi = since["high"].max() if len(since) else float("nan")
    lo = since["low"].min() if len(since) else float("nan")
    pnl = (price / trade["entry_price"] - 1) * 100
    out.update(price=price, pnl_pct=pnl, days=days)
    if pd.notna(lo) and lo <= trade["stop"]:
        out.update(advice="🛑 ضرب الوقف — اخرج فورًا", color="red")
    elif pd.notna(hi) and hi >= trade["target"]:
        out.update(advice="🎯 وصل الهدف — بيع", color="green")
    elif days >= config.SWING["horizon"]:
        out.update(advice=f"⏳ خلصت الـ {config.SWING['horizon']} جلسات — بيع حتى لو خسران (متغيّرش خطتك)",
                   color="orange")
    else:
        out.update(advice=f"✋ استمر — فاضل {config.SWING['horizon'] - days} جلسة", color="blue")
    return out
