"""ينزّل أرشيف أخبار كل الأسهم من 2021 (أول مرة: كام ساعة — بالراحة عشان جوجل ميقفلش) أو آخر أسبوع بس.

    python fetch_news.py          ← الأرشيف الكامل (للأسهم اللي لسه ملهاش أخبار)
    python fetch_news.py --recent ← آخر أسبوع لكل الأسهم (سريع)
"""
import sys
import time

from egx_trader import data, news

syms = data.universe()
news.arabic_names(refresh=True)
if "--recent" in sys.argv:
    todo, full = syms, False
else:
    todo, full = [s for s in syms if not news.load(s)], True
print(f"{'أرشيف كامل' if full else 'آخر أسبوع'}: {len(todo)} سهم", flush=True)
t = time.time()
news.update_many(todo, workers=1, full=full,
                 progress=lambda p, s, n: print(f"{p:5.0%}  {s}: {n} خبر  ({time.time() - t:.0f}s)", flush=True))
print("خلص", flush=True)
