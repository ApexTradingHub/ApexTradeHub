"""
Termine der naechsten Quartalszahlen fuer die Aktien, die ApexScan 2 beobachtet (sp900_tickers.txt).
Nur Anzeige im Dashboard, hat keinen Einfluss auf Signale. Quelle: Yahoo. Laeuft nach jedem Scan (vm/run_scan2.sh).
Die Einschaetzung je Aktie kommt aus apex_rating.py.
Scheitert der Abruf, bleibt die alte Datei stehen; das Dashboard blendet vergangene Tage selbst aus.
"""
import json
import sys
from datetime import datetime, timedelta

import pandas as pd

from apex_scan2 import DIR, NY, load_universe

FILE = DIR / "apex_earnings_calendar.json"
DAYS_AHEAD = 21
PAGE, MAX_PAGES = 100, 80


def fetch(start, end):
    """-> alle Zeilen von start bis end (beide einschliesslich)."""
    import yfinance as yf
    cal, parts = yf.Calendars(start=str(start), end=str(end + timedelta(days=1))), []
    for i in range(MAX_PAGES):
        df = cal.get_earnings_calendar(limit=PAGE, offset=i * PAGE, force=True, filter_most_active=False)
        parts.append(df)
        if len(df) < PAGE:
            break
    return pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else pd.DataFrame()


def build(df, universe, start, end):
    """-> [{t, name, date, time, cap}], je Aktie nur der naechste Termin, je Tag die groessten zuerst."""
    best = {}
    for t, r in df.iterrows():
        when = pd.Timestamp(r["Event Start Date"])
        if t not in universe or pd.isna(when) or pd.notna(r.get("Reported EPS")):
            continue
        day = (when.tz_convert(NY) if when.tzinfo else when).date()
        if not start <= day <= end or (t in best and best[t]["date"] <= str(day)):
            continue
        cap = r.get("Marketcap")
        best[t] = {"t": t, "name": str(r.get("Company") or ""), "date": str(day),
                   "time": {"BMO": "vor", "AMC": "nach"}.get(str(r.get("Timing")), ""),
                   "cap": round(float(cap) / 1e9, 1) if pd.notna(cap) else 0}
    return sorted(best.values(), key=lambda x: (x["date"], -x["cap"], x["t"]))


def main():
    start = datetime.now(NY).date()
    end = start + timedelta(days=DAYS_AHEAD)
    df = fetch(start, end)
    items = build(df, set(load_universe()), start, end)
    print(f"Kalender: {len(df)} Termine, davon {len(items)} von unseren Aktien bis {end}")
    if not items:
        sys.exit("Kalender leer - alte Datei bleibt")
    try:
        from apex_rating import add_ratings
        add_ratings(items, start)
    except Exception as e:                                  # Termine auch ohne Einschaetzung zeigen
        print(f"Einschaetzung uebersprungen: {type(e).__name__}: {e}")
    FILE.write_text(json.dumps({"updated": str(start), "until": str(end), "items": items}, ensure_ascii=False).replace('}, {"t"', '},\n{"t"'), encoding="utf-8")


if __name__ == "__main__":
    main()
