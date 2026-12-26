"""
Einschaetzung fuer den Kalender: Wie wahrscheinlich kommt eine Aktie nach ihren Zahlen auf die Beobachtungsliste?

Logistisches Modell aus den letzten 12 Quartalsmeldungen der Aktie (nur Vergangenheit). Geprueft 2017-2026, Jahr fuer Jahr
immer nur mit aelteren Daten trainiert: AUC 0.71 (jedes Jahr 0.64-0.76). Grundquote 11 %.
  gering  < 6 %   -> eingetreten  3 %      mittel 6-18 % -> 11 %      hoch >= 18 % -> 24 %
Sagt NICHTS ueber den Gewinn nach einem Kaufsignal (Drittel nach Chance: kein Unterschied). Deshalb nur Anzeige.
Fit-Skript und Zahlen: SCANNER_V2.md.
"""
import json
import math
from datetime import date, timedelta

import pandas as pd

from apex_scan2 import DIR, MIN_REACTION, MIN_SURPRISE, fetch_reports, load_prices

HISTORY_FILE = DIR / "apex_earn_history.json"     # {Ticker: {"e": [[Tag, Ueberraschung % vom Kurs, Reaktion gg. SPY]], "tried": Tag}}
W, SHRINK, MIN_EVENTS = 12, 6, 4
LOW, HIGH = 6, 18                                 # Grenzen in Prozent
MAX_REFRESH = 40                                  # Abfragen je Lauf, sonst sperrt Yahoo auch den Scanner
# angepasst am 26.12.2026 auf 38657 Meldungen 2013-2026; Reihenfolge: Listenquote, klar besser, Reaktion, Bewegung, Ueberraschung
BASE = [0.11007, 0.23618, 0.33101]
COEF = [-2.27449, 0.10034, 0.59244, -0.18466, 0.33491, -0.11540]
MEAN = [0.10566, 0.23163, 0.31761, 1.51301, 0.11348]
SD = [0.08138, 0.14658, 0.10271, 0.41790, 0.19633]


def features(events):
    ev = events[-W:]
    n = len(ev)
    quote = lambda hits, base: (hits + SHRINK * base) / (n + SHRINK)
    beat = sum(s >= MIN_SURPRISE for _, s, _ in ev)
    up = sum(r >= MIN_REACTION for _, _, r in ev)
    hit = sum(s >= MIN_SURPRISE and r >= MIN_REACTION for _, s, r in ev)
    move = sum(min(abs(r), 20) for *_, r in ev) / n
    x = [quote(hit, BASE[0]), quote(beat, BASE[1]), quote(up, BASE[2]), math.log1p(move),
         sum(max(-2, min(2, s)) for _, s, _ in ev) / n]
    return x, {"n": n, "hit": hit, "beat": beat, "move": round(move, 1)}


def rate(events):
    """-> {p, n, hit, beat, move} oder None bei zu wenig Vorgeschichte. p in Prozent."""
    if len(events) < MIN_EVENTS:
        return None
    x, info = features(events)
    z = COEF[0] + sum(c * max(-4, min(4, (v - m) / s)) for c, v, m, s in zip(COEF[1:], x, MEAN, SD))
    return {"p": round(100 / (1 + math.exp(-z))), **info}


def events_from(reports, close, t):
    """Vergangene Meldungen -> [[Tag, Ueberraschung, Reaktion]], gleiche Rechnung wie im Scanner."""
    days, c, spy, out = close.index, close[t], close["SPY"], {}
    for ts, est, eps in reports:
        if pd.isna(est) or pd.isna(eps):
            continue
        k = days.searchsorted(ts.normalize(), side="right" if ts.hour >= 15 else "left")
        if not 1 <= k < len(days) or ts.normalize() < days[0]:
            continue
        a, b = c.iloc[k - 1], c.iloc[k]
        if pd.notna(a) and pd.notna(b):
            out[str(days[k].date())] = [str(days[k].date()), round(float((eps - est) / a * 100), 3),
                                        round(float((b / a - spy.iloc[k] / spy.iloc[k - 1]) * 100), 2)]
    return [out[d] for d in sorted(out)]


def stale(h, report_day, today):
    """Fehlt die letzte Meldung? Abstand zwischen zwei Quartalen ist rund 91 Tage."""
    if h and h.get("tried") and (today - date.fromisoformat(h["tried"])).days < 7:
        return False
    return not h or not h["e"] or (date.fromisoformat(report_day) - date.fromisoformat(h["e"][-1][0])).days > 120


def refresh(hist, items, today):
    """Fehlende Vorgeschichte nachladen, die naechsten Termine zuerst."""
    todo = [x["t"] for x in items if stale(hist.get(x["t"]), x["date"], today)][:MAX_REFRESH]
    if not todo:
        return 0
    close, fails, done = load_prices(todo, period="5y")["Close"], 0, 0
    for t in todo:
        rep = fetch_reports(t, limit=20) if t in close else []
        if rep is None:
            fails += 1
            if fails >= 3:
                break                                   # Yahoo bremst, morgen weiter
            continue
        old = hist.get(t, {"e": []})
        ev = {e[0]: e for e in old["e"]} | {e[0]: e for e in (events_from(rep, close, t) if rep else [])}
        hist[t] = {"e": [ev[d] for d in sorted(ev)][-W:], "tried": str(today)}
        done += 1
    return done


def add_ratings(items, today):
    hist = json.loads(HISTORY_FILE.read_text(encoding="utf-8")) if HISTORY_FILE.exists() else {}
    try:
        n = refresh(hist, items, today)
    except Exception as e:
        n = 0
        print(f"Vorgeschichte nicht aktualisiert: {type(e).__name__}")
    if n:
        HISTORY_FILE.write_text("{\n" + ",\n".join(f"{json.dumps(t)}: {json.dumps(hist[t], separators=(',', ':'))}"
                                                   for t in sorted(hist)) + "\n}", encoding="utf-8")
    for x in items:
        r = rate(hist.get(x["t"], {"e": []})["e"])
        if r:
            x["r"] = r
    print(f"Einschaetzung: {sum('r' in x for x in items)} von {len(items)}, {n} Aktien nachgeladen")
    return items
