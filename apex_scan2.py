"""
ApexScan 2 - Quartalszahlen-Scanner mit Beobachtungsphase (PAPIER-TEST).

Regel (vor dem Test festgelegt, 2013-2026 geprueft, siehe SCANNER_V2.md):
  Tag 0   Quartalszahlen. EPS-Ueberraschung >= 0.20 % des Kurses UND die Aktie schlaegt den
          SPY am ersten Handelstag nach der Meldung um >= 2 Prozentpunkte -> Beobachtungsliste.
  Tag 3   Schluss immer noch >= Schluss von Tag 0 -> Kaufsignal, sonst gestrichen.
  Tag 4   Kauf zur Eroeffnung. Verkauf zum Schluss des 20. Handelstags, Notbremse -20 %.
  Hoechstens 20 Positionen gleichzeitig, Rang = Hoehe der Ueberraschung.

Jeder Lauf verarbeitet alle seit dem letzten Lauf FERTIGEN Handelstage. Ein ausgefallener,
verspaeteter oder doppelter GitHub-Lauf aendert das Ergebnis deshalb nicht.
"""
import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay

DIR = Path(__file__).parent
UNIVERSE_FILE = DIR / "sp900_tickers.txt"
STATE_FILE = DIR / "apex_scan2_state.json"
MESSAGE_FILE = DIR / "apex_scan2_message.json"    # Oracle -> GitHub, dort geht sie an Telegram
NY = ZoneInfo("America/New_York")

MIN_SURPRISE = 0.20      # (EPS - Schaetzung) in % des Kurses vor der Meldung
MIN_REACTION = 2.0       # Prozentpunkte besser als SPY am Reaktionstag
MIN_VOL_RATIO = 1.3      # nur Vorfilter gegen unnoetige Abfragen (behaelt 95 % der Faelle)
WATCH_DAYS = 3
HOLD_DAYS = 20
STOP_PCT = 20.0
MAX_OPEN = 20
MAX_CATCHUP = 15         # so viele verpasste Handelstage werden nachgeholt


# ---------------------------------------------------------------- Daten
def load_universe():
    lines = UNIVERSE_FILE.read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def drop_unfinished(df, now=None):
    """Laufende US-Sitzung abschneiden: nur fertige Tageskerzen zaehlen."""
    now = now or datetime.now(NY)
    if len(df) and df.index[-1].date() == now.date() and now.hour * 60 + now.minute < 16 * 60 + 20:
        return df.iloc[:-1]
    return df


def load_prices(tickers, period="6mo"):
    """-> dict mit Open/High/Low/Close/Volume als Tabellen (Tag x Aktie)."""
    import yfinance as yf
    parts = []
    todo = ["SPY"] + [t for t in tickers if t != "SPY"]
    for i in range(0, len(todo), 100):
        d = yf.download(todo[i:i + 100], period=period, auto_adjust=True, progress=False, threads=True)
        if d is not None and not d.empty:
            parts.append(d)
    if not parts:
        raise RuntimeError("Keine Kursdaten von Yahoo erhalten")
    d = pd.concat(parts, axis=1)
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = drop_unfinished(d.sort_index())
    d = d[d["Close"]["SPY"].notna()]          # nur echte US-Handelstage
    return {k: d[k] for k in ("Open", "High", "Low", "Close", "Volume")}


def fetch_reports(ticker, limit=8):
    """Letzte Quartalsmeldungen: Liste (Zeit New York, Schaetzung, Ergebnis). None = Abruf gescheitert."""
    import yfinance as yf
    for attempt in range(3):
        try:
            d = yf.Ticker(ticker).get_earnings_dates(limit=limit)
            if d is not None and not d.empty:
                return [(ts.tz_convert(NY).tz_localize(None), r["EPS Estimate"], r["Reported EPS"])
                        for ts, r in d.iterrows()]
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None


# ---------------------------------------------------------------- Regeln
def reaction_candidates(px, k):
    """Aktien, die an Tag k den SPY um MIN_REACTION schlagen, bei erhoehtem Umsatz. {ticker: Reaktion}"""
    c, v = px["Close"], px["Volume"]
    rel = (c.iloc[k] / c.iloc[k - 1] - 1) * 100
    rel = rel - rel["SPY"]
    vr = v.iloc[k] / v.iloc[k - 20:k].mean()
    ok = (rel >= MIN_REACTION) & (vr >= MIN_VOL_RATIO)
    return {t: float(rel[t]) for t in rel.index[ok] if t != "SPY"}


def surprise_for_day(reports, days, k, prev_close):
    """EPS-Ueberraschung in % des Kurses fuer die Meldung, deren erster Handelstag Tag k ist.
    -> Zahl | "offen" (Meldung bekannt, Ergebnis noch nicht eingetragen) | None (keine Meldung)."""
    for ts, est, eps in reports:
        side = "right" if ts.hour >= 15 else "left"      # nach Boersenschluss -> naechster Tag
        if days.searchsorted(ts.normalize(), side=side) != k:
            continue
        if pd.isna(eps) or pd.isna(est):
            return "offen"
        return float((eps - est) / prev_close * 100)
    return None


def position_status(px, pos, k):
    """Ergebnis einer Position bis Tag k, immer aus den aktuellen (split-bereinigten) Kursen."""
    days = px["Close"].index
    e = days.get_loc(pd.Timestamp(pos["entry_date"]))
    t = pos["ticker"]
    o, l, c, spy = px["Open"][t], px["Low"][t], px["Close"][t].ffill(), px["Close"]["SPY"]
    entry = float(o.iloc[e])
    if not np.isfinite(entry):
        return None
    stop = entry * (1 - STOP_PCT / 100)
    last = min(k, e + HOLD_DAYS - 1)
    reason, x, price = None, last, float(c.iloc[last])
    for i in range(e, last + 1):
        if np.isfinite(l.iloc[i]) and l.iloc[i] <= stop:
            reason, x, price = "Notbremse", i, float(min(stop, o.iloc[i]))
            break
    if reason is None and last == e + HOLD_DAYS - 1:
        reason = "Zeit"
    spy_ret = float(spy.iloc[x] / px["Open"]["SPY"].iloc[e] - 1) * 100
    return {"entry": round(entry, 2), "price": round(price, 2), "ret": round((price / entry - 1) * 100, 2),
            "spy": round(spy_ret, 2), "day": x - e + 1, "exit_date": str(days[x].date()), "reason": reason}


def new_state():
    return {"last_bar": None, "watch": [], "open": [], "closed": []}


def step(state, px, k, get_reports, health):
    """Verarbeitet genau einen fertigen Handelstag k. Gibt die Ereignisse des Tages zurueck."""
    days, c = px["Close"].index, px["Close"]
    today = str(days[k].date())
    ev = {"date": today, "signals": [], "exits": [], "added": [], "dropped": []}

    # 1. Gestern gemeldete Signale: Kauf zur heutigen Eroeffnung
    for p in list(state["open"]):
        if p["entry_date"] is None:
            if np.isfinite(px["Open"][p["ticker"]].iloc[k]):
                p["entry_date"] = today
            else:
                state["open"].remove(p)               # vom Handel ausgesetzt o.ae.
    # 2. Verkaeufe
    for p in list(state["open"]):
        s = position_status(px, p, k)
        if s is None:
            continue
        p.update(s)
        if s["reason"]:
            state["open"].remove(p)
            state["closed"].append(p)
            ev["exits"].append(p)
    # 3. Neue Reaktionen auf Zahlen
    held = {p["ticker"] for p in state["open"]} | {w["ticker"] for w in state["watch"]}
    for t, rel in reaction_candidates(px, k).items():
        if t not in held:
            state["watch"].append({"ticker": t, "day0": today, "reaction": round(rel, 2), "close0": round(float(c[t].iloc[k]), 2),
                                   "surprise": None, "status": "offen"})
    # 4. Zahlen nachschlagen (offene Eintraege werden bis Tag 3 erneut versucht)
    for w in list(state["watch"]):
        if w["status"] != "offen":
            continue
        k0 = days.get_loc(pd.Timestamp(w["day0"]))
        rep = get_reports(w["ticker"])
        health["fetches"] += 1
        if rep is None:
            health["failed"] += 1
            continue
        s = surprise_for_day(rep, days, k0, float(c[w["ticker"]].iloc[k0 - 1]))
        if s == "offen":
            continue
        if s is None or s < MIN_SURPRISE:
            state["watch"].remove(w)
        else:
            w.update(surprise=round(s, 3), status="beobachtet")
            ev["added"].append(w)
    # 5. Tag 3: bestaetigt oder gestrichen
    ready = []
    for w in list(state["watch"]):
        k0 = days.get_loc(pd.Timestamp(w["day0"]))
        if k - k0 < WATCH_DAYS:
            continue
        state["watch"].remove(w)
        now, then = c[w["ticker"]].iloc[k], c[w["ticker"]].iloc[k0]
        if w["status"] == "beobachtet":
            (ready if now >= then else ev["dropped"]).append(w)
    for w in sorted(ready, key=lambda w: -w["surprise"]):
        if len(state["open"]) >= MAX_OPEN:
            break
        p = {"ticker": w["ticker"], "signal_date": today, "day0": w["day0"], "surprise": w["surprise"],
             "reaction": w["reaction"], "signal_close": round(float(c[w["ticker"]].iloc[k]), 2), "entry_date": None}
        state["open"].append(p)
        ev["signals"].append(p)
    state["last_bar"] = today
    return ev


# ---------------------------------------------------------------- Meldung
class NyseCalendar(AbstractHolidayCalendar):
    """Regulaere NYSE-Feiertage. Nur fuer Datumsangaben in der Meldung, gerechnet wird mit echten Kursen."""
    rules = [Holiday("Neujahr", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
             Holiday("Independence", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


NYSE_DAY = CustomBusinessDay(calendar=NyseCalendar())      # einmal bauen, das dauert


def trading_day(iso, n):
    """n-ter Handelstag nach iso."""
    return str((pd.Timestamp(iso) + n * NYSE_DAY).date())


def de(iso):
    return f"{iso[8:10]}.{iso[5:7]}."


def summary(closed):
    if not closed:
        return "Bilanz: noch kein abgeschlossener Trade"
    r = np.array([p["ret"] for p in closed])
    d = r - np.array([p["spy"] for p in closed])
    return (f"Bilanz: {len(r)} Trades, {100 * (r > 0).mean():.0f} % im Plus, Ø {r.mean():+.2f} %, "
            f"gegen SPY {d.mean():+.2f} %")


def company_news(ticker, since):
    """-> (Firmenname, [(Titel, Quelle, Link)]). Nur Schlagzeilen, die wirklich von der Aktie handeln."""
    import yfinance as yf
    try:
        r = yf.Search(ticker, max_results=5, news_count=20)
        name = next((q.get("longname") or q.get("shortname") for q in r.quotes if q.get("symbol") == ticker), "") or ""
        word = re.sub(r"[^\w&-].*", "", name)              # erstes Wort: "Darden Restaurants, Inc." -> Darden
        own = re.compile(rf"\({re.escape(ticker)}\)" + (rf"|\b{re.escape(word)}\b" if len(word) > 2 else ""), re.I)
        t0 = pd.Timestamp(since).timestamp() - 86400
        hits = [n for n in r.news if (n.get("relatedTickers") or [None])[0] == ticker and own.search(n.get("title", ""))
                and n.get("providerPublishTime", 0) >= t0 and str(n.get("link", "")).startswith("https://")]
        topic = re.compile(r"earnings|results|quarter|Q[1-4]|guidance|outlook|beat|raise|upgrade|forecast", re.I)
        hits.sort(key=lambda n: (not topic.search(n["title"]), -n["providerPublishTime"]))
        return name, [(n["title"], n.get("publisher", ""), n["link"]) for n in hits]
    except Exception as e:
        print(f"News {ticker}: {type(e).__name__}")
        return "", []


def build_public(events, state, macro="", late=False, news=company_news):
    """Meldung fuer den Apex-Chat, in dem auch Freunde mitlesen: nur Kaufsignale, Beobachtungsliste, News.
    Eigene Kaeufe, Verkaeufe, Kontostand und Stoerungen gehen in den privaten SORA-Chat (apex_notify.py).
    Leer-String = nichts Neues."""
    sig = events[-1]["signals"] if events else []
    old = [p for e in events[:-1] for p in e["signals"]]                    # aus nachgeholten Tagen
    watched = [w for w in state["watch"] if w["status"] == "beobachtet"]
    fresh = {w["ticker"] for e in events for w in e["added"]}
    new, rest = [w for w in watched if w["ticker"] in fresh], [w for w in watched if w["ticker"] not in fresh]
    gone = [w for e in events for w in e["dropped"]]
    if not (sig or old or new or gone):
        return ""
    info = {x["ticker"]: news(x["ticker"], x["day0"]) for x in sig + new}
    esc = lambda x: html.escape(str(x), quote=True)
    num = lambda x, n=1, sign="+": f"{x:{sign}.{n}f}".replace(".", ",")

    def title(x):
        name = info[x["ticker"]][0]
        return f"<b>{esc(x['ticker'])}</b>" + (f" · {esc(name)}" if name else "")

    def render(n_sig, n_new):
        def heads(x, n):
            return [f'📰 <a href="{esc(u)}">{esc(t)}</a> ({esc(src)})' for t, src, u in info[x["ticker"]][1][:n]]
        out = [f"📡 <b>ApexScan</b> · Börsenschluss {de(state['last_bar'])}"] + ([macro] if macro else [])
        if sig:
            out.append("\n🟢 <b>Kaufsignal zur nächsten Eröffnung</b>" + (" (Eröffnung schon vorbei!)" if late else ""))
            for p in sig:
                out += [f"\n{title(p)} · ${p['signal_close']:.2f}",
                        f"Quartalszahlen vom {de(p['day0'])} klar besser als erwartet. Danach {num(p['reaction'])} % gegenüber dem S&P 500, seit 3 Tagen gehalten.",
                        f"Ausstieg nach {HOLD_DAYS} Handelstagen, Stopp etwa ${p['signal_close'] * (1 - STOP_PCT / 100):.2f} (-{STOP_PCT:.0f} %)"] + heads(p, n_sig)
        if old:
            out.append("\nVerspätet erkannt, Einstieg schon vorbei: " + ", ".join(esc(p["ticker"]) for p in old))
        if new:
            out.append("\n👀 <b>Neu auf der Beobachtungsliste</b>")
            for w in new:
                c0 = w.get("close0")
                plan = [f"Schließt sie am {de(trading_day(w['day0'], WATCH_DAYS))} mindestens bei ${c0:.2f}, "
                        f"kommt am {de(trading_day(w['day0'], WATCH_DAYS + 1))} das Kaufsignal."] if c0 else []
                out += [f"\n{title(w)}" + (f" · ${c0:.2f}" if c0 else ""), f"Quartalszahlen vom {de(w['day0'])} klar besser als erwartet, {num(w['reaction'])} % gegenüber dem S&P 500"] + plan + heads(w, n_new)
        if rest:
            out.append("\nWeiter beobachtet: " + ", ".join(f"{esc(w['ticker'])} (seit {de(w['day0'])})" for w in rest))
        if gone:
            out.append("\nGestrichen, Kurs nicht gehalten: " + ", ".join(esc(w["ticker"]) for w in gone))
        out.append("\n<i>Testbetrieb mit Spielgeld, keine Anlageempfehlung.</i>")
        return "\n".join(out)

    for n in ((2, 1), (1, 1), (1, 0), (0, 0)):               # Telegram nimmt hoechstens 4096 Zeichen
        text = render(*n)
        if len(text) <= 4000:
            return text
    short = [x["ticker"] for x in sig], [w["ticker"] for w in watched]
    return (f"📡 <b>ApexScan</b> · Börsenschluss {de(state['last_bar'])}\n\n🟢 Kaufsignale: {', '.join(short[0]) or 'keine'}\n"
            f"👀 Beobachtet: {', '.join(short[1]) or 'keine'}\n\n<i>Testbetrieb mit Spielgeld, keine Anlageempfehlung.</i>")


def send_telegram(text):
    import requests
    token, chat = os.environ.get("TELEGRAM_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not (token and chat):
        return False
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=20,
                      data={"chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"})
    print("Telegram:", "gesendet" if r.ok else f"FEHLER {r.status_code}")     # nie URL/Token loggen
    return r.ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="nichts speichern, nichts senden")
    ap.add_argument("--send-message", action="store_true", help="nur die hinterlegte Meldung verschicken")
    a = ap.parse_args(argv)
    if a.send_message:
        if not send_telegram(json.loads(MESSAGE_FILE.read_text(encoding="utf-8"))["text"]):
            sys.exit("Meldung nicht verschickt")
        return
    state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else new_state()
    px = load_prices(load_universe())
    days = px["Close"].index
    cover = px["Close"].iloc[-1].notna().mean()
    print(f"Kurse bis {days[-1].date()}, {px['Close'].shape[1]} Aktien, Abdeckung {cover:.0%}")
    if cover < 0.8:
        sys.exit("Abbruch: zu viele Kurse fehlen, Tag wird beim naechsten Lauf nachgeholt")
    # Erststart: nur die Beobachtungsphase zurueckrechnen, keine alten Signale erfinden
    start = days.searchsorted(pd.Timestamp(state["last_bar"]), side="right") if state["last_bar"] else len(days) - WATCH_DAYS
    if len(days) - start > MAX_CATCHUP:
        sys.exit(f"Abbruch: {len(days) - start} Handelstage Luecke - Status bitte pruefen")
    if start >= len(days):
        print("Kein neuer fertiger Handelstag - nichts zu tun.")
        return
    cache, health = {}, {"fetches": 0, "failed": 0}

    def reports(t):
        if t not in cache:
            cache[t] = fetch_reports(t)
        return cache[t]

    events = [step(state, px, k, reports, health) for k in range(start, len(days))]
    print(f"Tage verarbeitet: {[e['date'] for e in events]}, Abfragen {health}")
    try:
        from apex_macro import macro_telegram_line
        macro = macro_telegram_line()
    except Exception:
        macro = ""
    now = datetime.now(NY)
    late = now.date() > days[-1].date() and now.weekday() < 5 and now.hour * 60 + now.minute >= 570
    text = build_public(events, state, macro, late)
    print(text or "Keine Meldung noetig.")
    if a.dry_run:
        return
    if health["fetches"] >= 5 and health["failed"] > health["fetches"] / 2:
        import apex_notify                                   # nur auf der VM wirksam
        apex_notify.send(f"⚠️ Scanner: Quartalszahlen-Abruf gestört ({health['failed']} von {health['fetches']}), Signale können fehlen.")
    STATE_FILE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    if text and not send_telegram(text):
        MESSAGE_FILE.write_text(json.dumps({"bar": state["last_bar"], "text": text}, indent=1, ensure_ascii=False),
                                encoding="utf-8")
        print("Meldung hinterlegt:", MESSAGE_FILE.name)


if __name__ == "__main__":
    main()
