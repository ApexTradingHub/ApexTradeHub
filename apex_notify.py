"""
Meldungen in den privaten SORA-Chat: unsere Kaeufe, Verkaeufe, Wochenbilanz, Stoerungen.
Der Apex-Chat (mit Freunden) bekommt NUR Signale und Beobachtungsliste, s. apex_scan2.build_public().

Token und Chat stehen in ~/.sora_env auf der VM. Auf GitHub gibt es die Datei nicht, dort ist send() wirkungslos.
"""
import html
import json
import urllib.parse
import urllib.request
from pathlib import Path

ENV_FILE = Path.home() / ".sora_env"


def _creds():
    if not ENV_FILE.exists():
        return None
    kv = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip().strip("'\"")
    t, c = kv.get("SORA_TELEGRAM_TOKEN"), kv.get("SORA_TELEGRAM_CHAT_ID")
    return (t, c) if t and c else None


def send(text):
    """True nur bei bestaetigtem Versand. Wirft nie und gibt nie Token oder URL aus."""
    cr = _creds()
    if not cr:
        return False
    data = urllib.parse.urlencode({"chat_id": cr[1], "text": text, "parse_mode": "HTML",
                                   "disable_web_page_preview": "true"}).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{cr[0]}/sendMessage", data=data, timeout=15) as r:
            return bool(json.loads(r.read()).get("ok"))
    except Exception as e:
        print("Telegram (SORA) FEHLER:", type(e).__name__, getattr(e, "code", ""))
        return False


def usd(x, sign=False):
    """1234.5 -> '1.234,50 $'"""
    s = f"{abs(x):,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return ("-" if x < 0 else "+" if sign else "") + s + " $"


def pct(x):
    return f"{x:+.1f} %".replace(".", ",")


def report_trades(state, sender=send):
    """Meldet jeden Kauf, Verkauf und geplatzten Kauf genau einmal. Bei Sendefehler versucht es der naechste Lauf erneut."""
    lines, marks = [], []
    for p in state.get("open", []):
        if p.get("source") == "scan2" and p.get("etoro_open_rate") and not p.get("tg_open"):
            lines.append(f"🟢 <b>Gekauft: {html.escape(p['ticker'])}</b>\n{usd(p['size_usd'])} zu {usd(p['entry_actual'])} je Aktie\n"
                         f"Verkauf nach 20 Handelstagen, Notbremse bei {usd(p['stop'])}")
            marks.append((p, "tg_open"))
    for p in state.get("closed", []):
        if p.get("source") == "scan2" and p.get("etoro_close_rate") and not p.get("tg_close"):
            icon = "✅" if p["pnl_usd"] > 0 else "🔴"
            lines.append(f"{icon} <b>Verkauft: {html.escape(p['ticker'])}</b>\n{usd(p['pnl_usd'], True)} ({pct(p['pnl_pct'])})\n"
                         f"{usd(p['entry_actual'])} → {usd(p['exit_price'])} · {reason_de(p.get('exit_reason'))}")
            marks.append((p, "tg_close"))
    for p in state.get("expired", []):
        if p.get("source") == "scan2" and not p.get("tg_expired"):
            lines.append(f"⚠️ <b>Nicht gekauft: {html.escape(p['ticker'])}</b>\n{html.escape(p.get('expired_reason', 'unbekannt'))}")
            marks.append((p, "tg_expired"))
    if not lines:
        return
    s = state.get("stats", {})
    lines.append(f"Konto: {usd(s.get('equity', 0))} · frei {usd(state.get('cash', 0))} · {len(state.get('open', []))}/20 Aktien")
    if sender("<b>eToro-Demo</b>\n\n" + "\n\n".join(lines)):
        for p, k in marks:
            p[k] = True


def reason_de(r):
    r = str(r or "")
    return "20 Handelstage vorbei" if "Time" in r else "Notbremse -20 %" if "Notbremse" in r else r or "geschlossen"


def report_week(state, now_ny, ledger="", sender=send):
    """Freitags nach US-Boersenschluss, einmal je Woche."""
    week = now_ny.strftime("%G-W%V")
    if now_ny.weekday() != 4 or now_ny.hour < 16 or state.get("tg_week") == week or not state.get("capital_initial"):
        return
    s, cap = state.get("stats", {}), state["capital_initial"]
    eq = s.get("equity", 0)
    txt = [f"<b>Wochenbilanz eToro-Demo</b>\n\nKonto: {usd(eq)}", f"Seit Start: {usd(eq - cap, True)} ({pct((eq / cap - 1) * 100)})",
           f"Trades: {s.get('total_trades', 0)} abgeschlossen, {s.get('wins', 0)} im Plus"]
    if state.get("open"):
        txt.append("\n<b>Offen</b>\n" + "\n".join(f"{html.escape(p['ticker'])} {pct(p.get('pnl_pct', 0))} · Tag {len(p.get('sessions', []))}/20"
                                                for p in sorted(state["open"], key=lambda p: -p.get("pnl_pct", 0))))
    if ledger:
        txt.append(f"\nAlle Scanner-Signale, auch nicht gekaufte:\n{html.escape(ledger)}")
    if sender("\n".join(txt)):
        state["tg_week"] = week


def warn_once(state, key, day, text, sender=send):
    """Stoerung hoechstens einmal je Tag und Art melden."""
    seen = state.setdefault("tg_warn", {})
    if seen.get(key) != day and sender("⚠️ " + html.escape(text)):
        seen[key] = day
