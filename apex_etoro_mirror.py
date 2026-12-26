"""
Fuehrt die ApexScan-2-Trades im eToro-DEMO-Konto aus. Seit 26.12.2026 ist das Demo-Konto die Buchhaltung:
Kontostand, Kaufkurs, Stueckzahl und Ergebnis kommen von eToro, apex_positions.json bildet sie ab.
Unabhaengige Kontrolle bleibt die eigene Bilanz des Scanners in apex_scan2_state.json.
Ist eToro nicht erreichbar, wird nicht gekauft; offene Positionen behalten ihren Stop bei eToro.

- Nur Demo: die Umgebung ist fest verdrahtet und kommt NICHT aus einer Variable.
- Fasst nur Positionen an, deren Order-Nummer wir selbst gespeichert haben.
- Kein Kursziel, nur die Notbremse als Stop.
Schluessel: ~/.apex_etoro_env, sonst ~/.sora_env (gleiches Demo-Konto; Sora ist seit 08.10.2026 aus).
"""
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ENABLED = True
ENV = "demo"
KEY_FILES = [Path.home() / ".apex_etoro_env", Path.home() / ".sora_env"]
MAX_TRIES = 6            # Kaufversuche am Eroeffnungstag (alle 5 Minuten)
FILL_WAIT = 4            # Sekunden bis zur Abfrage des Kaufkurses
HISTORY_DAYS = 14        # so lange wird nach dem echten Schlusskurs gesucht


def load_keys():
    """-> (api_key, user_key) oder None. Werte werden nie ausgegeben."""
    for f in KEY_FILES:
        if not f.exists():
            continue
        kv = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ").strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip().strip("'\"")
        if kv.get("ETORO_API_KEY") and kv.get("ETORO_USER_KEY"):
            return kv["ETORO_API_KEY"], kv["ETORO_USER_KEY"]
    return None


def make_client(dry_run=False):
    keys = load_keys()
    if not keys:
        return None
    from etoro_client import EToroClient
    c = EToroClient(api_key=keys[0], user_key=keys[1], env=ENV, dry_run=dry_run)
    if c.env != "demo":
        raise RuntimeError("Spiegel darf nur auf das Demo-Konto")
    return c


def _day(iso):
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return datetime(2000, 1, 1, tzinfo=timezone.utc)


def refresh_account(state, log, client=None):
    """Uebernimmt den Kontostand aus dem Demo-Konto. -> True, wenn er aktuell ist (Voraussetzung fuer Kaeufe).
    Bis zum ersten Trade wird auch das Startkapital nachgezogen, danach steht es fest."""
    if not ENABLED:
        return False
    try:
        c = client or make_client()
        if c is None:
            log("  [Demo] keine eToro-Schluessel gefunden")
            return False
        cp = c.get_balance()["clientPortfolio"]
        ours = {int(p["etoro_order_id"]) for b in ("open", "closed") for p in state.get(b, []) if p.get("etoro_order_id")}
        cash = float(cp["credit"])
        other = sum(float(x.get("amount") or 0) for x in cp.get("positions", []) if int(x.get("orderID") or 0) not in ours)
    except Exception as e:
        log(f"  [Demo] Kontostand nicht lesbar: {e}")
        return False
    state["cash"], state["other_value"] = round(cash, 2), round(other, 2)
    if not any(p.get("source") == "scan2" for b in ("open", "closed") for p in state.get(b, [])):
        state["capital_initial"] = round(cash + other, 2)
    return True


def adopt_fill(p, x):
    """Echter Kaufkurs statt Schaetzung."""
    p["etoro_position_id"], p["etoro_open_rate"] = x.get("positionID"), x.get("openRate")
    p["etoro_units"], p["etoro_status"] = x.get("units"), "offen"
    if x.get("openRate") and p.get("status") != "closed":
        p["entry_actual"], p["shares"] = float(x["openRate"]), float(x.get("units") or p.get("shares") or 0)
        p["size_usd"] = float(x.get("amount") or p["size_usd"])


def adopt_result(p):
    """Echtes Ergebnis statt Schaetzung."""
    p["entry_actual"], p["exit_price"] = float(p["etoro_open_rate"] or p["entry_actual"]), p["etoro_close_rate"]
    p["pnl_usd"], p["pnl_pct"] = p["etoro_net_profit"], (p["exit_price"] / p["entry_actual"] - 1) * 100


def not_bought(p):
    """Grund, warum ein Kauf endgueltig gescheitert ist, sonst None."""
    if p.get("etoro_position_id"):
        return None
    if p.get("etoro_status") in ("nicht handelbar", "von eToro verworfen", "Order ohne Nummer"):
        return f"eToro: {p['etoro_status']}"
    if not p.get("etoro_order_id") and (p.get("etoro_tries", 0) >= MAX_TRIES or
                                        datetime.now(timezone.utc) - _day(p.get("opened_at")) > timedelta(hours=8)):
        return "eToro hat den Kauf nicht angenommen"
    return None


def _open(c, p, held, log, event):
    """Kauft p im Demo-Konto. held = {instrumentID: Position} von heute, gegen Doppelkaeufe nach Abbruch."""
    p["etoro_tries"] = p.get("etoro_tries", 0) + 1
    iid = c.resolve_ticker(p["ticker"])
    if not iid:
        p["etoro_status"] = "nicht handelbar"
        log(f"  [Demo] {p['ticker']} bei eToro nicht gefunden")
        return
    p["etoro_instrument_id"] = iid
    if iid in held:
        p["etoro_order_id"] = held[iid].get("orderID")
        log(f"  [Demo] {p['ticker']} heute schon gekauft, uebernommen")
        return
    r = c.open_position(iid, p["size_usd"], "Buy", stop_loss=p["stop"], take_profit=None)
    oid = r.get("orderId") if isinstance(r, dict) else None
    if not oid:
        p["etoro_status"] = "Order ohne Nummer"
        p["etoro_tries"] = MAX_TRIES           # nicht blind wiederholen, sonst drohen Doppelkaeufe
        log(f"  [Demo] {p['ticker']} Order ohne Nummer: {str(r)[:150]}")
        return
    p["etoro_order_id"], p["etoro_status"] = oid, "gesendet"
    event({"event": "open", "ticker": p["ticker"], "instrument_id": iid, "size_usd": p["size_usd"],
           "stop": p["stop"], "setup": p.get("setup"), "source": "scan2", "order_id": oid})
    log(f"  [Demo] {p['ticker']} KAUF gesendet ${p['size_usd']:.0f}, Order {oid}")


def sync(state, market_open, log, event, client=None):
    """Gleicht einmal pro Lauf ab. Wirft nie; Fehler landen nur im Log."""
    if not ENABLED:
        return
    now = datetime.now(timezone.utc)
    mine = [p for p in state.get("open", []) if p.get("source") == "scan2"]
    to_buy = [p for p in mine if market_open and not p.get("etoro_order_id") and not p.get("etoro_status") == "nicht handelbar"
              and p.get("etoro_tries", 0) < MAX_TRIES and now - _day(p.get("opened_at")) < timedelta(hours=8)]
    running = [p for p in mine if p.get("etoro_order_id") and not p.get("etoro_close_rate")]
    done = [p for p in state.get("closed", []) if p.get("source") == "scan2" and p.get("etoro_order_id")
            and not p.get("etoro_close_rate") and now - _day(p.get("closed_at")) < timedelta(days=HISTORY_DAYS)]
    if not (to_buy or running or done):
        return
    try:
        c = client or make_client()
        if c is None:
            log("  [Demo] keine eToro-Schluessel gefunden, nur eigene Buchfuehrung")
            return
        cp = c.get_balance().get("clientPortfolio", {})
        by_order = {int(x["orderID"]): x for x in cp.get("positions", []) if x.get("orderID")}
        waiting = {int(x["orderID"]) for x in cp.get("ordersForOpen", []) if x.get("orderID")}
    except Exception as e:
        log(f"  [Demo] Konto nicht lesbar: {e}")
        return
    known = {int(p["etoro_order_id"]) for b in ("open", "closed") for p in state.get(b, []) if p.get("etoro_order_id")}
    held = {x.get("instrumentID"): x for o, x in by_order.items()
            if o not in known and _day(x.get("openDateTime")).date() == now.date()}

    for p in to_buy:
        try:
            _open(c, p, held, log, event)
        except Exception as e:
            log(f"  [Demo] {p['ticker']} Kauf fehlgeschlagen ({p.get('etoro_tries')}/{MAX_TRIES}): {e}")
    if to_buy:                                  # Marktorders sind sofort ausgefuehrt: Kaufkurs gleich mitnehmen
        try:
            time.sleep(FILL_WAIT)
            by_order.update({int(x["orderID"]): x for x in c.get_balance()["clientPortfolio"].get("positions", []) if x.get("orderID")})
            running += [p for p in to_buy if p.get("etoro_order_id") in by_order and p not in running]
        except Exception:
            pass                                # dann eben im naechsten Lauf

    missing = []
    for p in running + done:
        x = by_order.get(int(p["etoro_order_id"]))
        if x:
            adopt_fill(p, x)
            if p in done and market_open and now - _day(p.get("etoro_close_sent")) > timedelta(minutes=30):
                try:
                    c.close_position(x["positionID"], instrument_id=x.get("instrumentID"))
                    p["etoro_close_sent"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
                    event({"event": "close", "ticker": p["ticker"], "order_id": p["etoro_order_id"],
                           "exit_price": p.get("exit_price"), "reason": p.get("exit_reason")})
                    log(f"  [Demo] {p['ticker']} VERKAUF gesendet")
                except Exception as e:
                    log(f"  [Demo] {p['ticker']} Verkauf fehlgeschlagen, naechster Lauf versucht es erneut: {e}")
        elif int(p["etoro_order_id"]) not in waiting:
            missing.append(p)
    if not missing:
        return
    try:
        first = min(_day(p.get("opened_at")) for p in missing) - timedelta(days=2)
        h = c.get_history(min_date=first.strftime("%Y-%m-%d"))
        hist = {int(x.get("orderId", 0)): x for x in (h.get("items", []) if isinstance(h, dict) else h)}
    except Exception as e:
        log(f"  [Demo] Historie nicht lesbar: {e}")
        return
    for p in missing:
        x = hist.get(int(p["etoro_order_id"]))
        if x and x.get("closeRate"):
            p["etoro_position_id"], p["etoro_open_rate"] = x.get("positionId"), x.get("openRate")
            p["etoro_close_rate"], p["etoro_net_profit"] = float(x["closeRate"]), float(x.get("netProfit") or 0)
            p["etoro_status"] = "geschlossen"
            if p in done:
                adopt_result(p)
            event({"event": "close_from_history", "ticker": p["ticker"], "order_id": p["etoro_order_id"],
                   "close_rate": p["etoro_close_rate"], "net_profit": p["etoro_net_profit"],
                   "reason": p.get("exit_reason") or "bei eToro geschlossen"})
            log(f"  [Demo] {p['ticker']} geschlossen, netto ${p['etoro_net_profit']:+.2f}")
        elif now - _day(p.get("opened_at")) > timedelta(days=1) and not p.get("etoro_position_id"):
            p["etoro_status"] = "von eToro verworfen"
