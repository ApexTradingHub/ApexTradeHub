"""Schliesst ALLE Positionen im eToro-DEMO-Konto (Neustart). Bedient sie selbst, keine Automatik.

  python3 etoro_demo_reset.py              zeigt nur, was geschlossen wuerde
  python3 etoro_demo_reset.py --verkaufen  schliesst wirklich (US-Boerse muss offen sein: 15:30-22:00)
"""
import sys
import time

import apex_etoro_mirror as M


def main():
    sell = "--verkaufen" in sys.argv
    c = M.make_client()
    if c is None:
        sys.exit("Keine eToro-Schluessel gefunden")
    cp = c.get_balance()["clientPortfolio"]
    pos = cp.get("positions", [])
    if any(p.get("mirrorID") for p in pos) or cp.get("mirrors"):
        sys.exit("Abbruch: Copy-Trading im Konto gefunden, bitte zuerst in der App pruefen")
    meta = c.get_instruments_meta([p["instrumentID"] for p in pos]) if pos else {}
    names = {m.get("instrumentID"): m.get("symbolFull") for m in meta.get("instrumentDisplayDatas", [])}
    print(f"Demo-Konto: {len(pos)} Positionen, ${sum(p['amount'] for p in pos):.2f} Einsatz")
    if sell:
        from apex_trader import market_is_open_now
        if not market_is_open_now():
            sys.exit("US-Boerse ist zu. Bitte waehrend der Handelszeit erneut starten (15:30-22:00).")
    for p in pos:
        n = names.get(p["instrumentID"]) or p["instrumentID"]
        if not sell:
            print(f"  {n}: wuerde geschlossen (${p['amount']:.2f})")
            continue
        try:
            c.close_position(p["positionID"], instrument_id=p["instrumentID"])
            print(f"  {n}: Verkauf gesendet")
        except Exception as e:
            print(f"  {n}: FEHLER {e}")
    if sell and pos:
        for _ in range(6):
            time.sleep(5)
            left = len(c.get_balance()["clientPortfolio"].get("positions", []))
            if not left:
                break
        print("Fertig, Konto ist leer." if not left else f"Noch {left} offen - in ein paar Minuten ohne --verkaufen pruefen.")


if __name__ == "__main__":
    main()
