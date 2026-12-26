"""Tests fuer apex_scan2 ohne Netz. Aufruf: python -m unittest test_apex_scan2"""
import json
import unittest
from datetime import datetime

import numpy as np
import pandas as pd

import apex_scan2 as A

DAYS = pd.bdate_range("2026-01-05", periods=70)
K0 = 30


def prices(**over):
    """AAA steigt an Tag K0 um 5 % und haelt; SPY und BBB flach."""
    c = pd.DataFrame(100.0, index=DAYS, columns=["SPY", "AAA", "BBB"])
    c.iloc[K0:, 1] = 105.0
    v = pd.DataFrame(1e6, index=DAYS, columns=c.columns)
    v.iloc[K0, 1] = 3e6
    px = {"Open": c.copy(), "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": v}
    for k, f in over.items():
        f(px[k])
    return px


def rep(day=K0, hour=7, est=1.0, eps=1.5):
    return lambda t: [(DAYS[day] + pd.Timedelta(hours=hour), est, eps)]


def run(px, reports, a=25, b=60, state=None):
    s, h = state or A.new_state(), {"fetches": 0, "failed": 0}
    return s, [A.step(s, px, k, reports, h) for k in range(a, b)], h


class Regeln(unittest.TestCase):
    def signals(self, evs):
        return [(p["ticker"], p["signal_date"]) for e in evs for p in e["signals"]]

    def test_ablauf(self):
        s, evs, _ = run(prices(), rep())
        self.assertEqual(self.signals(evs), [("AAA", str(DAYS[K0 + 3].date()))])
        p = s["closed"][0]
        self.assertEqual((p["entry_date"], p["exit_date"]), (str(DAYS[K0 + 4].date()), str(DAYS[K0 + 23].date())))
        self.assertEqual((p["reason"], p["day"], p["ret"]), ("Zeit", 20, 0.0))

    def test_nach_boersenschluss_zaehlt_zum_folgetag(self):
        self.assertEqual(len(self.signals(run(prices(), rep(K0 - 1, 16))[1])), 1)
        self.assertEqual(self.signals(run(prices(), rep(K0, 16))[1]), [])

    def test_schwache_zahlen_oder_keine_meldung(self):
        self.assertEqual(self.signals(run(prices(), rep(eps=1.1))[1]), [])
        self.assertEqual(self.signals(run(prices(), rep(day=5))[1]), [])

    def test_nicht_bestaetigt(self):
        px = prices(Close=lambda x: x.iloc.__setitem__((K0 + 3, 1), 104.9))
        s, evs, _ = run(px, rep())
        self.assertEqual(self.signals(evs), [])
        self.assertEqual([w["ticker"] for e in evs for w in e["dropped"]], ["AAA"])

    def test_ergebnis_kommt_spaeter(self):
        calls = []

        def late(t):
            calls.append(1)
            return rep(eps=np.nan if len(calls) < 3 else 1.5)(t)
        self.assertEqual(len(self.signals(run(prices(), late)[1])), 1)

    def test_abruf_tot(self):
        s, evs, h = run(prices(), lambda t: None)
        self.assertEqual((self.signals(evs), s["watch"], h["failed"]), ([], [], h["fetches"]))

    def test_notbremse_mit_kursluecke(self):
        def crash(x):
            x.iloc[K0 + 8:, 1] = 70.0
        px = prices(Close=crash, Low=crash, Open=crash)
        p = run(px, rep())[0]["closed"][0]
        self.assertEqual((p["reason"], p["day"], p["price"]), ("Notbremse", 5, 70.0))

    def test_ausfall_und_neustart_aendern_nichts(self):
        full = run(prices(), rep())[0]
        s = run(prices(), rep(), 25, 32)[0]
        s = run(prices(), rep(), 32, 60, json.loads(json.dumps(s)))[0]
        self.assertEqual(full, s)

    def test_split_waehrend_der_haltedauer(self):
        a = run(prices(), rep(), 25, 40)[0]
        px = {k: (v / [1, 2, 1] if k != "Volume" else v) for k, v in prices().items()}
        self.assertEqual(run(px, rep(), 40, 60, a)[0]["closed"][0]["ret"], 0.0)

    def test_platzgrenze(self):
        old, A.MAX_OPEN = A.MAX_OPEN, 0
        try:
            self.assertEqual(self.signals(run(prices(), rep())[1]), [])
        finally:
            A.MAX_OPEN = old

    def test_laufende_sitzung_wird_abgeschnitten(self):
        df = prices()["Close"]
        d = DAYS[-1]
        self.assertEqual(len(A.drop_unfinished(df, datetime(d.year, d.month, d.day, 11, 0, tzinfo=A.NY))), 69)
        self.assertEqual(len(A.drop_unfinished(df, datetime(d.year, d.month, d.day, 17, 0, tzinfo=A.NY))), 70)

    def test_meldung(self):
        news = lambda t, d: ("Acme & Co", [("A <beats> B", "Zacks", "https://x.y/?a=1&b=2")])
        s, evs, h = run(prices(), rep(), 25, K0 + 4)
        txt = A.build_public(evs, s, news=news)
        for x in ("Kaufsignal", "AAA", "Acme &amp; Co", "A &lt;beats&gt; B", "a=1&amp;b=2"):
            self.assertIn(x, txt)
        self.assertIn("schon vorbei", A.build_public(evs, s, late=True, news=news))
        self.assertEqual(A.build_public([], A.new_state(), news=news), "")

    def test_freunde_sehen_keine_verkaeufe_und_keine_bilanz(self):
        w = lambda t: {"ticker": t, "day0": "2026-01-15", "reaction": 5.0, "surprise": .5, "status": "beobachtet"}
        ex = {"ticker": "XYZ", "ret": 4.0, "spy": 1.0, "reason": "Zeit", "day": 20}
        ev = {"signals": [], "exits": [ex], "added": [], "dropped": []}
        st = {"last_bar": "2026-01-21", "watch": [w("OLD")], "open": [], "closed": [ex]}
        self.assertEqual(A.build_public([ev], st, news=lambda *a: ("", [])), "")      # nur ein Verkauf: Stille
        st["watch"].append(w("NEU"))
        txt = A.build_public([{**ev, "added": [w("NEU")]}], st, news=lambda *a: ("", []))
        self.assertIn("Neu auf der Beobachtungsliste", txt)
        self.assertIn("Weiter beobachtet: OLD", txt)
        for x in ("XYZ", "Bilanz", "Verkauft"):
            self.assertNotIn(x, txt)

    def test_kurs_stichtag_und_kaufdatum_ueber_feiertag(self):
        w = {"ticker": "AAA", "day0": "2026-12-24", "reaction": 5.0, "surprise": .5, "status": "beobachtet", "close0": 105.0}
        txt = A.build_public([{"signals": [], "exits": [], "added": [w], "dropped": []}],
                             {"last_bar": "2026-12-24", "watch": [w]}, news=lambda *a: ("", []))
        self.assertIn("Schließt sie am 30.12. mindestens bei $105.00, kommt am 31.12. das Kaufsignal.", txt)
        self.assertEqual(A.trading_day("2027-01-15", 1), "2027-01-19")          # Martin Luther King Day
        self.assertEqual(A.trading_day("2027-12-31", 1), "2028-01-03")          # Neujahr am Samstag: kein Ersatztag

    def test_watch_merkt_sich_den_kurs(self):
        s = run(prices(), rep(), 25, K0 + 1)[0]
        self.assertGreater(s["watch"][0]["close0"], 0)

    def test_meldung_passt_immer_in_telegram(self):
        ws = [{"ticker": f"T{i:02d}", "day0": "2026-01-15", "reaction": 5.0, "surprise": .5, "status": "beobachtet", "close0": 105.0} for i in range(60)]
        ev = {"signals": [], "exits": [], "added": ws, "dropped": []}
        txt = A.build_public([ev], {"last_bar": "2026-01-21", "watch": ws}, news=lambda *a: ("N" * 60, [("x" * 200, "Q", "https://a.b")] * 3))
        self.assertLessEqual(len(txt), 4000)
        self.assertIn("T59", txt)


if __name__ == "__main__":
    unittest.main()
