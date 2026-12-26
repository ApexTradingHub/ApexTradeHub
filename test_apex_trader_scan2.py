"""Tests fuer den ApexScan-2-Zweig im Trader, ohne Netz und ohne echte Dateien.
Aufruf: python -m unittest test_apex_trader_scan2"""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import apex_trader as T

NY = ZoneInfo("America/New_York")


def sig(t, surprise=0.5, day="2026-12-24", entry=None):
    return {"ticker": t, "signal_date": day, "surprise": surprise, "reaction": 3.0, "entry_date": entry}


class Scan2(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 28, 9, 35, tzinfo=NY)      # Montag nach Weihnachten
        self.px = {}
        self.file = Path(tempfile.mkdtemp()) / "s.json"
        for p in (mock.patch.object(T, "SCAN2_FILE", self.file), mock.patch.object(T, "TRADING_MODE", "paper"),
                  mock.patch.object(T, "_ny_now", lambda: self.now), mock.patch.object(T, "_sector_for", lambda t: "X"),
                  mock.patch.object(T, "batch_prices", lambda ts: {t: self.px.get(t, 100.0) for t in ts}),
                  mock.patch.object(T, "get_today_hl", lambda ts: ({}, {})),
                  mock.patch.object(T, "get_today_high", lambda ts: {}), mock.patch.object(T, "log", lambda m: None)):
            p.start()
            self.addCleanup(p.stop)
        self.state = T.init_state()
        self.state["cash"] = 100_000.0
        T.recompute_stats(self.state)

    def write(self, *sigs, last="2026-12-24"):
        self.file.write_text(json.dumps({"last_bar": last, "open": list(sigs)}))

    def test_kauf_ueber_feiertag_und_kein_doppelkauf(self):
        self.write(sig("AAA", .3), sig("BBB", .9), sig("OLD", day="2026-12-01", entry="2026-12-02"))
        ev = T.open_scan2_positions(self.state)
        self.assertEqual([e["ticker"] for e in ev], ["BBB", "AAA"])
        p = self.state["open"][0]
        self.assertEqual((p["stop"], p["source"], p["setup"], self.state["cash"]), (80.0, "scan2", "EARNINGS", 90_000.0))
        self.assertEqual(T.open_scan2_positions(self.state), [])
        self.state["closed"] = self.state["open"]
        self.state["open"] = []
        self.assertEqual(T.fresh_scan2_signals(self.state), [])

    def test_alte_signale_verfallen(self):
        self.write(sig("AAA", day="2026-12-18"), last="2026-12-18")
        self.assertEqual(T.fresh_scan2_signals(self.state), [])
        self.write(sig("AAA", day="2026-12-23"))                  # nicht vom letzten Scan-Tag
        self.assertEqual(T.fresh_scan2_signals(self.state), [])
        self.file.unlink()
        self.assertEqual(T.fresh_scan2_signals(self.state), [])

    def test_ohne_kurs_oder_platz_kein_kauf(self):
        self.write(sig("AAA"))
        self.px["AAA"] = None
        self.assertEqual(T.open_scan2_positions(self.state), [])
        self.px["AAA"] = 100.0
        self.state["cash"], self.state["other_value"] = 1_000.0, 99_000.0     # Konto gross, aber Geld gebunden
        self.assertEqual(T.open_scan2_positions(self.state), [])
        self.assertIn("freies Geld", self.state["expired"][0]["expired_reason"])
        self.assertEqual(T.open_scan2_positions(self.state), [])
        self.assertEqual(len(self.state["expired"]), 1)            # nur einmal vermerkt, also nur eine Meldung

    def test_hoechstens_20_aktien_zu_je_5_prozent(self):
        self.write(*[sig(f"S{i:02d}", surprise=1 - i / 100) for i in range(22)])
        T.open_scan2_positions(self.state)
        self.assertEqual(len(self.state["open"]), 20)
        self.assertEqual({p["size_usd"] for p in self.state["open"][:19]}, {5_000.0})
        self.assertGreaterEqual(self.state["cash"], 0)
        self.assertEqual([p["ticker"] for p in self.state["expired"]], ["S20", "S21"])

    def hold(self, days, hour=15, minute=50, price=100.0, start=0):
        import pandas as pd
        ev = []
        for d in pd.bdate_range("2026-12-28", periods=days + start)[start:]:
            for h, m in ((9, 40), (hour, minute)):
                self.now = datetime(d.year, d.month, d.day, h, m, tzinfo=NY)
                self.px["AAA"] = price
                ev += T.update_open_positions(self.state, market_open=True)
        return ev

    def test_verkauf_am_20_handelstag(self):
        self.write(sig("AAA"))
        T.open_scan2_positions(self.state)
        self.assertEqual(self.hold(19, price=112.0), [])           # kein Ziel, kein Trailing, keine Stagnation
        self.assertEqual(self.state["open"][0]["stop"], 80.0)
        ev = self.hold(1, price=112.0, start=19)
        self.assertEqual([(e["reason"], round(e["pnl_pct"], 6)) for e in ev], [("Time Exit", 12.0)])
        self.assertAlmostEqual(self.state["cash"], 100_000 + 5_000 * .12)
        self.assertEqual(self.state["open"], [])

    def test_verpasster_schluss_wird_nachgeholt(self):
        self.write(sig("AAA"))
        T.open_scan2_positions(self.state)
        self.hold(20, hour=12)
        self.assertEqual(len(self.state["open"]), 1)
        self.assertEqual(self.hold(1, hour=12, start=20)[0]["reason"], "Time Exit")

    def test_boerse_zu_zaehlt_nicht(self):
        self.write(sig("AAA"))
        T.open_scan2_positions(self.state)
        T.update_open_positions(self.state, market_open=False)
        self.assertEqual(self.state["open"][0]["sessions"], [])

    def test_notbremse_mit_luecke(self):
        self.write(sig("AAA"))
        T.open_scan2_positions(self.state)
        ev = self.hold(1, price=70.0)
        self.assertEqual((ev[0]["reason"], ev[0]["exit_price"]), ("Stop Loss (Notbremse)", 70.0))

    def test_alte_ausbrueche_werden_nicht_mehr_gekauft(self):
        s = {"ticker": "ZZZ", "setup": "BREAKOUT", "date": T.today_date().isoformat(), "score": 100, "rr": 3,
             "upside_pct": 12, "buy_above": 10, "stop": 9, "target": 12, "cat_gap_pct": 5}
        self.assertEqual(T.select_new_signals(self.state, [s]), [])
        with mock.patch.object(T, "LEGACY_SCANNER_ENABLED", True):
            self.assertEqual(len(T.select_new_signals(self.state, [s])), 1)   # Rueckweg funktioniert

    def test_intraday_schluss_nach_new_yorker_zeit(self):
        from datetime import timezone
        for month, utc_hour in ((1, 20), (7, 19)):                # Winter 20:45 UTC, Sommer 19:45 UTC
            def at(h, m):
                self.now = datetime(2026, month, 14, h, m, tzinfo=timezone.utc).astimezone(NY)
            at(utc_hour, 14); self.assertFalse(T._is_intraday_entry_cutoff())
            at(utc_hour, 15); self.assertTrue(T._is_intraday_entry_cutoff())
            at(utc_hour, 44); self.assertFalse(T._is_intraday_eod())
            at(utc_hour, 45); self.assertTrue(T._is_intraday_eod())

    def test_intraday_position_wird_erst_zum_ny_schluss_beendet(self):
        def fresh():
            s = T.init_state()
            T.open_position(s, {"id": "X", "ticker": "AAA", "setup": "INTRADAY", "source": "intraday_momentum",
                                "signal_date": "2026-12-28", "stop_initial": 97.0, "target": 105.0}, 100.0)
            return s
        self.px["AAA"] = 99.0
        with mock.patch.object(T, "_eod_shadow_features", lambda t, c: {}):
            for (h, m), n in (((14, 45), 0), ((15, 45), 1)):       # 14:45 NY = bisheriger Winter-Schluss
                self.now = datetime(2026, 12, 28, h, m, tzinfo=NY)
                ev = T.update_open_positions(fresh(), market_open=True)
                self.assertEqual(sum(e["event"] == "close" for e in ev), n)


if __name__ == "__main__":
    unittest.main()
