"""Tests fuer den Demo-Spiegel mit einem nachgebauten Konto. Aufruf: python -m unittest test_apex_etoro_mirror"""
import unittest
from datetime import datetime, timedelta, timezone

import apex_etoro_mirror as M
import apex_notify as N
import apex_trader as T

NOW = datetime.now(timezone.utc)
iso = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")


class Konto:
    """Verhaelt sich wie das Demo-Konto: Kauf -> Position, Verkauf -> Historie."""
    def __init__(self):
        self.pos, self.hist, self.calls, self.fail = [], [], [], set()

    def _c(self, n, *a):
        self.calls.append((n, *a))
        if n in self.fail:
            raise RuntimeError(n)

    def get_balance(self):
        self._c("balance")
        return {"clientPortfolio": {"credit": 95_000.0, "positions": self.pos, "ordersForOpen": []}}

    def resolve_ticker(self, t):
        return {"AAA": 1, "BBB": 2}.get(t)

    def open_position(self, iid, usd, side, stop_loss=None, take_profit=None):
        self._c("kauf", iid, usd, stop_loss, take_profit)
        oid = 900 + len(self.calls)
        self.pos.append({"orderID": oid, "positionID": oid + 5000, "instrumentID": iid, "openRate": 100.1,
                         "units": 50, "amount": 5_005.0, "openDateTime": iso(NOW)})
        return {"orderId": oid}

    def close_position(self, pid, instrument_id=None):
        self._c("verkauf", pid)
        x = next(p for p in self.pos if p["positionID"] == pid)
        self.pos.remove(x)
        self.hist.append({"orderId": x["orderID"], "positionId": pid, "openRate": 100.1, "closeRate": 110.0, "netProfit": 490.0})

    def get_history(self, min_date=None):
        return self.hist


def trade(t="AAA", **k):
    return {"ticker": t, "source": "scan2", "setup": "EARNINGS", "size_usd": 5_000.0, "stop": 80.0, "entry_actual": 100.0, "current_price": 100.0, "id": "S2" + t, "opened_at": iso(NOW), **k}


class Spiegel(unittest.TestCase):
    def setUp(self):
        self.k, self.ev = Konto(), []
        M.FILL_WAIT = 0

    def sync(self, state, offen=True):
        M.sync(state, offen, lambda m: None, self.ev.append, client=self.k)

    def names(self, n):
        return [c for c in self.k.calls if c[0] == n]

    def test_ganzer_ablauf(self):
        p = trade()
        s = {"open": [p], "closed": []}
        for _ in range(3):
            self.sync(s)
        self.assertEqual(self.names("kauf"), [("kauf", 1, 5_000.0, 80.0, None)])      # genau einmal, ohne Kursziel
        self.assertEqual((p["etoro_status"], p["etoro_open_rate"]), ("offen", 100.1))
        s = {"open": [], "closed": [{**p, "closed_at": iso(NOW), "exit_price": 110.0, "exit_reason": "Time Exit"}]}
        for _ in range(3):
            self.sync(s)
        self.assertEqual(len(self.names("verkauf")), 1)
        self.assertEqual((s["closed"][0]["etoro_net_profit"], s["closed"][0]["etoro_status"]), (490.0, "geschlossen"))
        self.assertEqual([e["event"] for e in self.ev], ["open", "close", "close_from_history"])

    def test_fremde_positionen_bleiben_unberuehrt(self):
        self.k.pos = [{"orderID": 1, "positionID": 2, "instrumentID": 1, "openDateTime": "2026-08-07T15:00:00Z"}]
        self.sync({"open": [trade(), trade("CCC", source="intraday_momentum")], "closed": []})
        self.assertEqual((len(self.names("kauf")), len(self.names("verkauf"))), (1, 0))

    def test_kauf_nach_abbruch_nicht_doppelt(self):
        self.k.pos = [{"orderID": 77, "positionID": 78, "instrumentID": 1, "openRate": 100.0, "openDateTime": iso(NOW)}]
        p = trade()
        self.sync({"open": [p], "closed": []})
        self.assertEqual((p["etoro_order_id"], self.names("kauf")), (77, []))

    def test_boerse_zu_oder_alter_trade_kein_kauf(self):
        self.sync({"open": [trade()], "closed": []}, offen=False)
        self.sync({"open": [trade(opened_at=iso(NOW - timedelta(days=2)))], "closed": []})
        self.assertEqual(self.k.calls, [])

    def test_fehler_stoppen_den_trader_nie(self):
        p = trade()
        self.k.fail = {"kauf"}
        for _ in range(9):
            self.sync({"open": [p], "closed": []})
        self.assertEqual(len(self.names("kauf")), M.MAX_TRIES)
        self.k.fail = {"balance"}
        self.sync({"open": [trade()], "closed": []})

    def test_verkauf_wird_wiederholt(self):
        p = trade()
        self.sync({"open": [p], "closed": []})
        s = {"open": [], "closed": [{**p, "closed_at": iso(NOW)}]}
        self.k.fail = {"verkauf"}
        self.sync(s)
        self.k.fail = set()
        self.sync(s)
        self.sync(s)
        self.assertEqual(s["closed"][0]["etoro_status"], "geschlossen")

    def test_kontostand_kommt_aus_dem_demo_konto(self):
        self.k.pos = [{"orderID": 1, "positionID": 2, "instrumentID": 9, "amount": 1_300.0, "openDateTime": "2026-08-07T15:00:00Z"}]
        s = T.init_state()
        self.assertTrue(M.refresh_account(s, lambda m: None, client=self.k))
        self.assertEqual((s["cash"], s["capital_initial"]), (95_000.0, 96_300.0))
        T.recompute_stats(s)
        self.assertEqual(s["stats"]["equity"], 96_300.0)
        s["open"], s["capital_initial"] = [trade()], 1.0           # ab dem ersten Trade steht das Startkapital fest
        M.refresh_account(s, lambda m: None, client=self.k)
        self.assertEqual(s["capital_initial"], 1.0)
        self.k.fail = {"balance"}
        self.assertFalse(M.refresh_account(s, lambda m: None, client=self.k))

    def test_echter_kaufkurs_und_meldungen_genau_einmal(self):
        s, out = {**T.init_state(), "open": [trade()]}, []
        ok = lambda t: out.append(t) or True
        self.sync(s)                                               # Kauf und Kaufkurs im selben Lauf
        self.assertEqual((s["open"][0]["entry_actual"], s["open"][0]["size_usd"]), (100.1, 5_005.0))
        N.report_trades(s, sender=lambda t: False)                 # Telegram weg: naechster Lauf holt es nach
        N.report_trades(s, sender=ok)
        N.report_trades(s, sender=ok)
        self.assertEqual(len(out), 1)
        self.assertIn("Gekauft: AAA", out[0])
        T.close_position(s, s["open"].pop(), 109.0, "Time Exit")
        self.sync(s)
        N.report_trades(s, sender=ok)
        self.assertEqual(len(out), 1)                              # erst melden, wenn das echte Ergebnis da ist
        self.sync(s)
        N.report_trades(s, sender=ok)
        self.assertIn("+490,00 $", out[1])

    def test_stop_bei_etoro_und_abgelehnter_kauf(self):
        s = {**T.init_state(), "open": [trade()]}
        self.sync(s)
        x = self.k.pos.pop()
        self.k.hist.append({"orderId": x["orderID"], "positionId": x["positionID"], "openRate": 100.1, "closeRate": 79.5, "netProfit": -1_030.0})
        self.sync(s)
        T.settle_demo(s)
        self.assertEqual((s["open"], s["closed"][0]["exit_reason"], s["closed"][0]["pnl_usd"]), ([], "Stop Loss (Notbremse)", -1_030.0))
        s = {**T.init_state(), "open": [trade("CCC")]}             # bei eToro nicht handelbar
        self.sync(s)
        T.settle_demo(s)
        self.assertEqual((s["open"], s["expired"][0]["expired_reason"]), ([], "eToro: nicht handelbar"))

    def test_wochenbilanz_nur_freitag_nach_schluss(self):
        s, out = {**T.init_state(), "capital_initial": 100_000.0}, []
        s["stats"]["equity"] = 101_234.5
        for d, h in ((7, 17), (8, 12), (8, 16), (8, 17)):          # Do, Fr mittags, Fr 16 Uhr, Fr 17 Uhr
            N.report_week(s, datetime(2027, 1, d, h, 5), sender=lambda t: out.append(t) or True)
        self.assertEqual(len(out), 1)
        self.assertIn("+1.234,50 $ (+1,2 %)", out[0])

    def test_nur_demo(self):
        self.assertEqual(M.ENV, "demo")


if __name__ == "__main__":
    unittest.main()
