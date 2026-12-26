"""Tests fuer den Demo-Spiegel mit einem nachgebauten Konto. Aufruf: python -m unittest test_apex_etoro_mirror"""
import unittest
from datetime import datetime, timedelta, timezone

import apex_etoro_mirror as M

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
        return {"clientPortfolio": {"positions": self.pos, "ordersForOpen": []}}

    def resolve_ticker(self, t):
        return {"AAA": 1, "BBB": 2}.get(t)

    def open_position(self, iid, usd, side, stop_loss=None, take_profit=None):
        self._c("kauf", iid, usd, stop_loss, take_profit)
        oid = 900 + len(self.calls)
        self.pos.append({"orderID": oid, "positionID": oid + 5000, "instrumentID": iid, "openRate": 100.1,
                         "units": .5, "openDateTime": iso(NOW)})
        return {"orderId": oid}

    def close_position(self, pid, instrument_id=None):
        self._c("verkauf", pid)
        x = next(p for p in self.pos if p["positionID"] == pid)
        self.pos.remove(x)
        self.hist.append({"orderId": x["orderID"], "positionId": pid, "openRate": 100.1, "closeRate": 110.0, "netProfit": 4.9})

    def get_history(self, min_date=None):
        return self.hist


def trade(t="AAA", **k):
    return {"ticker": t, "source": "scan2", "setup": "EARNINGS", "size_usd": 50.0, "stop": 80.0, "opened_at": iso(NOW), **k}


class Spiegel(unittest.TestCase):
    def setUp(self):
        self.k, self.ev = Konto(), []

    def sync(self, state, offen=True):
        M.sync(state, offen, lambda m: None, self.ev.append, client=self.k)

    def names(self, n):
        return [c for c in self.k.calls if c[0] == n]

    def test_ganzer_ablauf(self):
        p = trade()
        s = {"open": [p], "closed": []}
        for _ in range(3):
            self.sync(s)
        self.assertEqual(self.names("kauf"), [("kauf", 1, 50.0, 80.0, None)])      # genau einmal, ohne Kursziel
        self.assertEqual((p["etoro_status"], p["etoro_open_rate"]), ("offen", 100.1))
        s = {"open": [], "closed": [{**p, "closed_at": iso(NOW), "exit_price": 110.0, "exit_reason": "Time Exit"}]}
        for _ in range(3):
            self.sync(s)
        self.assertEqual(len(self.names("verkauf")), 1)
        self.assertEqual((s["closed"][0]["etoro_net_profit"], s["closed"][0]["etoro_status"]), (4.9, "geschlossen"))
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
        for _ in range(6):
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

    def test_nur_demo(self):
        self.assertEqual(M.ENV, "demo")


if __name__ == "__main__":
    unittest.main()
