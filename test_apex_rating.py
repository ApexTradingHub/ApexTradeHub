import unittest
from datetime import date
from unittest import mock

import pandas as pd

import apex_rating as R

TS = pd.Timestamp

GUT = [[f"2024-{i:02d}-01", 0.5, 6.0 if i % 2 else 1.0] for i in range(1, 13)]
LAHM = [[f"2024-{i:02d}-01", 0.02, 0.5] for i in range(1, 13)]


class Einschaetzung(unittest.TestCase):
    def test_gute_vorgeschichte_hoeher_als_lahme(self):
        g, l = R.rate(GUT), R.rate(LAHM)
        self.assertGreaterEqual(g["p"], R.HIGH)
        self.assertLess(l["p"], R.LOW)
        self.assertEqual((g["n"], g["beat"], g["hit"]), (12, 12, 6))
        self.assertIsNone(R.rate(GUT[:3]))

    def test_gleiche_tage_und_reaktion_wie_im_scanner(self):
        d = pd.bdate_range("2026-01-05", periods=6)
        c = pd.DataFrame({"AAA": [100, 100, 110, 110, 110, 121.0], "SPY": [100, 100, 101, 101, 101, 101.0]}, index=d)
        rep = [(TS(2026, 1, 6, 16), 1.0, 1.5), (TS(2026, 1, 12, 7), 1.0, 1.0), (TS(2027, 1, 1, 7), 1.0, float("nan"))]
        self.assertEqual(R.events_from(rep, c, "AAA"), [["2026-01-07", 0.5, 9.0], ["2026-01-12", 0.0, 10.0]])

    def test_nachladen_nur_wenn_ein_quartal_fehlt(self):
        t, h = date(2027, 1, 5), lambda d, **k: {"e": [[d, 0, 0]], **k}
        self.assertFalse(R.stale(h("2026-10-20"), "2027-01-20", t))
        self.assertTrue(R.stale(h("2026-07-20"), "2027-01-20", t))
        self.assertFalse(R.stale(h("2026-07-20", tried="2027-01-02"), "2027-01-20", t))
        self.assertTrue(R.stale(None, "2027-01-20", t))

    def test_bremst_yahoo_wird_abgebrochen(self):
        items = [{"t": f"T{i}", "date": "2027-01-20"} for i in range(60)]
        px = {"Close": pd.DataFrame({x["t"]: [1.0] for x in items})}
        with mock.patch.object(R, "load_prices", lambda t, period: px), mock.patch.object(R, "fetch_reports", return_value=None) as f:
            self.assertEqual(R.refresh({}, items, date(2027, 1, 5)), 0)
            self.assertEqual(f.call_count, 3)


if __name__ == "__main__":
    unittest.main()
