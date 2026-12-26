import unittest
from datetime import date

import pandas as pd

import apex_calendar as C


class Kalender(unittest.TestCase):
    def test_filter_sortierung_und_naechster_termin(self):
        nan = float("nan")
        rows = [("BIG", "2027-01-14 13:30", "BMO", 9e11, nan), ("SML", "2027-01-14 21:00", "AMC", 2e9, nan),
                ("SML", "2027-01-20 21:00", "AMC", 2e9, nan), ("NIX", "2027-01-14 13:30", "BMO", 1e12, nan),
                ("OLD", "2027-01-13 13:30", "BMO", 1e9, 1.23), ("FAR", "2027-03-01 13:30", "BMO", 1e9, nan),
                ("UHR", "2027-01-13 03:00", "TNS", nan, nan)]        # 3 Uhr UTC ist in New York noch der 12.
        df = pd.DataFrame([{"Company": t, "Event Start Date": pd.Timestamp(d, tz="UTC"), "Timing": x, "Marketcap": m, "Reported EPS": e}
                           for t, d, x, m, e in rows], index=[r[0] for r in rows])
        out = C.build(df, {"BIG", "SML", "OLD", "FAR", "UHR"}, date(2027, 1, 10), date(2027, 1, 31))
        self.assertEqual([(x["t"], x["date"], x["time"]) for x in out],
                         [("UHR", "2027-01-12", ""), ("BIG", "2027-01-14", "vor"), ("SML", "2027-01-14", "nach")])


if __name__ == "__main__":
    unittest.main()
