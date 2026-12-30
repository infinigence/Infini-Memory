import unittest
from datetime import date

from memvenus.timeresolve import describe, model_span, overlap, resolve

MON = date(2023, 5, 8)   # a Monday
SUN = date(2023, 5, 14)  # a Sunday


def r(expr, ref=MON, future=False):
    sp = resolve(expr, ref, future=future)
    return None if sp is None else (sp.start, sp.end)


class ResolveTest(unittest.TestCase):
    def test_days(self):
        self.assertEqual(r("yesterday"), ("2023-05-07", "2023-05-07"))
        self.assertEqual(r("last night"), ("2023-05-07", "2023-05-07"))
        self.assertEqual(r("today"), ("2023-05-08", "2023-05-08"))
        self.assertEqual(r("the day before yesterday"), ("2023-05-06", "2023-05-06"))
        self.assertEqual(r("a few days ago"), ("2023-05-03", "2023-05-06"))
        self.assertEqual(r("3 days ago"), ("2023-05-05", "2023-05-05"))
        self.assertEqual(r("tomorrow", future=True), ("2023-05-09", "2023-05-09"))

    def test_weekdays(self):
        self.assertEqual(r("last Friday"), ("2023-05-05", "2023-05-05"))
        self.assertEqual(r("on Friday"), ("2023-05-05", "2023-05-05"))
        self.assertEqual(r("on Friday", future=True), ("2023-05-12", "2023-05-12"))
        self.assertEqual(r("last Monday"), ("2023-05-01", "2023-05-01"))
        self.assertIsNone(r("every Friday"))

    def test_weeks_and_weekends(self):
        self.assertEqual(r("last weekend"), ("2023-05-06", "2023-05-07"))
        self.assertEqual(r("last weekend", ref=SUN), ("2023-05-06", "2023-05-07"))
        self.assertEqual(r("this weekend", future=True), ("2023-05-13", "2023-05-14"))
        self.assertEqual(r("last week"), ("2023-05-01", "2023-05-07"))
        self.assertEqual(r("next week", future=True), ("2023-05-15", "2023-05-21"))
        self.assertEqual(r("two weeks ago"), ("2023-04-21", "2023-04-27"))

    def test_months_years_seasons(self):
        self.assertEqual(r("last month"), ("2023-04-01", "2023-04-30"))
        self.assertEqual(r("two months ago"), ("2023-03-01", "2023-03-31"))
        self.assertEqual(r("last year"), ("2022-01-01", "2022-12-31"))
        self.assertEqual(r("last summer"), ("2022-06-01", "2022-08-31"))
        self.assertEqual(r("in March"), ("2023-03-01", "2023-03-31"))
        self.assertEqual(r("in June"), ("2022-06-01", "2022-06-30"))
        self.assertEqual(r("in June", future=True), ("2023-06-01", "2023-06-30"))

    def test_absolute(self):
        self.assertEqual(r("7 May 2023"), ("2023-05-07", "2023-05-07"))
        self.assertEqual(r("May 7th, 2023"), ("2023-05-07", "2023-05-07"))
        self.assertEqual(r("May 2023"), ("2023-05-01", "2023-05-31"))
        self.assertEqual(r("back in 2019"), ("2019-01-01", "2019-12-31"))

    def test_unresolved(self):
        for e in ("last season", "a while ago", "as a kid", "", "when I was young"):
            self.assertIsNone(r(e), e)

    def test_overlap_and_describe(self):
        a = {"start": "2023-11-13", "end": "2023-11-16", "precision": "week"}
        b = {"start": "2022-10-01", "end": "2023-04-30", "precision": "model"}
        c = {"start": None, "end": "2023-04-20", "precision": "before"}
        d = {"start": "2023-10-01", "end": "2023-10-07", "precision": "week"}
        self.assertFalse(overlap(a, b))
        self.assertFalse(overlap(c, d))
        self.assertIsNone(overlap(c, {"start": None, "end": "2023-10-08", "precision": "before"}))
        self.assertTrue(overlap(a, {"start": "2023-11-16", "end": "2023-11-16", "precision": "day"}))
        self.assertEqual(describe(c), "before 2023-04-20")
        self.assertEqual(describe(None), "time unknown")
        self.assertEqual(model_span("2023-05-09", None).end, "2023-05-09")


if __name__ == "__main__":
    unittest.main()
