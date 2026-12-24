import unittest
import pandas as pd
from market_basket import COLUMNS, SAMPLE, find_rules


class RuleTests(unittest.TestCase):
    def test_known_metrics(self):
        rules = find_rules(SAMPLE)
        row = rules[(rules.antecedents == "Cereal") & (rules.consequents == "Eggs")].iloc[0]
        self.assertAlmostEqual(row.support, 1 / 5)
        self.assertAlmostEqual(row.confidence, 1.0)
        self.assertAlmostEqual(row.lift, 5 / 3)

    def test_repeated_items_count_once(self):
        doubled = pd.concat([SAMPLE, SAMPLE.iloc[:2]], ignore_index=True)
        pd.testing.assert_frame_equal(find_rules(SAMPLE), find_rules(doubled))

    def test_minimum_thresholds(self):
        for field, args in [("confidence", {"min_confidence": 0.9}),
                            ("lift", {"min_lift": 1.6}),
                            ("support", {"min_support": 0.3})]:
            rules = find_rules(SAMPLE, min_confidence=0, min_lift=0)
            filtered = find_rules(SAMPLE, **{"min_confidence": 0, "min_lift": 0, **args})
            self.assertGreater(len(filtered), 0)
            self.assertLess(len(filtered), len(rules))
            self.assertTrue(filtered[field].ge(next(iter(args.values()))).all())

    def test_no_pairs(self):
        for table in (SAMPLE.head(0), SAMPLE.head(1)):
            result = find_rules(table)
            self.assertTrue(result.empty)
            self.assertEqual(list(result.columns), COLUMNS)

    def test_whitespace_and_duplicate_lines_do_not_inflate_support(self):
        duplicate = pd.DataFrame({"TransactionID": [" 1 "], "Item": [" Milk "]})
        padded = pd.concat([SAMPLE, duplicate], ignore_index=True)
        pd.testing.assert_frame_equal(find_rules(padded), find_rules(SAMPLE))

    def test_unreachable_lift_keeps_output_schema(self):
        result = find_rules(SAMPLE, min_lift=100)
        self.assertTrue(result.empty)
        self.assertEqual(result.columns.tolist(), COLUMNS)

    def test_bad_input(self):
        for table in (SAMPLE.drop(columns="Item"), SAMPLE.assign(Item="  "),
                      SAMPLE.assign(TransactionID=None)):
            with self.assertRaises(ValueError):
                find_rules(table)
        with self.assertRaises(ValueError):
            find_rules(SAMPLE, min_support=0)


if __name__ == "__main__":
    unittest.main()
