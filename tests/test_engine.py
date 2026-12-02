"""Small smoke checks. Run: python -m unittest discover -s tests"""
import unittest
import numpy as np
import pandas as pd
from engine import quality_report, clean_customer_data, iqr_outliers, run_pipeline


class TestEngine(unittest.TestCase):
    @staticmethod
    def sample():
        n = 48
        return pd.DataFrame({
            "ID": list(range(1, n + 1)),
            "Year_Birth": [1970 + i % 35 for i in range(n)],
            "Education": (["Basic", "Graduation", "Master", "PhD", "2n Cycle"] * 10)[:n],
            "Marital_Status": (["Single", "Married", "Together", "Divorced", "Absurd", "YOLO"] * 8)[:n],
            "Income": [float(30_000 + i * 500) for i in range(n)],
            "Dt_Customer": ["04-09-2012"] * n,
            "Response": [0, 1] * (n // 2),
            "Kidhome": [0, 1] * (n // 2),
            "Teenhome": [0] * n,
            "MntWines": [3] * n,
            "NumWebPurchases": [1] * n,
        })

    def test_quality(self):
        self.assertEqual(len(quality_report(self.sample())), 11)

    def test_pipeline_missing_categories(self):
        raw = self.sample()
        raw.loc[0, "Income"] = np.nan
        raw.loc[1, "Marital_Status"] = pd.NA
        raw.loc[2, "Education"] = pd.NA
        for scaling in ("standard", "minmax"):
            result = run_pipeline(raw, scaling)
            self.assertEqual(result["train_matrix"].shape[0] + result["test_matrix"].shape[0], len(raw))
            self.assertTrue(np.isfinite(result["train_matrix"]).all())
            self.assertIn("STEP 6", result["logs"])

    def test_outlier_flags(self):
        flags, _ = iqr_outliers(pd.Series([10, 11, 12, 13, 14, 999]))
        self.assertTrue(flags.iloc[-1])


if __name__ == "__main__":
    unittest.main()
