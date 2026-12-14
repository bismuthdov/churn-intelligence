"""Regression checks against the public dataset and historical project exports."""
from io import BytesIO
import unittest

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from explanations import build_explainer, explain, feature_groups
from inference import (BANDS, DEMO, ROOT, classify, load_metadata, load_model,
                       positive_index, predict)
from reports import report_bytes
from retention import recommend
from validation import InputError, read_table, validate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = load_metadata()
        cls.threshold = cls.meta["decision_threshold"]
        cls.model = load_model(cls.meta)
        cls.pre = cls.model.named_steps["preprocessing"]
        cls.required = cls.meta["required_features"]
        cls.raw = read_table(DEMO.name, DEMO.read_bytes())
        cls.data = validate(cls.raw, cls.required, cls.pre)
        cls.x = cls.data.features
        cls.scores = predict(cls.model, cls.x, cls.threshold)
        cls.explainer = build_explainer(cls.model)

    def check_rows(self, frame):
        return validate(frame, self.required, self.pre)

    def test_model_and_metadata(self):
        self.assertEqual(self.required, list(self.model.feature_names_in_))
        self.assertEqual(self.threshold, 0.25000000000000006)
        forest = self.model.named_steps["classifier"]
        self.assertEqual((forest.n_estimators, forest.max_depth, forest.min_samples_leaf), (100, 12, 10))
        self.assertEqual(positive_index(forest.classes_), 1)
        self.assertEqual(positive_index(np.array([1, 0])), 0)
        with self.assertRaises(ValueError):
            positive_index(np.array([0, 2]))

    def test_csv_and_excel(self):
        sample = self.raw.head(3).copy()
        sample.loc[0, "customerID"] = " 0012 "
        sample.loc[0, "Contract"] = " Month-to-month "
        sample["extra"] = 5
        buf = BytesIO()
        sample.to_excel(buf, index=False, engine="openpyxl")
        for name, content in [("a.XLSX", buf.getvalue()), ("a.csv", sample.to_csv(index=False).encode())]:
            with self.subTest(name=name):
                data = self.check_rows(read_table(name, content))
                self.assertEqual(data.features.shape, (3, 19))
                self.assertEqual(data.features.index[0], "0012")
                self.assertEqual(data.extras, ["Churn", "extra"])
                self.assertEqual(data.features.columns.tolist(), self.required)

    def test_bad_files(self):
        for name, content in [("a.csv", b""), ("a.csv", b"gender,tenure"),
                              ("a.csv", b"tenure, tenure \n1,2"), ("a.xlsx", b"bad"),
                              ("a.joblib", b"invalid"), ("a.pkl", b"invalid"),
                              ("a.csv", b"a,b\n1,2,3")]:
            with self.subTest(name=name), self.assertRaises(InputError):
                read_table(name, content)
        buf = BytesIO()
        pd.DataFrame([[0, 1]], columns=["a", "a"]).to_excel(buf, index=False)
        with self.assertRaisesRegex(InputError, "Duplicate"):
            read_table("a.xlsx", buf.getvalue())

    def test_schema_and_empty(self):
        with self.assertRaisesRegex(InputError, "gender"):
            self.check_rows(self.raw.head(2).drop(columns="gender"))
        with self.assertRaises(InputError):
            self.check_rows(self.raw.iloc[:0])

    def test_row_errors(self):
        for feature, value in [("tenure", "1.1"), ("tenure", "-1"), ("SeniorCitizen", "2"),
                               ("MonthlyCharges", "inf"), ("TotalCharges", "-3"),
                               ("MonthlyCharges", "oops"), ("TotalCharges", "NaN"),
                               ("Contract", "weekly"), ("Partner", "  "), ("customerID", "")]:
            with self.subTest(feature=feature, value=value):
                rows = self.raw.head(3).copy()
                rows.loc[1, feature] = value
                data = self.check_rows(rows)
                self.assertEqual(data.excluded.Record.tolist(), [2])
                self.assertIn(feature, data.excluded.Reason.iloc[0])
                self.assertEqual(data.features.index.tolist(), rows.customerID.iloc[[0, 2]].tolist())

    def test_identifiers(self):
        frame = self.raw.head(3).copy()
        frame.loc[2, "customerID"] = " " + frame.customerID.iloc[0]
        self.assertEqual(self.check_rows(frame).excluded.Record.tolist(), [1, 3])
        frame.loc[1, "tenure"] = ""
        self.assertEqual(self.check_rows(frame.drop(columns="customerID")).features.index.tolist(),
                         ["Row-1", "Row-3"])

    def test_zero_tenure_blank_charges(self):
        cases = [
            ("0", "", True, True),
            ("0", "  ", True, True),
            ("0", None, True, True),
            ("0", np.nan, True, True),
            ("0", "NaN", False, False),
            ("0", "inf", False, False),
            ("0", "oops", False, False),
            ("0", "-1", False, False),
            ("1", "", False, False),
            ("", "", False, False),
            ("oops", "", False, False),
            ("0", "10.5", True, False),
        ]
        for tenure, charges, valid, corrected in cases:
            with self.subTest(tenure=tenure, charges=charges):
                frame = self.raw.head(1).copy()
                frame.loc[0, "tenure"] = tenure
                frame.loc[0, "TotalCharges"] = charges
                data = self.check_rows(frame)
                self.assertEqual(len(data.features), int(valid))
                self.assertEqual(len(data.excluded), int(not valid))
                self.assertEqual(data.corrected_records, int(corrected))
                if corrected:
                    self.assertEqual(data.features.TotalCharges.iloc[0], 0.0)
                elif valid:
                    self.assertEqual(data.features.TotalCharges.iloc[0], 10.5)
                else:
                    self.assertIn("TotalCharges", data.excluded.Reason.iloc[0])

        # A repair must not turn a record with other invalid fields into a
        # valid record or count it among the corrected, scoreable records.
        frame = self.raw.head(1).copy()
        frame.loc[0, ["tenure", "TotalCharges", "Contract"]] = ["0", "", "weekly"]
        data = self.check_rows(frame)
        self.assertTrue(data.features.empty)
        self.assertEqual(data.corrected_records, 0)
        self.assertIn("Contract", data.excluded.Reason.iloc[0])

    def test_full_dataset_alignment_and_probabilities(self):
        self.assertEqual(self.x.shape, (7043, 19))
        self.assertEqual(self.scores.shape, (7043, 3))
        self.assertTrue(self.scores.ChurnProbability.is_monotonic_decreasing)
        blank = self.raw.TotalCharges.str.strip().eq("")
        self.assertEqual(int(blank.sum()), 11)
        self.assertTrue(pd.to_numeric(self.raw.loc[blank, "tenure"]).eq(0).all())
        self.assertEqual(self.data.corrected_records, 11)
        self.assertTrue(self.data.excluded.empty)
        self.assertTrue(self.x.loc[self.raw.customerID[blank], "TotalCharges"].eq(0).all())
        reference = self.raw.set_index("customerID")[self.required].copy()
        reference["TotalCharges"] = reference["TotalCharges"].str.strip().replace("", "0")
        for col in ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]:
            reference[col] = reference[col].astype(float)
        self.assertEqual(self.x.index.tolist(), reference.index.tolist())
        np.testing.assert_allclose(self.scores.loc[reference.index].ChurnProbability,
                                   self.model.predict_proba(reference)[:, 1], rtol=0, atol=1e-12)

    def test_historical_export(self):
        saved = pd.read_csv(ROOT / "power_bi_data/customer_predictions.csv", index_col="customerID")
        self.assertEqual(len(saved), 1409)
        self.assertTrue(saved.index.is_unique)
        self.assertTrue(saved.index.isin(self.scores.index).all())
        np.testing.assert_allclose(self.scores.loc[saved.index].ChurnProbability,
                                   saved.ChurnProbability, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(self.scores.loc[saved.index].Classification.eq("Flagged"),
                                      saved.PredictedChurn)

    def test_threshold_and_bands(self):
        result = classify(np.array([.25, self.threshold, .50, .75]), self.threshold)
        self.assertEqual(result.RiskBand.tolist(), BANDS)
        self.assertEqual(result.Classification.tolist(), ["Below Threshold"] + ["Flagged"] * 3)
        np.testing.assert_array_equal(self.scores.Classification.eq("Flagged"),
                                      self.scores.ChurnProbability >= self.threshold)

    def test_shap_and_known_customers(self):
        groups = feature_groups(self.pre)
        self.assertEqual(len(groups), 45)
        self.assertEqual(set(groups), set(self.required))
        for customer, expected in [("1069-XAIEM", .8905), ("6701-YVNQG", .0008)]:
            profile = self.x.loc[[customer]]
            score = self.scores.at[customer, "ChurnProbability"]
            self.assertAlmostEqual(score, expected, delta=.00005)
            explanation = explain(self.model, self.explainer, profile, score)
            self.assertAlmostEqual(explanation.base, .265085, places=6)
            self.assertAlmostEqual(explanation.base + explanation.contributions.sum(), score, places=7)
            raw = self.explainer.shap_values(self.pre.transform(profile))[0, :, 1]
            names = self.pre.get_feature_names_out()
            for field in self.required:
                mask = [name.split("__")[1].split("_")[0] == field for name in names]
                self.assertAlmostEqual(explanation.contributions[field], raw[mask].sum(), places=10)
            with self.assertRaises(ValueError):
                explain(self.model, self.explainer, profile, score + .01)

    def test_retention_rules(self):
        profile = pd.Series({"tenure": 6, "Contract": "Two year", "TechSupport": "No"})
        effects = pd.Series({"tenure": .1, "gender": .2, "Contract": .1, "TechSupport": -.01})
        self.assertEqual([name for name, _ in recommend(profile, effects)], ["tenure"])

    def test_exports(self):
        sample = self.scores.head(10).reset_index()
        csv = pd.read_csv(BytesIO(report_bytes(sample)))
        excel = pd.read_excel(BytesIO(report_bytes(sample, excel=True)))
        for exported in [csv, excel]:
            pd.testing.assert_frame_equal(exported, sample)
        sample.loc[0, "customerID"] = "=1+1"
        book = load_workbook(BytesIO(report_bytes(sample, True)))
        self.assertEqual(book.active["A2"].data_type, "s")
        self.assertIn(b"'=1+1", report_bytes(sample))


if __name__ == "__main__":
    unittest.main()
