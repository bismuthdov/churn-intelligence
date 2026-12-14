"""Exercise Streamlit callbacks with in-memory files and a real app session."""
from io import BytesIO
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from inference import DEMO, ROOT


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertHealthy()

    def assertHealthy(self):
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertHealthy()

    def visit(self, page):
        self.app.radio[0].set_value(page).run()
        self.assertHealthy()

    def test_navigation_and_demo(self):
        self.visit("Customer Explanations")
        self.assertTrue(self.app.info)
        self.click("Go to Upload & Predict")
        self.click("Load demonstration data")
        self.click("Run Prediction")
        scores = self.app.session_state["scores"]
        self.assertEqual(len(scores), 7043)
        self.assertEqual(self.app.session_state["dataset"].corrected_records, 11)
        self.assertTrue(self.app.session_state["dataset"].excluded.empty)
        self.assertTrue(any("11 valid records automatically corrected" in item.value
                            for item in self.app.info))
        self.app.text_input[0].set_value("1069-XAIEM").run()
        self.assertEqual(len(self.app.dataframe[-1].value), 1)
        self.click("Explore individual predictions")
        self.app.selectbox[0].set_value("6701-YVNQG").run()
        self.assertHealthy()
        self.assertEqual(len(self.app.dataframe[-1].value), 19)
        self.assertTrue(self.app.get("plotly_chart"))
        for page in ["Power BI Dashboards", "About the Project", "Home", "Upload & Predict"]:
            self.visit(page)
            pd.testing.assert_frame_equal(self.app.session_state["scores"], scores)
        self.click("Load demonstration data")
        self.assertNotIn("scores", self.app.session_state)
        self.click("Clear session data")
        self.assertNotIn("dataset", self.app.session_state)

    def test_replacement_and_removal(self):
        self.click("Start an analysis")
        sample = pd.read_csv(DEMO, nrows=4)
        self.app.file_uploader[0].upload("input.csv", sample.to_csv(index=False).encode(), "text/csv").run()
        self.click("Run Prediction")
        self.assertEqual(len(self.app.session_state["scores"]), 4)
        self.visit("Home")
        self.visit("Upload & Predict")
        self.assertEqual(len(self.app.session_state["scores"]), 4)
        buf = BytesIO()
        sample.head(2).to_excel(buf, index=False)
        self.app.file_uploader[0].upload("new.xlsx", buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet").run()
        self.assertHealthy()
        self.assertNotIn("scores", self.app.session_state)
        self.click("Run Prediction")
        self.assertEqual(len(self.app.session_state["scores"]), 2)
        self.app.file_uploader[0].clear().run()
        self.assertNotIn("scores", self.app.session_state)
        self.assertNotIn("dataset", self.app.session_state)

    def test_invalid_replacement(self):
        self.visit("Upload & Predict")
        self.click("Load demonstration data")
        self.click("Run Prediction")
        self.app.file_uploader[0].upload("bad.csv", b"tenure\n1", "text/csv").run()
        self.assertTrue(self.app.error)
        self.assertNotIn("scores", self.app.session_state)
        self.assertNotIn("dataset", self.app.session_state)
        self.visit("Customer Explanations")
        self.assertTrue(self.app.info)


if __name__ == "__main__":
    unittest.main()
