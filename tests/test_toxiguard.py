import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import weakref

import numpy as np
from streamlit.testing.v1 import AppTest

from s8_runtime import MAX_CHARS, analyze_comment, frozen_registry, new_model_pool
from scenarios.predict_comment import clean_comment, predict_with_models


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "normal": "Thanks for making that change.",
    "insult": "You are an idiot.",
    "obscene": "This is absolute bullshit.",
    "threat": "I will hurt you if you come back.",
    "identity_hate": "People of your religion should be banned from this site.",
    "multi_label": "You're a fucking idiot. I will hurt you.",
}


class FrozenInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry, cls.manifest_hash = frozen_registry(ROOT)

    def test_real_predictions_and_checkpoint_switching(self):
        pool = new_model_pool()
        individual_ref = None
        for name in ("C6", "S5.3-A", "E7", "S5.3-A"):
            config = self.registry[name]
            result = analyze_comment(SAMPLES["normal"], config, ROOT, pool)
            self.assertGreater(result["loading_ms"], 0)
            if name == "C6":
                self.assertIsNone(pool["dl"])
                shared_ml = pool["ml"]
            else:
                self.assertEqual(pool["dl_source"], config["dl"]["model_id"])
                if name == "S5.3-A" and individual_ref is None:
                    individual_ref = weakref.ref(pool["dl"][1])
                elif name == "E7":
                    self.assertIsNone(individual_ref())
                self.assertIs(pool["ml"], shared_ml)
            for sample in SAMPLES.values():
                result = analyze_comment(sample, config, ROOT, pool)
                self.assertEqual(result["loading_ms"], 0)
                self.assertEqual(
                    result["labels"],
                    predict_with_models(sample, (config, None if name == "S5.3-A" else pool["ml"],
                                                 None if name == "C6" else pool["dl"])),
                )
                self.assertEqual(list(result["labels"]), config["labels"])
                for label, value in result["labels"].items():
                    self.assertLessEqual(0, value["probability"])
                    self.assertLessEqual(value["probability"], 1)
                    self.assertEqual(value["prediction"], int(value["probability"] >= result["thresholds"][label]))
        self.assertNotEqual(self.registry["S5.3-A"]["dl"]["model_id"], self.registry["E7"]["dl"]["model_id"])

    def test_input_bounds_html_unicode_and_truncation(self):
        pool = new_model_pool()
        model = self.registry["S5.3-A"]
        for invalid in ("", "  &nbsp; ", "x" * (MAX_CHARS + 1)):
            with self.assertRaises(ValueError):
                analyze_comment(invalid, model, ROOT, pool)
        with self.assertRaises(TypeError):
            analyze_comment(42, model, ROOT, pool)
        self.assertIsNone(pool["dl"])
        markup = "Thanks &amp; welcome — café."
        output = analyze_comment(markup, model, ROOT, pool)
        plain = analyze_comment(clean_comment(markup), model, ROOT, pool)
        self.assertEqual(output["labels"], plain["labels"])
        long = analyze_comment("word " * 180, model, ROOT, pool)
        self.assertGreater(long["token_count"], long["token_limit"])
        self.assertEqual(long["token_limit"], 128)

    def test_missing_and_corrupt_artifacts(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            for mode, directory in (("C6", "ml"), ("S5.3-A", "dl")):
                config = copy.deepcopy(self.registry[mode])
                config[directory]["artifact"] = directory
                pool = new_model_pool()
                with self.assertRaises(FileNotFoundError):
                    analyze_comment("A comment.", config, root, pool)
                (root / directory).mkdir()
                for name in config[directory]["sha256"]:
                    (root / directory / name).write_bytes(b"not a model")
                with self.assertRaisesRegex(ValueError, "Artifact hash differs"):
                    analyze_comment("A comment.", config, root, pool)
                self.assertIsNone(pool[directory])

    def test_concurrent_sessions_receive_their_selected_model(self):
        pool = new_model_pool()
        names = ("S5.3-A", "E7")
        expected = {
            name: analyze_comment(SAMPLES["threat"], self.registry[name], ROOT, pool)["labels"]
            for name in names
        }
        with ThreadPoolExecutor(max_workers=2) as worker:
            requests = {
                name: worker.submit(analyze_comment, SAMPLES["threat"], self.registry[name], ROOT, pool)
                for name in names
            }
            for name in names:
                self.assertEqual(requests[name].result()["labels"], expected[name])
        self.assertIn(pool["dl_source"], {self.registry[name]["dl"]["model_id"] for name in names})


class StreamlitPagesTests(unittest.TestCase):
    def test_analyzer_and_navigation(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="model").value, "S5.3-A")
        self.assertEqual(app.text_area(key="comment").proto.max_chars, MAX_CHARS)

        def button(label):
            return next(item for item in app.button if item.label == label)

        button("Analyze Comment").click().run()
        self.assertIn("empty", app.error[0].value.lower())
        button("Neutral").click().run()
        self.assertTrue(app.text_area(key="comment").value)
        self.assertNotIn("analysis", app.session_state)
        for name in ("S5.3-A", "C6", "E7"):
            app.selectbox(key="model").select(name).run()
            app.text_area(key="comment").input("Thanks for editing the article.")
            button("Analyze Comment").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state["analysis"]["labels"]), 6)
            self.assertTrue(np.isfinite(app.session_state["analysis"]["inference_ms"]))

        app.text_area(key="comment").input("word " * 180)
        button("Analyze Comment").click().run()
        self.assertIn("processed up to 128", app.warning[0].value)
        button("Clear").click().run()
        self.assertEqual(app.text_area(key="comment").value, "")
        self.assertNotIn("analysis", app.session_state)

        app.radio(key="page").set_value("Model Performance").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Model Performance")
        self.assertEqual(len(app.get("vega_lite_chart")), 4)
        app.radio(key="page").set_value("About").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "About ToxiGuard")
        self.assertEqual(len(app.latex), 1)


if __name__ == "__main__":
    unittest.main()
