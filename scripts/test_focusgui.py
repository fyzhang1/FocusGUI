import json
import unittest

from lmms_eval.tasks.agentcpm_gui.utils import canonical_action_target, evaluate_omni_step


class ActionScoringTests(unittest.TestCase):
    def setUp(self):
        self.swipe = {
            "image_width": 540,
            "image_height": 1200,
            "result_action_type": 3,
            "result_touch_xy": "",
            "result_lift_xy": "[[[3,1113],[540,1116]],[[0,129],[540,138]]]",
        }

    def test_target_roundtrip(self):
        for action in range(-1, 12):
            with self.subTest(action=action):
                doc = dict(self.swipe, result_action_type=action, result_action_text="Beijing")
                if action in (0, 1, 2):
                    doc["result_touch_xy"] = "[[100,100],[200,200]]"
                scores = evaluate_omni_step(doc, canonical_action_target(doc))
                self.assertTrue(scores["type_match"])
                self.assertTrue(scores["exact_match"])

    def test_double_tap_outside(self):
        doc = dict(self.swipe, result_action_type=1, result_touch_xy=[[10, 20], [50, 60]])
        result = evaluate_omni_step(doc, '{"action_type":1,"coordinate":[500,500]}')
        self.assertTrue(result["type_match"])
        self.assertFalse(result["exact_match"])

    def test_packed_swipe(self):
        pred = json.loads(canonical_action_target(self.swipe))
        self.assertEqual(pred["start_coordinate"], [503, 929])
        self.assertEqual(pred["end_coordinate"], [500, 111])
        for key in ("start_coordinate", "end_coordinate"):
            with self.subTest(key=key):
                wrong = dict(pred, **{key: [500, 500]})
                self.assertFalse(evaluate_omni_step(self.swipe, json.dumps(wrong))["exact_match"])
                del wrong[key]
                self.assertFalse(evaluate_omni_step(self.swipe, json.dumps(wrong))["exact_match"])

    def test_separate_swipe_boxes(self):
        start, end = json.loads(self.swipe["result_lift_xy"])
        doc = dict(self.swipe, result_touch_xy=start, result_lift_xy=end)
        pred = canonical_action_target(self.swipe)
        self.assertEqual(canonical_action_target(doc), pred)
        self.assertTrue(evaluate_omni_step(doc, pred)["exact_match"])

    def test_legacy_yx(self):
        doc = dict(result_action_type=3, result_touch_yx=[800, 200], result_lift_yx=[100, 300],
                   image_width=1000, image_height=1000)
        pred = canonical_action_target(doc)
        self.assertEqual(json.loads(pred)["start_coordinate"], [200, 800])
        self.assertTrue(evaluate_omni_step(doc, pred)["exact_match"])

    def test_missing_swipe_label(self):
        for invalid in ("", "broken", "[]", "[null,null]"):
            doc = dict(self.swipe, result_lift_xy=invalid)
            self.assertFalse(evaluate_omni_step(doc, canonical_action_target(self.swipe))["exact_match"])
            with self.assertRaises(ValueError):
                canonical_action_target(doc)

    def test_text(self):
        doc = {"result_action_type": 7, "result_action_text": "Beijing"}
        for text in ("B", " ", "", "NoBeijing", "beijing", " Beijing ", "Beijing"):
            with self.subTest(text=text):
                pred = json.dumps({"action_type": 7, "text": text})
                self.assertEqual(evaluate_omni_step(doc, pred)["exact_match"], text.strip() == "Beijing")


if __name__ == "__main__":
    unittest.main()
