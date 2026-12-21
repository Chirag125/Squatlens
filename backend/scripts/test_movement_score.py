"""Run from backend: python -m scripts.test_movement_score"""
import unittest
from copy import deepcopy

from agent.movement_score import score_session, score_rep, PASS_SCORE
from agent.consumer_report import build_consumer_report
from agent.consumer_coach import answer_question

def rep():
    return {
        "rep_id": 1,
        "timing": {"start_time": 0, "bottom_time": 1, "end_time": 2, "duration": 2},
        "segmentation_validation": {"status": "supported"},
        "biomechanics": {"bottom_metrics": {"knee_angle": 60, "depth_proxy_px": -15}},
        "quality": {"bottom_landmarks": {k: {"usable": True} for k in
            ("hip", "knee", "ankle", "shoulder", "heel", "foot_index")},
            "raw_metric_coverage": {"knee_angle": 1, "depth_proxy_px": 1}},
        "temporal": {
            "torso": {"coverage": 1, "early_ascent_change_deg": -5},
            "hip_drive": {"paired_coverage": 1, "hip_rise_px": 14, "shoulder_rise_px": 10,
                          "relative_rise_px": 4, "early_ascent_time": 1.2},
            "foot": {"heel_coverage": 1, "peak_time": 1,
                     "inclination_deg": {"coverage": 1, "minimum": 1, "maximum": 8}},
        },
        "barbell": {
            "coverage": 1, "horizontal_range_px": 15, "descent_vertical_px": 200,
            "endpoint_availability": {"start": True, "bottom": True, "end": True},
            "quality": {"reliability": "limited", "identity_verified": False,
                        "initialization_confirmed": True, "coverage": 1, "failed_checks": [],
                        "measurement_quality": {"horizontal_range_px": "limited", "descent_vertical_px": "limited"}},
        },
    }

def session(r=None):
    return {"repetitions": [r if r is not None else rep()], "tracking_identity_verified": False, "assessments": []}

class MovementTests(unittest.TestCase):
    def test_pass_is_mvp_only(self):
        data = session()
        r = build_consumer_report(data)
        s = r["movement_score"]
        self.assertEqual((s["score"], s["status"]), (100, "passed"))
        self.assertEqual((s["assessed_checks"], s["total_checks"]), (4, 5))
        self.assertEqual(r["checks"]["meets"], 0)
        self.assertEqual(r["checks"]["unconfirmed"], 11)
        self.assertEqual(s["repetitions"][0]["checks"][-1]["status"], "estimated_only")

    def test_threshold_boundary(self):
        r = rep()
        r["temporal"]["foot"]["inclination_deg"]["maximum"] = 20
        s = score_rep(r)
        self.assertEqual(s["score"], PASS_SCORE)
        self.assertEqual(s["status"], "passed")
        self.assertEqual(s["checks"][3]["status"], "review")
        r["temporal"]["torso"]["early_ascent_change_deg"] = -15
        self.assertEqual(score_rep(r)["status"], "needs_review")
        self.assertEqual(score_rep(r)["score"], 50)

    def test_knee_required_even_at_exact_score(self):
        r = rep()
        r["biomechanics"]["bottom_metrics"]["knee_angle"] = 90
        s = score_rep(r)
        self.assertEqual(s["score"], 75)
        self.assertEqual(s["status"], "needs_review")

    def test_uncertain_and_missing_quality(self):
        r = rep()
        r["segmentation_validation"]["status"] = "uncertain"
        s = score_rep(r)
        self.assertIsNone(s["score"])
        self.assertEqual(s["status"], "insufficient")
        r = rep()
        r["quality"]["raw_metric_coverage"]["knee_angle"] = .5
        self.assertIsNone(score_rep(r)["score"])
        r = rep()
        r["quality"]["bottom_landmarks"]["shoulder"]["usable"] = False
        self.assertIsNone(score_rep(r)["score"])

    def test_bar_verified_and_unreliable(self):
        r = rep()
        q = r["barbell"]["quality"]
        q.update(reliability="usable", identity_verified=True,
                 measurement_quality={"horizontal_range_px":"usable", "descent_vertical_px":"usable"})
        self.assertEqual(score_rep(r,False)["assessed"],4)
        self.assertEqual(score_rep(r,True)["assessed"],5)
        q["reliability"] = "unreliable"
        self.assertEqual(score_rep(r,True)["checks"][-1]["status"], "unavailable")
        q["reliability"] = "usable"; r["barbell"]["descent_vertical_px"] = 0
        self.assertEqual(score_rep(r,True)["checks"][-1]["status"], "unavailable")

    def test_bad_measurement_does_not_become_pass(self):
        r = rep()
        r["temporal"]["torso"]["early_ascent_change_deg"] = float("nan")
        self.assertIsNone(score_rep(r)["score"])
        r = rep()
        r["temporal"]["hip_drive"]["relative_rise_px"] = -99
        self.assertEqual(score_rep(r)["checks"][2]["status"], "unavailable")

    def test_excluded_candidate_and_bad_rep(self):
        d = session()
        d["excluded_candidates"] = [{"candidate_id":2}]
        self.assertEqual(score_session(d)["status"], "insufficient")
        d = session()
        r2 = deepcopy(d["repetitions"][0]); r2["rep_id"] = 2
        r2["biomechanics"]["bottom_metrics"]["knee_angle"] = 90
        d["repetitions"].append(r2)
        self.assertEqual(score_session(d)["status"], "needs_review")

    def test_reference_failure_blocks_pass(self):
        d = session()
        d["assessments"] = [{"rep_id":1, "validation":{"valid":True,"findings":[
            {"criterion_id":"squat_depth","validation_passed":True,"verdict":"does_not_meet",
             "evidence_basis":"visual","resolved_evidence":{"frames":[{"timestamp_ms":1000}]}}
        ]}}]
        r = build_consumer_report(d)
        self.assertEqual(r["movement_score"]["status"], "needs_review")
        self.assertEqual(r["checks"]["needs_attention"], 1)
        self.assertEqual(r["tone"], "attention")

    def test_coach_without_ai_has_numeric_evidence(self):
        a = answer_question(session(), "How was my depth in rep 1?", use_ai=False)
        self.assertIn("120.0 degrees flexion", a["answer"])
        self.assertIn("cannot confirm", a["answer"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
