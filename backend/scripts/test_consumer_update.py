"""Run from backend: python -m scripts.test_consumer_update"""
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

from agent.consumer_report import TOPICS, build_consumer_report
from agent.consumer_coach import answer_question, select_topic

def fixture(status="supported"):
    reps = []
    assessments = []
    for i, duration in ((1, 2.7), (2, 2.93)):
        t = i * 4.0
        reps.append({"rep_id": i, "timing":{"duration":duration,"bottom_time":t},
                     "segmentation_validation":{"status":status},
                     "biomechanics":{"bottom_metrics":{"knee_angle":59+i, "back_angle":54+i}},
                     "quality":{"bottom_landmarks":{k:{"usable":True} for k in ("hip","knee","ankle")}},
                     "barbell":{"quality":{"reliability":"limited","identity_verified":False}}})
        findings = []
        for cid in TOPICS:
            measurements = []
            if cid == "back_angle":
                measurements = [{"name":"bottom_back_angle","value":54+i},{"name":"torso_measurement_coverage","value":100}]
            if cid == "squat_depth":
                measurements = [{"name":"depth_proxy","value":-10}]
            findings.append({"criterion_id":cid,"validation_passed":True,"verdict":"cannot_assess",
                             "standard":"Reference standard for "+cid,"evidence_basis":"numerical" if measurements else "insufficient",
                             "resolved_evidence":{"measurements":measurements,"frames":[],"skill_citations":[{"pdf_page":5,"reference_page":2}]}})
        assessments.append({"rep_id":i,"validation":{"valid":True,"findings":findings}})
    return {"job_id":"0"*32,"repetitions":reps,"assessments":assessments,"tracking_identity_verified":False}

def change(data, cid, verdict, rep=0):
    f = next(f for f in data["assessments"][rep]["validation"]["findings"] if f["criterion_id"]==cid)
    f["verdict"] = verdict
    f["evidence_basis"] = "visual"
    f["resolved_evidence"]["frames"] = [{"timestamp_ms":4000}]

class ConsumerTests(unittest.TestCase):
    def test_all_unknown_is_not_failed_or_good_form(self):
        r=build_consumer_report(fixture())
        self.assertEqual(r["checks"]["unconfirmed"],22)
        self.assertEqual(r["checks"]["meets"],0)
        self.assertEqual(r["checks"]["needs_attention"],0)
        self.assertEqual(r["tone"],"limited")
        self.assertIn("consistent",r["headline"])
        self.assertTrue(any(n["title"]=="Consistent pace" for n in r["strengths"]))
        self.assertEqual(len(r["consistency"]),3)
        self.assertFalse(r["priorities"])

    def test_uncertain_segmentation_suppresses_positives(self):
        d=fixture("uncertain")
        change(d,"squat_depth","meets")
        r=build_consumer_report(d)
        self.assertEqual(r["checks"]["meets"],0)
        self.assertFalse(r["consistency"])
        self.assertFalse(r["strengths"])

    def test_missing_angle_quality_suppresses_measurement(self):
        d=fixture()
        for rep in d["repetitions"]:
            rep.pop("quality")
        for a in d["assessments"]:
            f=next(f for f in a["validation"]["findings"] if f["criterion_id"]=="back_angle")
            f["resolved_evidence"]["measurements"][1]["value"]=10
        r=build_consumer_report(d)
        self.assertEqual([m["name"] for m in r["consistency"]],["Rep timing"])

    def test_confirmed_and_unconfirmed_stay_separate(self):
        d=fixture()
        change(d,"squat_depth","meets",0)
        change(d,"squat_depth","does_not_meet",1)
        r=build_consumer_report(d)
        self.assertEqual((r["checks"]["meets"],r["checks"]["needs_attention"],r["checks"]["unconfirmed"]),(1,1,20))
        self.assertEqual(r["tone"],"attention")
        self.assertEqual(r["priorities"][0]["links"][0]["rep_id"],2)

    def test_unverified_bar_not_credited(self):
        d=fixture()
        change(d,"vertical_bar_path","meets")
        r=build_consumer_report(d)
        self.assertEqual(r["checks"]["meets"],0)

    def test_invalid_and_duplicate_findings_do_not_count(self):
        d=fixture()
        change(d,"squat_depth","meets")
        a=d["assessments"][0]["validation"]
        a["findings"].append(a["findings"][0].copy())
        self.assertEqual(build_consumer_report(d)["checks"]["meets"],0)
        d=fixture()
        change(d,"squat_depth","meets")
        d["assessments"][0]["validation"]["valid"]=False
        self.assertEqual(build_consumer_report(d)["checks"]["meets"],0)

    def test_no_reps(self):
        r=build_consumer_report({"repetitions":[]})
        self.assertEqual(r["repetitions"],0)
        self.assertEqual(r["tone"],"neutral")
        self.assertIsNone(r["checks"]["pass_rate"])

    def test_future_adequate_coverage_rule(self):
        # Synthetic only: current validator restricts most of these criteria.
        d=fixture()
        for cid in TOPICS:
            if cid not in ("vertical_bar_path","midfoot_alignment"):
                change(d,cid,"meets",0)
                change(d,cid,"meets",1)
        self.assertEqual(build_consumer_report(d)["tone"],"positive")
        change(d,"squat_depth","does_not_meet")
        self.assertEqual(build_consumer_report(d)["tone"],"attention")

    def test_low_coverage_no_global_form_claim(self):
        d=fixture()
        change(d,"squat_depth","meets")
        self.assertEqual(build_consumer_report(d)["tone"],"limited")

    def test_coach_ref_and_rep(self):
        d=fixture()
        change(d,"squat_depth","meets",0)
        a=answer_question(d,"How was my depth in rep 2?",use_ai=False)
        self.assertEqual(a["topic"],"squat_depth")
        self.assertEqual(a["rep_id"],2)
        self.assertIn("cannot confirm",a["answer"])
        self.assertTrue(a["citations"])
        self.assertTrue(all(x["rep_id"]==2 for x in a["links"]))
        follow=answer_question(d,"Why?",False,a["topic"],a["rep_id"])
        self.assertEqual(follow["rep_id"],2)
        self.assertEqual(follow["topic"],"squat_depth")
        self.assertIn("not present",answer_question(d,"depth rep 99",False)["answer"])

    def test_model_routing_and_fallback(self):
        class MockClient:
            def __init__(self,**kwargs): pass
            def chat(self,**kwargs):
                self.assert_schema = kwargs["format"]
                return SimpleNamespace(message=SimpleNamespace(content='{"topic":"squat_depth"}'), done_reason="stop")
        with patch.dict(sys.modules,{"ollama":SimpleNamespace(Client=MockClient)}):
            a=answer_question(fixture(),"Did I go low enough?",True)
            self.assertEqual(a["method"],"local_ai_routed")
            self.assertIn("cannot confirm",a["answer"])
        with patch.dict(sys.modules,{"ollama":None}):
            a=answer_question(fixture(),"What about depth?",True)
            self.assertEqual(a["method"],"evidence_summary")
            self.assertTrue(a["notice"])
        self.assertEqual(select_topic("My knees hurt",None,True)[0],"unsupported")

if __name__=="__main__":
    unittest.main(verbosity=2)
