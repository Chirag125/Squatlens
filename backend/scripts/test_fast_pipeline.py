"""Contract test: the fast pipeline runs the CV stages, skips retrieval/LLMs,
and never claims formal reference assessment. Uses stubs, not actual video.
Run from backend: python -m scripts.test_fast_pipeline
"""
import importlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from scripts.test_movement_score import rep

class FastPipelineTests(unittest.TestCase):
    def test_quick_pipeline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            skill = root / "reference.yaml"
            original = "source:\n  reference_page_offset: 3\ncriteria:\n  - id: squat_depth\n    standard: Original depth standard\n    reference_pages: [2]\n"
            skill.write_text(original, encoding="utf-8")
            calls = []
            r = rep()
            pose = {"metadata":{"decoded_duration":2.0,"reported_frame_count":60,"decoded_frame_count":60},
                    "frames":[{}]*60,"selected_side":"left"}
            def stage(name, data):
                def call(*args, **kwargs):
                    calls.append(name)
                    return data
                return call
            def module(name, **attrs):
                m = ModuleType(name)
                m.__dict__.update(attrs)
                return m
            class Storage:
                @staticmethod
                def write_json(path, data):
                    Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            mocks = {
                "cv2": module("cv2"),
                "config": module("config", MAX_VIDEO_SIZE_BYTES=1000000, MAX_VIDEO_DURATION_SECONDS=60,
                                 SUPPORTED_VIDEO_EXTENSIONS={".mp4"}, SKILL_PATH=skill),
                "services.storage": module("services.storage", JobStorage=Storage, JobPaths=object),
                "services.pose_service": module("services.pose_service", process_pose=stage("pose", pose)),
                "services.rep_service": module("services.rep_service", process_repetitions=stage("reps", {"repetitions":[r]})),
                "services.tracking_service": module("services.tracking_service", process_tracking=stage("tracking", {"counts":{"tracked":60}})),
                "analysis.evidence_builder": module("analysis.evidence_builder", build_evidence=stage("evidence", {"repetitions":[r]})),
                "analysis.temporal_analysis": module("analysis.temporal_analysis", analyze_temporal=stage("temporal", {"repetitions":[r]})),
                # Fail if any of these modules are imported.
                "agent.context_builder":None, "agent.assessor":None, "agent.validator":None,
                "analysis.keyframe_extractor":None, "retrieval.retriever":None, "ollama":None,
            }
            paths=SimpleNamespace(root=root, job_id="test", initialize=lambda:None,
                                  evidence=root/"evidence.json", enriched_evidence=root/"evidence_enriched.json")
            with patch.dict(sys.modules, mocks):
                sys.modules.pop("services.fast_pipeline", None)
                from services.fast_pipeline import FastAnalysisPipeline
                with patch.object(FastAnalysisPipeline, "validate_video", return_value={"duration":2}):
                    result = FastAnalysisPipeline().run(root/"video.mp4",paths)
                sys.modules.pop("services.fast_pipeline", None)
            self.assertEqual(calls, ["pose","reps","tracking","evidence","temporal"])
            self.assertEqual(result["movement_score"]["status"], "passed")
            self.assertEqual(result["assessments"], [])
            self.assertEqual(result["configuration"]["reference_assessment"], "skipped_in_quick_mode")
            self.assertEqual(result["reference_criteria"][0]["citations"][0]["pdf_page"], 5)
            self.assertNotIn("retrieval", result["statistics"]["stage_timings"])
            self.assertNotIn("keyframe_manifest", result["artifacts"])
            self.assertEqual(skill.read_text(encoding="utf-8"), original)
            self.assertTrue(paths.enriched_evidence.exists())

if __name__ == "__main__":
    unittest.main(verbosity=2)
