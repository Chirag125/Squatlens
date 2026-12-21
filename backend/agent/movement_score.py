"""Fast, provisional movement screen. Does NOT change the reference document,
its criteria, or formal assessment verdicts. No model calls or dependencies.

All numerical cutoffs below are MVP product targets, not universal or clinically
validated technique cutoffs. The sole angle range motivation for the depth
target is descriptive literature (Straub & Powers 2024, doi:10.26603/001c.94600).
Knee flexion is not anatomical squat depth; the original reference still governs
formal depth assessment. The other targets are engineering heuristics.
"""
import math

PASS_SCORE = 75.0
MIN_CHECKS = 3
MIN_COVERAGE = 0.90
MIN_KNEE_FLEXION = 110.0
MAX_EXTRA_FORWARD_LEAN = 10.0
MAX_FOOT_ANGLE_RANGE = 10.0
MAX_BAR_DRIFT_PERCENT = 10.0

LIMITS = {
    "pass_score": PASS_SCORE,
    "minimum_checks": MIN_CHECKS,
    "landmark_coverage_percent": MIN_COVERAGE * 100,
    "knee_flexion_min_degrees": MIN_KNEE_FLEXION,
    "extra_forward_lean_max_degrees": MAX_EXTRA_FORWARD_LEAN,
    "foot_angle_range_max_degrees": MAX_FOOT_ANGLE_RANGE,
    "bar_drift_max_percent_of_descent": MAX_BAR_DRIFT_PERCENT,
}

# Original reference topics; not replacement reference standards.
CHECKS = (
    ("squat_depth", "Knee bend (depth proxy)"),
    ("back_angle", "Torso stability proxy"),
    ("hip_drive", "Early ascent movement"),
    ("foot_contact", "Foot movement proxy"),
    ("vertical_bar_path", "Estimated bar path"),
)

def number(v):
    return type(v) in (int, float) and math.isfinite(v)

def in_range(v, low, high):
    return number(v) and low <= v <= high

def coverage(v):
    return in_range(v, MIN_COVERAGE, 1.0)

def usable(landmarks, *names):
    return all(isinstance(landmarks.get(n), dict) and landmarks[n].get("usable") is True for n in names)

def check(cid, title, target, limitation, value=None, passed=None,
          detail="", suggestion="", seconds=None, estimate=False):
    # Compare unrounded values; rounding is for display only.
    status = ("estimated_only" if estimate else "unavailable") if passed is None else ("in_target" if passed else "review")
    return {"id": cid, "title": title, "status": status, "target": target,
            "value": value, "detail": detail, "suggestion": suggestion,
            "limitation": limitation, "seconds": seconds if number(seconds) and seconds >= 0 else None}

def score_rep(rep, tracking_verified=False, reference_failed=False):
    rid = rep["rep_id"]
    timing = rep.get("timing", {})
    bottom_time = timing.get("bottom_time")
    temporal = rep.get("temporal", {})
    qm = rep.get("quality", {})
    landmarks = qm.get("bottom_landmarks", {})
    raw = qm.get("raw_metric_coverage", {})
    bm = rep.get("biomechanics", {}).get("bottom_metrics", {})
    segment_ok = rep.get("segmentation_validation", {}).get("status") == "supported"
    checks = []

    def add(cid, target, limitation, value=None, passed=None, detail="", suggestion="", seconds=bottom_time, estimate=False):
        title = dict(CHECKS)[cid]
        if not segment_ok:
            value, passed, estimate = None, None, False
            detail = "The movement cycle could not be verified."
            suggestion = "Record the entire repetition from standing to standing."
        checks.append(check(cid, title, target, limitation, value, passed, detail, suggestion, seconds, estimate))

    # Knee internal angle -> flexion. A deeper bend is descriptive, not proof
    # that the hip crease is below the top of the patella.
    knee = bm.get("knee_angle")
    depth = bm.get("depth_proxy_px")
    valid = (usable(landmarks, "hip", "knee", "ankle") and coverage(raw.get("knee_angle"))
             and in_range(knee, 0, 180))
    flex = 180 - knee if valid else None
    depth_detail = ""
    if valid and number(depth) and coverage(raw.get("depth_proxy_px")):
        depth_detail = (" Estimated hip joint centre is " +
                        ("below" if depth > 0 else "above" if depth < 0 else "level with") +
                        " the knee joint centre; this does not establish reference depth.")
    add("squat_depth", f"At least {MIN_KNEE_FLEXION:g} degrees of estimated knee flexion",
        "Knee bend and joint centres cannot locate the hip crease or top of the kneecap.",
        f"{flex:.1f} degrees flexion" if valid else None,
        flex >= MIN_KNEE_FLEXION if valid else None,
        ("Knee bend is " + ("within" if flex >= MIN_KNEE_FLEXION else "below") + " the MVP target." + depth_detail) if valid else "Hip, knee or ankle evidence is incomplete.",
        "Review the bottom frame against the original hip-crease/patella reference; use a clear side view." if valid else "Keep the hip, knee and ankle visible.")

    # Existing back_angle is measured from horizontal; a negative early
    # ascent change means additional lean, NOT simply normal forward lean.
    torso = temporal.get("torso", {})
    change = torso.get("early_ascent_change_deg")
    valid = (coverage(torso.get("coverage")) and in_range(change, -90, 90)
             and usable(landmarks, "shoulder", "hip"))
    lean = max(0.0, -change) if valid else None
    add("back_angle", f"No more than {MAX_EXTRA_FORWARD_LEAN:g} degrees of additional forward lean",
        "Torso inclination depends on anatomy, camera view and bar position; normal forward lean is not a fault.",
        f"{lean:.1f} degrees additional lean" if valid else None,
        lean <= MAX_EXTRA_FORWARD_LEAN if valid else None,
        ("Estimated torso angle changed " + f"{change:+.1f} degrees in early ascent.") if valid else "Torso movement could not be measured reliably.",
        "Review the bottom-to-ascent transition and compare whether you keep a repeatable torso position." if valid else "Keep the shoulder and hip visible.",
        temporal.get("hip_drive", {}).get("early_ascent_time", bottom_time))

    hip = temporal.get("hip_drive", {})
    h, s, relative = hip.get("hip_rise_px"), hip.get("shoulder_rise_px"), hip.get("relative_rise_px")
    valid = (coverage(hip.get("paired_coverage")) and usable(landmarks, "hip", "shoulder")
             and all(number(v) for v in (h, s, relative))
             and math.isclose(relative, h-s, abs_tol=1e-5)
             and all(number(timing.get(k)) for k in ("bottom_time", "end_time"))
             and in_range(hip.get("early_ascent_time"), timing["bottom_time"], timing["end_time"]))
    add("hip_drive", "Both estimated hip and shoulder move upward in early ascent",
        "Upward motion is a coordination proxy, not proof of correct hip drive.",
        f"Hip {h:+.1f} px / shoulder {s:+.1f} px" if valid else None,
        min(h, s) > 0 if valid else None,
        "Both landmarks rise." if valid and min(h, s)>0 else "At least one landmark did not rise in the measured interval." if valid else "Paired hip/shoulder trajectory is incomplete.",
        "Review the start of the ascent; compare the hip and shoulder movement in the video." if valid else "Keep the hip and shoulder visible.",
        hip.get("early_ascent_time", bottom_time))

    foot = temporal.get("foot", {})
    incl = foot.get("inclination_deg", {})
    lo, hi = incl.get("minimum"), incl.get("maximum")
    valid = (coverage(foot.get("heel_coverage")) and coverage(incl.get("coverage"))
             and usable(landmarks, "heel", "foot_index")
             and in_range(lo, -90, 90) and in_range(hi, lo, 90))
    spread = hi-lo if valid else None
    add("foot_contact", f"No more than {MAX_FOOT_ANGLE_RANGE:g} degrees of projected heel-to-toe angle variation",
        "Foot-angle changes are not direct evidence of ground contact or heel lift.",
        f"{spread:.1f} degrees variation" if valid else None,
        spread <= MAX_FOOT_ANGLE_RANGE if valid else None,
        ("Estimated foot orientation was " + ("within the target." if spread <= MAX_FOOT_ANGLE_RANGE else "more variable than the target.")) if valid else "Heel and toe measurements are incomplete.",
        "Review the heel and toe in the original video for possible movement; check actual floor contact before changing technique." if valid else "Keep shoes and the floor visible.",
        foot.get("peak_time", bottom_time))

    bar = rep.get("barbell", {})
    bq = bar.get("quality", {})
    mq = bq.get("measurement_quality", {})
    horiz, desc = bar.get("horizontal_range_px"), bar.get("descent_vertical_px")
    valid = (bq.get("reliability") in ("usable", "limited")
             and coverage(bar.get("coverage")) and coverage(bq.get("coverage"))
             and bq.get("initialization_confirmed") is True
             and bq.get("failed_checks") == []
             and all(bar.get("endpoint_availability", {}).get(k) is True for k in ("start", "bottom", "end"))
             and all(mq.get(k) in ("usable", "limited") for k in ("horizontal_range_px", "descent_vertical_px"))
             and number(horiz) and horiz >= 0 and number(desc) and desc > 0
             and number(horiz/desc*100))
    ratio = horiz/desc*100 if valid else None
    verified = (valid and tracking_verified is True and bq.get("identity_verified") is True
                and bq.get("reliability") == "usable"
                and all(mq.get(k) == "usable" for k in ("horizontal_range_px", "descent_vertical_px")))
    add("vertical_bar_path", f"Horizontal span no more than {MAX_BAR_DRIFT_PERCENT:g}% of vertical descent",
        "This is projected plate movement, not balance, force, or a verified bar axis.",
        f"{ratio:.1f}% of descent" if valid else None,
        ratio <= MAX_BAR_DRIFT_PERCENT if verified else None,
        ("Plate path is an unverified estimate and is not scored." if valid and not verified else
         "Projected plate drift was " + ("within" if ratio <= MAX_BAR_DRIFT_PERCENT else "above") + " the MVP target." if verified else
         "Reliable plate measurements are not available."),
        "Review the annotated plate trace and confirm that it follows the correct plate." if valid and not verified else
        "Review the horizontal drift in the side-view playback." if verified else "Record with the plate clearly visible.",
        estimate=valid and not verified)

    known = [c for c in checks if c["status"] in ("in_target", "review")]
    passed = sum(c["status"] == "in_target" for c in known)
    # Require knee and torso evidence, not simply any three metrics.
    eligible = (segment_ok and len(known) >= MIN_CHECKS
                and all(checks[i]["status"] in ("in_target","review") for i in (0,1)))
    score = 100 * passed / len(known) if eligible else None
    if reference_failed:
        status = "needs_review"
        reason = "A validated original-reference finding needs attention."
    elif not eligible:
        status, reason = "insufficient", "Not enough usable movement measurements for a score."
    elif score < PASS_SCORE or checks[0]["status"] != "in_target":
        status, reason = "needs_review", "The score or required knee-bend screen is outside the MVP target."
    else:
        status, reason = "passed", "The measured movement meets the provisional MVP screen."
    return {"rep_id": rid, "score": round(score, 2) if score is not None else None,
            "status": status, "reason": reason, "assessed": len(known), "passed": passed,
            "total": len(checks), "checks": checks}

def score_session(result, reference_failed_reps=()):
    # Original reference failures can only block a positive screen; the
    # score never upgrades or rewrites an original-reference verdict.
    failed = set(reference_failed_reps)
    reps = [score_rep(rep, result.get("tracking_identity_verified") is True,
                      rep["rep_id"] in failed) for rep in result.get("repetitions", [])]
    scores = [r["score"] for r in reps if r["score"] is not None]
    session_score = sum(scores)/len(scores) if reps and len(scores)==len(reps) else None
    if any(r["status"] == "needs_review" for r in reps):
        status = "needs_review"
    elif not reps or any(r["status"] == "insufficient" for r in reps) or result.get("excluded_candidates"):
        status = "insufficient"
    else:
        status = "passed"
    messages = {
        "passed": "Your measured movement meets the MVP target. Unscored and original-reference checks remain separate.",
        "needs_review": "Review the highlighted movements before your next set. A provisional deviation is not a confirmed technique fault.",
        "insufficient": "A clearer recording is needed to make a session-level decision. Missing checks are not failures.",
    }
    return {"version": "1.0", "score": round(session_score, 2) if session_score is not None else None,
            "status": status, "message": messages[status], "threshold": PASS_SCORE,
            "assessed_checks": sum(r["assessed"] for r in reps),
            "total_checks": sum(r["total"] for r in reps), "repetitions": reps,
            "limits": dict(LIMITS),
            "notice": "Provisional side-view movement score only, not a reference compliance or safety certification. "
                      "A score is the percentage of eligible checks within configured targets. "
                      "Every accepted rep must pass for a session pass; uncertain or excluded cycles block a pass."}
