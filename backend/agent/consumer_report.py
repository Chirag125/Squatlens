"""User-facing, evidence-gated report. No model calls; no changes to validator."""
import math
from collections import defaultdict
from agent.movement_score import score_session

# Product heuristics, not anatomical standards or validated clinical cutoffs.
TEMPO_SPREAD_LIMIT = 0.15  # (max - min) / mean
ANGLE_SPREAD_LIMIT = 10.0  # degrees
MIN_TORSO_COVERAGE = 90.0  # percent as returned by rules_engine
MIN_FORM_COVERAGE = 0.60
MIN_FORM_PASS_RATE = 0.80
MIN_DISTINCT_FORM_CHECKS = 3

# IDs match skills/squat_standards.yaml. Friendly labels and review cues do not
# define new pass/fail rules. Reference citations are taken from validated results.
TOPICS = {
    "squat_depth": ("Squat depth", "At the bottom, check whether your hip crease is below the top of your kneecap."),
    "vertical_bar_path": ("Bar path", "Watch the plate overlay from the side and review horizontal movement as you descend and rise."),
    "midfoot_alignment": ("Balance over the foot", "Review the projected bar position relative to the middle of your foot. Load and camera angle matter."),
    "back_angle": ("Torso position", "Watch how your torso inclination changes as you rise. There is no single ideal angle for everyone."),
    "hip_drive": ("Hip drive", "Review how the hips and shoulders rise together out of the bottom."),
    "foot_contact": ("Foot contact", "Check that your feet remain in contact with the floor throughout the movement."),
    "knee_alignment": ("Knee tracking", "Use a front or oblique view to review whether your knees track in the direction of your feet."),
    "stance": ("Stance", "Use a front view to review your stance width and foot orientation."),
    "eye_gaze": ("Gaze", "Use a view where your head and eyes are visible to review gaze."),
    "bar_placement": ("Bar placement", "Use a clear view of your upper back to review low-bar placement."),
    "rack_height": ("Rack setup", "Include the setup and unracking sequence in your recording."),
}

def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def supported(rep):
    return rep.get("segmentation_validation", {}).get("status") == "supported"

def metric(finding, name):
    for m in (finding.get("resolved_evidence") or {}).get("measurements", []):
        if m.get("name") == name and number(m.get("value")):
            return m["value"]
    return None

def tracking_ok(rep, result):
    q = rep.get("barbell", {}).get("quality", {})
    # Coverage alone is not identity verification. Fail closed on old results.
    return (q.get("reliability") == "usable"
            and q.get("identity_verified") is True
            and result.get("tracking_identity_verified") is True)

def reference_links(entries):
    seen = {}
    for _, f in entries:
        ev = f.get("resolved_evidence") or {}
        for c in ev.get("skill_citations", []) + ev.get("retrieved_passage_citations", []):
            p = c.get("pdf_page")
            if type(p) is int and p > 0:
                seen[p] = {"pdf_page": p, "reference_page": c.get("reference_page", p)}
    return [seen[p] for p in sorted(seen)]

def video_links(entries, reps):
    links = []
    for rid, f in entries:
        frames = (f.get("resolved_evidence") or {}).get("frames", [])
        times = [x["timestamp_ms"] / 1000 for x in frames
                 if number(x.get("timestamp_ms")) and x["timestamp_ms"] >= 0]
        bottom = reps.get(rid, {}).get("timing", {}).get("bottom_time")
        t = times[0] if times else bottom
        if number(t) and t >= 0:
            links.append({"rep_id": rid, "seconds": t})
    return links

def card(title, text, kind, links=None, citations=None, criterion_id=None):
    return {"title": title, "text": text, "kind": kind, "links": links or [],
            "citations": citations or [], "criterion_id": criterion_id}

def build_consumer_report(result):
    reps = {r["rep_id"]: r for r in result.get("repetitions", [])}
    good = {rid: r for rid, r in reps.items() if supported(r)}
    by_criterion = defaultdict(dict)
    duplicates = set()
    for a in result.get("assessments", []):
        rid = a.get("rep_id")
        if rid not in reps or a.get("validation", {}).get("valid") is not True:
            continue
        for f in a["validation"].get("findings", []):
            cid = f.get("criterion_id")
            if cid not in TOPICS or f.get("validation_passed") is not True:
                continue
            if rid in by_criterion[cid]:
                duplicates.add((cid, rid))
            by_criterion[cid][rid] = f
    for cid, rid in duplicates:
        by_criterion[cid].pop(rid, None)

    original = {c["id"]: c for c in result.get("reference_criteria", [])}
    criteria, strengths, priorities, cues, consistency = [], [], [], [], []
    meets = fails = distinct = 0
    for cid, (title, cue) in TOPICS.items():
        valid = by_criterion[cid]
        entries = list(valid.items())
        states, passed, failed = [], [], []
        for rid in reps:
            f = valid.get(rid, {})
            v = f.get("verdict", "cannot_assess")
            # The consumer report never upgrades a verdict. A definitive result
            # also needs a supported movement segment and resolved evidence.
            ev = f.get("resolved_evidence") or {}
            if (rid not in good or f.get("evidence_basis") in (None, "insufficient")
                or not (ev.get("measurements") or ev.get("frames"))
                or v not in ("meets", "does_not_meet")):
                v = "cannot_assess"
            if cid in ("vertical_bar_path", "midfoot_alignment") and not tracking_ok(reps[rid], result):
                v = "cannot_assess"
            states.append({"rep_id": rid, "verdict": v})
            if v == "meets":
                passed.append((rid, f))
            elif v == "does_not_meet":
                failed.append((rid, f))
        meets += len(passed)
        fails += len(failed)
        distinct += bool(passed or failed)
        cite = reference_links(entries) or original.get(cid, {}).get("citations", [])
        links = video_links(entries, reps)
        measured = any((f.get("resolved_evidence") or {}).get("measurements") for _, f in entries)
        unknown = len(reps) - len(passed) - len(failed)
        if failed:
            state = "needs_attention"
            message = "The assessment flagged this check in " + ", ".join("rep " + str(rid) for rid, _ in failed) + ". " + cue
            priorities.append(card(title, message, "confirmed", video_links(failed, reps), reference_links(failed), cid))
        elif passed:
            state = "looks_good" if not unknown else "partly_checked"
            message = "This check met the reference criterion in " + ", ".join("rep " + str(rid) for rid, _ in passed) + "."
            if unknown:
                message += " Other reps could not be confirmed."
            strengths.append(card(title, message, "confirmed", video_links(passed, reps), reference_links(passed), cid))
        else:
            state = "review" if measured else "not_checked"
            message = "Not enough evidence to confirm this check. " + cue
            if cid in ("vertical_bar_path", "midfoot_alignment"):
                reliable_estimate = any(r.get("barbell", {}).get("quality", {}).get("reliability") in ("usable", "limited") for r in reps.values())
                message += (" The plate path is an unverified estimate." if reliable_estimate else
                            " The plate could not be tracked reliably enough for this check.")
        if failed and passed:
            message += " The criterion was met in " + ", ".join("rep " + str(rid) for rid, _ in passed) + "."
        if failed and unknown:
            message += " Other reps could not be confirmed."
        if not failed and not passed and measured:
            # Suppress review prompts based on bad or unverified bar identity;
            # display the raw annotated video, not a claim about its accuracy.
            if cid not in ("vertical_bar_path", "midfoot_alignment") or any(
                r.get("barbell", {}).get("quality", {}).get("reliability") in ("usable", "limited") for r in reps.values()
            ):
                review_text = "Worth reviewing, not a confirmed form issue. " + cue
                if cid in ("vertical_bar_path", "midfoot_alignment"):
                    review_text += " The plate path is an unverified estimate." if not result.get("tracking_identity_verified") else " The projected path still does not prove balance or verticality."
                cues.append(card(title, review_text,
                                 "review", links, cite, cid))
        criteria.append({"id": cid, "title": title, "status": state, "text": message,
                         "standard": next((f["standard"] for _, f in entries if f.get("standard")), original.get(cid, {}).get("standard")),
                         "rep_findings": states, "citations": cite, "links": links,
                         "cue": cue, "measured": measured})

    # Consistency describes the recorded movement, never a technique verdict.
    good_links = video_links([(rid, {}) for rid in good], reps)
    durations = [r.get("timing", {}).get("duration") for r in good.values()]
    all_supported = bool(reps) and len(good) == len(reps)
    if len(good) == 1 and all_supported:
        strengths.append(card("One complete rep detected", "The movement cycle was detected. Record at least two reps to compare consistency.", "movement", good_links))
    if len(good) >= 2 and all_supported and all(number(d) and d > 0 for d in durations):
        spread = (max(durations) - min(durations)) / (sum(durations) / len(durations))
        ok = spread <= TEMPO_SPREAD_LIMIT
        consistency.append({"name": "Rep timing", "value": round(spread * 100, 2), "unit": "%", "limit": TEMPO_SPREAD_LIMIT * 100, "within": ok})
        if ok:
            strengths.append(card("Consistent pace", "Your repetitions took a similar amount of time. Nice work keeping a repeatable rhythm.", "movement", good_links))
        else:
            cues.append(card("Pace varied between reps", "The repetitions took different amounts of time. Review the video if you intended to use the same pace.", "review", good_links))

    # Require actual quality-supported landmarks instead of raw angles alone.
    def compare_angles(key, label, quality_fn):
        if not all_supported or len(good) < 2 or not all(quality_fn(rid, r) for rid, r in good.items()):
            return
        vals = [r.get("biomechanics", {}).get("bottom_metrics", {}).get(key) for r in good.values()]
        if not all(number(v) and 0 <= v <= 180 for v in vals):
            return
        spread = max(vals) - min(vals)
        ok = spread <= ANGLE_SPREAD_LIMIT
        consistency.append({"name": label, "value": round(spread, 2), "unit": "degrees", "limit": ANGLE_SPREAD_LIMIT, "within": ok})
        if ok:
            strengths.append(card(label + " was similar", "Your estimated position at the bottom was similar across reps. This describes repeatability, not correct form.", "movement", good_links))
        else:
            cues.append(card(label + " varied", "Your estimated bottom position varied across reps. Review the recording to understand why; this is not a failed form check.", "review", good_links))

    def knee_quality(rid, r):
        landmarks = r.get("quality", {}).get("bottom_landmarks", {})
        return all(isinstance(landmarks.get(k), dict) and landmarks[k].get("usable") is True for k in ("hip", "knee", "ankle"))

    def torso_quality(rid, r):
        f = by_criterion["back_angle"].get(rid, {})
        coverage = metric(f, "torso_measurement_coverage")
        return (coverage is not None and MIN_TORSO_COVERAGE <= coverage <= 100
                and metric(f, "bottom_back_angle") is not None)

    compare_angles("knee_angle", "Bottom knee angle", knee_quality)
    compare_angles("back_angle", "Bottom torso angle", torso_quality)
    # The consumer does not need two nearly identical angle cards.
    angle_cards = [c for c in strengths if c["title"] in (
        "Bottom knee angle was similar", "Bottom torso angle was similar")]
    if len(angle_cards) == 2:
        strengths = [c for c in strengths if c not in angle_cards]
        strengths.append(card("Repeatable bottom position",
            "Your estimated knee bend and torso position were similar at the bottom of each rep. This describes repeatability, not correct form.",
            "movement", good_links))
    elif angle_cards:
        angle_cards[0]["title"] = ("Similar knee bend" if angle_cards[0]["title"].startswith("Bottom knee")
                                    else "Similar torso position")

    total = len(reps) * len(TOPICS)
    assessed = meets + fails
    coverage = assessed / total if total else 0
    pass_rate = meets / assessed if assessed else None
    if not reps:
        headline, tone, summary = "No complete reps found", "neutral", "Try another recording with complete repetitions visible."
    elif fails:
        headline, tone, summary = "A few things to work on", "attention", "Review the flagged checks first. Unchecked criteria are not counted as mistakes."
    elif (all_supported and coverage >= MIN_FORM_COVERAGE and distinct >= MIN_DISTINCT_FORM_CHECKS
          and pass_rate is not None and pass_rate >= MIN_FORM_PASS_RATE):
        headline, tone, summary = "Good form on the assessed checks", "positive", "Your assessable technique checks meet the configured MVP decision rule. Unchecked criteria still need review."
    elif meets:
        headline, tone, summary = "Good signs, with a few unknowns", "limited", "Some reference checks were met. We could not assess enough of your form for an overall conclusion."
    elif any(x["within"] for x in consistency):
        headline, tone, summary = "Nice work keeping your reps consistent", "limited", "Your recorded movement is repeatable. We need clearer evidence before judging your overall squat form."
    else:
        headline, tone, summary = "Your movement review is ready", "limited", "We found your repetitions, but this recording does not establish whether your overall technique is correct."

    # Retain the most helpful next action, even if no technique fault is proven.
    if not all_supported and reps:
        cues.insert(0, card("Capture complete repetitions", "Some movement boundaries are uncertain. Keep the camera stationary and record from standing to standing.", "recording"))
    if not cues or coverage < MIN_FORM_COVERAGE:
        cues.append(card("Make the next recording clearer", "Film a stationary side view with your full body, feet and weight plate visible. A front view can help with knee tracking and stance.", "recording"))
    movement = score_session(result, {f["rep_id"] for c in criteria
                                     for f in c["rep_findings"] if f["verdict"] == "does_not_meet"})
    # Scores and validated reference verdicts are intentionally separate.
    # The score can provide a useful MVP result even when the full reference
    # assessment is skipped, but it cannot override a validated fault.
    # Group repeated advice by criterion instead of flooding the report
    # with the same cue for every rep. Per-rep numeric details remain in
    # movement_score.repetitions.
    grouped = defaultdict(list)
    for r in movement["repetitions"]:
        for c in r["checks"]:
            if c["status"] in ("review", "in_target", "estimated_only"):
                grouped[(c["id"], c["status"])].append((r["rep_id"], c))
    movement_notes = []
    for (cid, state), items in grouped.items():
        c = items[0][1]
        labels = ", ".join(str(rid) for rid, _ in items)
        links = [{"rep_id": rid, "seconds": ck["seconds"]} for rid, ck in items if ck["seconds"] is not None]
        refs = next((x["citations"] for x in criteria if x["id"] == cid), [])
        if state == "in_target":
            text = f"Within the provisional movement target in rep(s) {labels}. Not a confirmed reference verdict."
            strengths.append(card(c["title"], text, "movement", links, refs, cid))
        else:
            text = f"Rep(s) {labels}: " + c["detail"] + " " + c["suggestion"]
            movement_notes.append(card(c["title"], text, "review", links, refs, cid))
    # Actual threshold deviations come before an unverified plate estimate.
    movement_notes.sort(key=lambda n: "unverified estimate" in n["text"])
    if movement["status"] == "passed" and not fails and not (tone == "positive"):
        headline, tone, summary = "Good movement on the MVP checks", "positive", movement["message"]
    elif movement["status"] == "needs_review" and not fails:
        headline, tone, summary = "A few movements to review", "attention", movement["message"]
    cues = movement_notes + cues
    next_set = (priorities[0] if priorities else cues[0])["text"]
    return {"version": "1.1", "movement_score": movement, "headline": headline, "tone": tone, "summary": summary,
            "repetitions": len(reps), "supported_repetitions": len(good),
            "checks": {"meets": meets, "needs_attention": fails, "unconfirmed": total - assessed,
                       "total": total, "coverage": round(coverage, 4),
                       "pass_rate": round(pass_rate, 4) if pass_rate is not None else None},
            "strengths": strengths, "priorities": priorities, "review_cues": cues,
            "next_set": next_set, "criteria": criteria, "consistency": consistency,
            "thresholds": {"timing_spread_percent": TEMPO_SPREAD_LIMIT*100,
                           "bottom_angle_spread_degrees": ANGLE_SPREAD_LIMIT,
                           "min_torso_coverage_percent": MIN_TORSO_COVERAGE,
                           "min_form_coverage_percent": MIN_FORM_COVERAGE*100,
                           "min_form_pass_percent": MIN_FORM_PASS_RATE*100,
                           "min_distinct_checks": MIN_DISTINCT_FORM_CHECKS},
            "limitations": "This is a low-bar squat video review, not a safety certification. Unconfirmed checks are neither passes nor failures. Movement-score and consistency thresholds are provisional product heuristics, not reference-defined technique standards."}
