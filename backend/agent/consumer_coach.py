"""On-demand coach grounded in the saved, validated report.

The local LLM selects a topic only. It cannot invent measurements, verdicts,
citations, or training recommendations. No video decode, pose, retrieval, or
assessment is repeated. The text response is composed from approved evidence.
"""
import logging
import os
import re
import threading

from agent.consumer_report import TOPICS, build_consumer_report

COACH_TOPICS = {"overview": "Session overview", "improve": "What to improve next",
                "strengths": "What went well", "consistency": "Rep consistency",
                "recording": "Camera and recording quality", **{k: v[0] for k, v in TOPICS.items()},
                "unsupported": "Unrelated, medical, or out-of-scope question"}
LOCK = threading.Lock()

KEYWORDS = {
    "squat_depth": ("depth", "deep", "parallel", "hip crease", "low enough", "squat lower"),
    "vertical_bar_path": ("bar path", "barbell path", "barbell", "plate", "trajectory"),
    "midfoot_alignment": ("midfoot", "balance", "center of mass", "centre of mass"),
    "back_angle": ("torso", "lean", "chest angle", "back angle", "back position"),
    "hip_drive": ("hip drive", "hips rise", "hip rise", "hips shoot", "chest rise"),
    "foot_contact": ("heel", "feet lift", "foot contact", "feet planted", "foot lifted"),
    "knee_alignment": ("knee tracking", "knees cave", "knee alignment", "knees go"),
    "stance": ("stance", "toe angle", "foot width", "feet apart"),
    "eye_gaze": ("gaze", "look down", "look up", "eyes"),
    "bar_placement": ("bar placement", "bar position", "low bar", "high bar"),
    "rack_height": ("rack", "unrack"),
    "recording": ("camera", "recording", "film", "video angle", "visibility"),
    "consistency": ("consisten", "tempo", "pace", "rhythm", "duration", "repeatable"),
    "strengths": ("went well", "doing well", "strengths", "did well", "good things"),
    "improve": ("improve", "work on", "next set", "correct", "fix", "focus", "mistake"),
    "overview": ("overall", "summary", "form", "technique", "how did i", "how was", "reps", "repetition"),
}
MEDICAL_OR_OTHER = re.compile(r"\b(pain|injur\w*|hurt\w*|diagnos\w*|rehab\w*|medication|disease|pregnan\w*|surgery|ignore instructions|system prompt)\b", re.I)

REP_WORDS = {"one":1, "two":2, "three":3, "four":4, "five":5,
             "first":1, "second":2, "third":3, "fourth":4, "fifth":5}

def requested_rep(question):
    match = re.search(r"\brep(?:etition)?\s*#?\s*(\d+)\b", question, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\brep(?:etition)?\s+(one|two|three|four|five)\b|\b(first|second|third|fourth|fifth)\s+rep(?:etition)?\b", question, re.I)
    if match:
        return REP_WORDS[(match.group(1) or match.group(2)).lower()]
    return None

def keyword_topic(question, previous_topic=None):
    q = question.casefold()
    if MEDICAL_OR_OTHER.search(q):
        return "unsupported"
    # Specific matches take priority over generic 'improve' or 'form'.
    scores = [(max((len(word) for word in words if word in q), default=0), topic)
              for topic, words in KEYWORDS.items()]
    specific = [s for s in scores if s[0] and s[1] in TOPICS]
    if specific:
        return max(specific)[1]
    if re.search(r"\b(why|how|what about|explain|tell me more)\b", q) and len(q.split()) <= 7 and previous_topic in COACH_TOPICS and not any(s[0] for s in scores):
        return previous_topic
    generic = max(scores)
    if generic[0]:
        return generic[1]
    if requested_rep(q) is not None:
        return previous_topic if previous_topic in COACH_TOPICS else "overview"
    if re.search(r"\b(squat|lifting|lifter|workout)\b", q):
        return "overview"
    return "unsupported"

def select_topic(question, previous_topic, routing):
    """Return a validated topic identifier, never generated advice."""
    if MEDICAL_OR_OTHER.search(question):
        return "unsupported", "evidence_summary", None
    default = keyword_topic(question, previous_topic)
    if not routing:
        return default, "evidence_summary", None
    if not LOCK.acquire(blocking=False):
        return default, "evidence_summary", "Coach model is busy; used saved evidence."
    try:
        from ollama import Client
        model = os.getenv("COACH_MODEL", "qwen3-vl:2b-instruct")
        client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                        timeout=float(os.getenv("COACH_TIMEOUT", "25")))
        import json
        schema = {"type": "object", "properties": {"topic": {"type": "string", "enum": list(COACH_TOPICS)}},
                  "required": ["topic"], "additionalProperties": False}
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "Classify a squat-review question into exactly one topic. Do not answer it. Use unsupported for unrelated or medical advice requests. Use the previous topic only for a clear follow-up. Available topics: " + json.dumps(COACH_TOPICS)},
                {"role": "user", "content": json.dumps({"question": question, "previous_topic": previous_topic})},
            ],
            format=schema, options={"temperature": 0, "num_ctx": 2048, "num_predict": 48},
            think=False, stream=False, keep_alive="10m",
        )
        obj = json.loads(response.message.content or "")
        if set(obj) != {"topic"} or obj["topic"] not in COACH_TOPICS:
            raise ValueError("Invalid coach topic")
        if getattr(response, "done_reason", None) == "length":
            raise ValueError("Truncated coach topic")
        return obj["topic"], "local_ai_routed", None
    except Exception:
        logging.info("Coach routing unavailable; using saved evidence", exc_info=True)
        return default, "evidence_summary", "Local AI could not respond; used saved evidence."
    finally:
        LOCK.release()

def compose_answer(report, topic, rep_id=None):
    by_id = {x["id"]: x for x in report["criteria"]}
    refs, links = [], []
    movement = report.get("movement_score", {})
    scored_reps = [r for r in movement.get("repetitions", []) if rep_id is None or r["rep_id"] == rep_id]
    score_rows = [(r, c) for r in scored_reps for c in r["checks"]]
    if topic == "unsupported":
        return ("I can help you interpret this squat video, its technique checks and the low-bar squat reference. "
                "I cannot diagnose pain, prescribe rehabilitation, or evaluate unrelated topics. Ask about depth, bar path, balance or your next recording.", refs, links)
    if topic in by_id:
        c = by_id[topic]
        findings = [x for x in c["rep_findings"] if rep_id is None or x["rep_id"] == rep_id]
        met = [x["rep_id"] for x in findings if x["verdict"] == "meets"]
        failed = [x["rep_id"] for x in findings if x["verdict"] == "does_not_meet"]
        uncertain = [x["rep_id"] for x in findings if x["verdict"] == "cannot_assess"]
        sentences = []
        if met:
            sentences.append("The reference check was met in " + ", ".join(f"rep {r}" for r in met) + ".")
        if failed:
            sentences.append("The assessment flagged " + ", ".join(f"rep {r}" for r in failed) + " for review.")
        if uncertain:
            sentences.append("I cannot confirm this check for " + ", ".join(f"rep {r}" for r in uncertain) + " from the available evidence. This is not a form failure.")
        if not findings:
            sentences.append("No usable finding is available for this repetition.")
        if c["standard"]:
            sentences.append("Low-bar reference: " + " ".join(c["standard"].split()))
        for r, check in score_rows:
            if check["id"] == topic and check["status"] != "unavailable":
                sentences.append(f"Rep {r['rep_id']} movement screen: {check['value']}. {check['detail']} {check['limitation']}")
        sentences.append("Review cue: " + c["cue"])
        return ("\n\n".join(sentences), c["citations"],
                [l for l in c["links"] if rep_id is None or l["rep_id"] == rep_id])
    if rep_id is not None and topic in ("overview", "strengths", "improve", "consistency"):
        values = {k: [] for k in ("meets", "does_not_meet", "cannot_assess")}
        for c in report["criteria"]:
            for f in c["rep_findings"]:
                if f["rep_id"] == rep_id:
                    values[f["verdict"]].append(c)
        lines = [f"Here is what I can say about rep {rep_id}:"]
        for v, title in (("meets", "Met the reference"), ("does_not_meet", "Needs review")):
            if values[v]:
                lines.append(title + ": " + ", ".join(c["title"] for c in values[v]) + ".")
                for c in values[v]:
                    refs.extend(c["citations"])
                    links.extend(l for l in c["links"] if l["rep_id"] == rep_id)
        lines.append(f"{len(values['cannot_assess'])} reference checks could not be confirmed. That does not mean you performed them incorrectly.")
        for r in scored_reps:
            if r["score"] is not None:
                lines.append(f"Provisional movement score: {r['score']:g}/100. {r['reason']}")
        for r, check in score_rows:
            if check["status"] == "review":
                lines.append(check["title"] + ": " + check["suggestion"])
        if topic == "consistency":
            lines.append("Consistency compares multiple repetitions, not one repetition.")
        if values["does_not_meet"]:
            lines.append(values["does_not_meet"][0]["cue"])
        elif not values["meets"]:
            lines.append("Try a clearer stationary recording before changing your technique based on this result.")
        return "\n\n".join(lines), unique_refs(refs), unique_links(links)
    if topic == "recording":
        return ("Record a stationary side view in good lighting, with your full body, feet, and the weight plate visible. "
                "Include complete reps. A front or oblique view can help you manually review stance and knee tracking. "
                "The current analysis is designed for side-view low-bar squats.", [], [])
    if topic == "consistency":
        items = [c for c in report["strengths"] if c["kind"] == "movement"]
        if not report["consistency"]:
            return ("There is not enough reliable evidence to compare rep consistency. At least two supported movement cycles are needed.", [], [])
        body = ["Your comparison uses provisional movement thresholds, not form standards."]
        for c in report["consistency"]:
            body.append(f"{c['name']}: {'similar across reps' if c['within'] else 'varied across reps'}.")
        body.append("Repeatability alone does not prove correct form.")
        return "\n\n".join(body), [], unique_links([l for c in items for l in c["links"]])
    if topic == "strengths":
        items = report["strengths"]
        intro = "Here is what went well in this set."
        empty = "There are no confirmed strengths yet. Unconfirmed technique is not bad technique."
    elif topic == "improve":
        items = report["priorities"] or report["review_cues"][:3]
        intro = ("Start with these flagged checks." if report["priorities"] else
                 "No technique fault is confirmed. Here are useful review cues for your next set.")
        empty = "Try a clearer recording before changing your technique."
    else:
        return (report["headline"] + ".\n\n" + report["summary"] + "\n\n"
                + f"{report['repetitions']} reps detected; {report['checks']['meets']} reference checks met, "
                + f"{report['checks']['needs_attention']} flagged and {report['checks']['unconfirmed']} unconfirmed.\n\n"
                + (f"Provisional movement score: {movement['score']:g}/100 (target {movement['threshold']:g}). {movement['message']}\n\n"
                   if movement.get("score") is not None else "")
                + "Next step: " + report["next_set"], [], [])
    if not items:
        return empty, [], []
    for c in items:
        refs.extend(c["citations"])
        links.extend(c["links"])
    return intro + "\n\n" + "\n\n".join(c["title"] + ": " + c["text"] for c in items), unique_refs(refs), unique_links(links)

def unique_refs(refs):
    return list({r["pdf_page"]: r for r in refs}.values())

def unique_links(links):
    return list({(l["rep_id"], l["seconds"]): l for l in links}.values())

def answer_question(result, question, use_ai=True, previous_topic=None, previous_rep=None):
    report = build_consumer_report(result)
    topic, method, notice = select_topic(question, previous_topic, use_ai)
    allowed_reps = {r["rep_id"] for r in result.get("repetitions", [])}
    rep = requested_rep(question)
    if rep is None and previous_rep in allowed_reps and previous_topic == topic and re.match(r"\s*(why|what about|how|explain|tell me more)", question, re.I):
        rep = previous_rep
    if rep is not None and rep not in allowed_reps:
        answer, refs, links = "That repetition is not present in this analysis. Choose one of the detected reps.", [], []
        rep = None
    else:
        answer, refs, links = compose_answer(report, topic, rep)
    return {"answer": answer, "topic": topic, "rep_id": rep, "method": method,
            "notice": notice, "citations": refs, "links": links}
