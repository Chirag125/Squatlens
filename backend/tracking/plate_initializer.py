
import math

import numpy as np


class PlateInitializer:
    """
    Multi-frame plate hypothesis confirmation.

    Scores are heuristic ranking scores,
    not calibrated probabilities.
    """

    def __init__(
        self,
        min_hits=3,
        window_frames=20,
        min_score=0.55,
        radius_tolerance=0.20,
        min_margin=0.08,
    ):
        self.min_hits = min_hits
        self.window_frames = window_frames
        self.min_score = min_score
        self.radius_tolerance = radius_tolerance
        self.min_margin = min_margin

        self.hypotheses = []
        self.last_frame_id = None

    def reset(self):
        self.hypotheses.clear()
        self.last_frame_id = None

    def valid_candidate(self, candidate):
        try:
            x = float(candidate["x"])
            y = float(candidate["y"])
            radius = float(candidate["radius"])
            score = float(candidate["score"])

        except (KeyError, TypeError, ValueError):
            return False

        return (
            all(
                math.isfinite(v)
                for v in (x, y, radius, score)
            )
            and radius > 0
            and score >= self.min_score
        )

    def association_cost(
        self,
        candidate,
        hypothesis,
        frame_id,
    ):
        observations = hypothesis["observations"]

        previous = observations[-1]

        radius_reference = float(
            np.median([
                item["radius"]
                for item in observations
            ])
        )

        radius_error = abs(
            candidate["radius"]
            / radius_reference
            - 1.0
        )

        if radius_error > self.radius_tolerance:
            return None

        frame_gap = (
            frame_id - previous["frame_id"]
        )

        if frame_gap <= 0:
            return None

        displacement = math.hypot(
            candidate["x"] - previous["x"],
            candidate["y"] - previous["y"],
        )

        maximum_displacement = (
            radius_reference
            * min(1.5, 0.35 * frame_gap)
        )

        if displacement > maximum_displacement:
            return None

        return (
            radius_error
            + displacement / radius_reference
        )

    def prune(self, frame_id):
        active = []

        for hypothesis in self.hypotheses:
            observations = [
                item
                for item in hypothesis["observations"]
                if (
                    frame_id - item["frame_id"]
                    < self.window_frames
                )
            ]

            if observations:
                hypothesis["observations"] = (
                    observations
                )

                active.append(hypothesis)

        self.hypotheses = active

    def summarize(self, hypothesis):
        observations = hypothesis["observations"]

        radii = np.asarray([
            item["radius"]
            for item in observations
        ])

        scores = np.asarray([
            item["score"]
            for item in observations
        ])

        edge_scores = np.asarray([
            item.get("edge_support", 0.0)
            for item in observations
        ])

        hits = len(observations)

        median_radius = float(np.median(radii))

        radius_cv = float(
            np.std(radii) / np.mean(radii)
        )

        consistency = max(
            0.0,
            1.0 - radius_cv
        )

        support = min(
            hits / self.min_hits,
            1.0,
        )

        score = (
            0.45 * float(np.mean(scores))
            + 0.20 * consistency
            + 0.20 * support
            + 0.15 * float(np.mean(edge_scores))
        )

        return {
            "hits": hits,
            "median_radius": median_radius,
            "radius_cv": radius_cv,
            "mean_detector_score": float(
                np.mean(scores)
            ),
            "mean_edge_support": float(
                np.mean(edge_scores)
            ),
            "hypothesis_score": score,
            "latest": observations[-1],
        }

    def update(self, candidates, frame_id):
        if (
            self.last_frame_id is not None
            and frame_id <= self.last_frame_id
        ):
            raise ValueError(
                "Frame IDs must increase"
            )

        self.last_frame_id = frame_id

        self.prune(frame_id)

        candidates = [
            candidate
            for candidate in candidates
            if self.valid_candidate(candidate)
        ]

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        matched = set()

        for candidate in candidates:
            observation = {
                **candidate,
                "frame_id": frame_id,
            }

            associations = []

            for index, hypothesis in enumerate(
                self.hypotheses
            ):
                if index in matched:
                    continue

                cost = self.association_cost(
                    candidate,
                    hypothesis,
                    frame_id,
                )

                if cost is not None:
                    associations.append(
                        (cost, index)
                    )

            if associations:
                _, index = min(associations)

                self.hypotheses[index][
                    "observations"
                ].append(observation)

                matched.add(index)

            else:
                self.hypotheses.append({
                    "observations": [observation]
                })

                matched.add(
                    len(self.hypotheses) - 1
                )

        summaries = [
            self.summarize(hypothesis)
            for hypothesis in self.hypotheses
        ]

        eligible = [
            item
            for item in summaries
            if (
                item["hits"] >= self.min_hits
                and item["latest"]["frame_id"]
                == frame_id
            )
        ]

        eligible.sort(
            key=lambda item: item[
                "hypothesis_score"
            ],
            reverse=True,
        )

        if not eligible:
            return {
                "status": "unconfirmed",
                "candidate": None,
                "reason": "insufficient_support",
                "hypotheses": summaries,
            }

        best = eligible[0]

        if len(eligible) > 1:
            margin = (
                best["hypothesis_score"]
                - eligible[1]["hypothesis_score"]
            )

            if margin < self.min_margin:
                return {
                    "status": "unconfirmed",
                    "candidate": None,
                    "reason": "ambiguous_hypotheses",
                    "hypotheses": summaries,
                }

        return {
            "status": "confirmed",
            "candidate": best["latest"].copy(),
            "radius_anchor": best["median_radius"],
            "confirmation_hits": best["hits"],
            "hypothesis_score": best[
                "hypothesis_score"
            ],
            "reason": "multi_frame_support",
            "hypotheses": summaries,
        }
