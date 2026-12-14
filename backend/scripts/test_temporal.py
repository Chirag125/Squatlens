import json

from pathlib import Path

from analysis.temporal_analysis import analyze_temporal


ROOT = Path(__file__).resolve().parents[2]


def main():

    out = ROOT / "outputs"

    pose = json.loads(
        (out / "pose_data.json").read_text(
            encoding="utf-8"
        )
    )

    evidence = json.loads(
        (out / "evidence.json").read_text(
            encoding="utf-8"
        )
    )

    result = analyze_temporal(
        pose,
        evidence
    )

    for rep in result["repetitions"]:

        print(
            "Repetition",
            rep["rep_id"]
        )

        print(
            json.dumps(
                rep["temporal"],
                indent=2,
                allow_nan=False
            )
        )

    path = out / "evidence_enriched.json"

    path.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("Saved:", path)


if __name__ == "__main__":
    main()