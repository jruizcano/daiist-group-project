"""Reproduce the saved garment input-drift measurements locally."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import intake_agent
import listing_app
import main
import monitor
import pipeline


def image_features(inputs, vision):
    features = []
    for raw in inputs:
        uploads, *_ = pipeline.load_case(raw)
        state = intake_agent.Intake()
        listing_app.add_photos(state, uploads, vision, listing_app.DEFAULT_THRESHOLDS, lambda *_: None)
        confidences = [max(p["scores"]["front_back"].values()) for p in state.photos]
        features.append({"photo_count": len(confidences), "mean_side_confidence": np.mean(confidences)})
    return pd.DataFrame(features)


def verify():
    vision, _ = listing_app.models()
    ref = image_features(main.read_inputs(main.REFERENCE_INPUTS), vision)
    persisted = pd.read_csv(monitor.REFERENCE_FILE)
    pd.testing.assert_frame_equal(ref, persisted, rtol=0, atol=1e-5)
    results = []
    groups = {"normal": main.read_inputs(main.CASES, "normal"), "shifted": main.read_inputs(main.SHIFTED_INPUTS)}
    for group, inputs in groups.items():
        report = monitor.drift(ref, image_features(inputs, vision))
        report.insert(0, "input_group", group)
        report.insert(1, "n", len(inputs))
        results.append(report)
    measured = pd.concat(results, ignore_index=True)
    recorded = pd.read_csv(Path(__file__).with_name("drift_results.csv"))
    pd.testing.assert_frame_equal(measured, recorded, check_exact=False, atol=0.001, rtol=0)
    print(measured.to_string(index=False))
    if measured.loc[measured.input_group == "normal", "alert"].any() or not measured.loc[measured.input_group == "shifted", "alert"].any():
        raise SystemExit("Unexpected normal or shifted alert.")
    print("Verified saved reference features and drift measurements.")


if __name__ == "__main__":
    verify()
