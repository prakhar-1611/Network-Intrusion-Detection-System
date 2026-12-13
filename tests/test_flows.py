import numpy as np
import pandas as pd

from flows import CIC2017_FEATURES, CICFLOWMETER_PY_TO_CIC2017, to_model_frame


def test_python_cicflowmeter_covers_every_training_feature(demo_flows):
    X, meta, labels, coverage = to_model_frame(demo_flows, CIC2017_FEATURES)
    assert coverage["missing"] == []
    assert list(X.columns) == CIC2017_FEATURES
    assert {"Source IP", "Destination IP", "Destination Port"} <= set(meta.columns)
    assert labels is None
    assert np.isfinite(X.to_numpy()).all()


def test_times_are_converted_to_microseconds():
    raw = pd.DataFrame({k: [0.0] for k in CICFLOWMETER_PY_TO_CIC2017})
    raw["flow_duration"] = [1.5]          # seconds in python cicflowmeter
    raw["fwd_iat_max"] = [0.25]
    raw["flow_byts_s"] = [1000.0]         # rates stay per second
    X, *_ = to_model_frame(raw, CIC2017_FEATURES)
    assert X.loc[0, "Flow Duration"] == 1.5e6
    assert X.loc[0, "Fwd IAT Max"] == 0.25e6
    assert X.loc[0, "Flow Bytes/s"] == 1000.0
    assert X.loc[0, "Fwd Header Length.1"] == X.loc[0, "Fwd Header Length"]


def test_cic2017_csv_with_missing_and_infinite_values():
    raw = pd.DataFrame({" Flow Duration": [5, 7], " Flow Bytes/s": [np.inf, 3.0],
                        " Label": ["BENIGN", "Web Attack \x96 XSS"]})
    X, _, labels, coverage = to_model_frame(raw, CIC2017_FEATURES)
    assert coverage["found"] == 2 and len(coverage["missing"]) == 76
    assert X.loc[0, "Flow Bytes/s"] == 0.0
    assert list(labels) == ["BENIGN", "Web Attack - XSS"]
