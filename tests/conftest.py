"""Shared fixtures. Everything runs on the bundled demo PCAP and a tiny model
trained on it, so the suite needs no dataset download."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

SAMPLE_PCAP = os.path.join(ROOT, "samples", "demo_traffic.pcap")
ATTACKER = "172.16.0.1"


@pytest.fixture(scope="session")
def demo_flows():
    from detect import pcap_to_flows
    return pcap_to_flows(SAMPLE_PCAP)


@pytest.fixture(scope="session")
def toy_model(tmp_path_factory, demo_flows):
    """A small XGBoost model in the same bundle format train.py writes,
    trained on flows from the demo PCAP labelled by who sent them."""
    from flows import CIC2017_FEATURES, standardize_columns
    from train import train_model

    df = standardize_columns(demo_flows)
    from_attacker = df["Source IP"].eq(ATTACKER) | df["Destination IP"].eq(ATTACKER)
    port = df["Destination Port"]
    label = np.select(
        [from_attacker & port.eq(80), from_attacker & port.eq(22), from_attacker],
        ["DoS Hulk", "SSH-Patator", "PortScan"], default="BENIGN")
    X = df[CIC2017_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
    rng = np.random.default_rng(0)
    big = pd.concat([X * rng.uniform(0.9, 1.1, size=X.shape) for _ in range(5)], ignore_index=True)
    big["Label"] = np.tile(label, 5)
    big["Label_Binary"] = np.where(big["Label"] == "BENIGN", "BENIGN", "ATTACK")

    model, le, feature_cols, (_, X_test, _, y_test) = train_model(big, "Label", "xgb")
    out = tmp_path_factory.mktemp("models")
    path = str(out / "xgb_multiclass.joblib")
    joblib.dump({"model": model, "label_encoder": le, "feature_cols": feature_cols,
                 "target_col": "Label"}, path)
    joblib.dump({"X_test": X_test, "y_test": y_test},
                str(out / "xgb_multiclass_test_split.joblib"))
    return path
