import os
import shutil

import pandas as pd

import detect
from conftest import ATTACKER, SAMPLE_PCAP


def test_pcap_is_split_into_flows(demo_flows):
    assert len(demo_flows) > 500
    assert (demo_flows["src_ip"] == ATTACKER).sum() > 400


def test_detector_scores_every_flow(toy_model, demo_flows):
    det = detect.Detector(toy_model)
    results, stats = det.score(demo_flows, source="test")
    assert len(results) == len(demo_flows) == stats["flows"]
    assert stats["feature_coverage"]["found"] == 78
    assert results["Confidence"].between(0, 1).all()
    assert set(results["Prediction"]) <= set(det.classes)
    assert (results["Severity"] != "Unknown").all()
    scan = results[(results["Source IP"] == ATTACKER) & ~results["Destination Port"].isin([22, 80])]
    assert (scan["Prediction"] == "PortScan").mean() > 0.9


def test_score_command_appends_alerts(toy_model, demo_flows, tmp_path):
    alerts = tmp_path / "alerts.csv"
    for _ in range(2):
        detect.main(["--model", toy_model, "--alerts", str(alerts), "score", "--input", SAMPLE_PCAP])
    df = pd.read_csv(alerts)
    assert len(df) == 2 * len(demo_flows)  # second run appends, header written once
    assert {"Prediction", "Severity", "Confidence", "Flow Duration"} <= set(df.columns)


def test_watch_scores_and_moves_new_files(toy_model, demo_flows, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    demo_flows.head(50).to_csv(inbox / "flows.csv", index=False)
    shutil.copy(SAMPLE_PCAP, inbox / "capture.pcap")
    alerts = tmp_path / "alerts.csv"
    detect.main(["--model", toy_model, "--alerts", str(alerts), "watch", "--dir", str(inbox), "--once"])
    assert sorted(os.listdir(inbox / "processed")) == ["capture.pcap", "flows.csv"]
    assert len(pd.read_csv(alerts)) == 50 + len(demo_flows)


def test_live_session_releases_idle_flows():
    """The live path: packets go into the session as they're sniffed and a
    flow is released once it has been idle for idle_timeout seconds."""
    from scapy.layers.inet import IP
    from scapy.utils import PcapReader

    session = detect._make_flow_session(idle_timeout=5, active_timeout=120)
    with PcapReader(SAMPLE_PCAP) as reader:
        packets = [p for p in reader if IP in p]
    for p in packets[:200]:
        session.process(p)
    last = float(packets[199].time)
    session.garbage_collect(last + 1)
    early = len(session.drain())
    session.garbage_collect(last + 10)
    late = session.drain()
    assert late, "idle flows should be released after the timeout"
    assert "flow_duration" in late[0]
