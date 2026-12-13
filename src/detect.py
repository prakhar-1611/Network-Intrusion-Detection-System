"""Automated detection: score flows with no manual row picking.

Four ways in, one alert format out:

    # score a CICFlowMeter CSV (CIC-IDS-2017 or python-cicflowmeter columns)
    python src/detect.py score --input flows.csv

    # score a packet capture (flows are extracted with the cicflowmeter package)
    python src/detect.py score --input samples/demo_traffic.pcap

    # watch a folder and score every new .csv / .pcap dropped into it
    python src/detect.py watch --dir inbox/

    # sniff a live interface and score flows as they finish (needs root/admin)
    sudo python src/detect.py live --iface eth0

Every scored flow is appended to alerts/alerts.csv (prediction, confidence,
severity, IPs/ports when known, and the model's input features so the
dashboard can explain any alert with SHAP). The dashboard's alert feed tails
that file.
"""
import argparse
import glob
import os
import shutil
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flows import to_model_frame  # noqa: E402
from severity import SEVERITY_RANK, normalize_label, severity_for  # noqa: E402

DEFAULT_ALERTS = os.path.join("alerts", "alerts.csv")
MODEL_CANDIDATES = [
    "models/xgb_multiclass.joblib",
    "models/rf_multiclass.joblib",
    "models/xgb_binary.joblib",
    "models/rf_binary.joblib",
]

# extra columns the detector adds in front of the features
RESULT_COLUMNS = ["scored_at", "source", "Prediction", "Confidence",
                  "Severity", "True Label"]


def find_default_model(root: str = ".") -> str | None:
    """First trained model that exists, preferring XGBoost (best macro F1)."""
    for rel in MODEL_CANDIDATES:
        path = os.path.join(root, rel)
        if os.path.exists(path):
            return path
    return None


def test_split_for(model_path: str) -> str:
    return model_path.replace(".joblib", "_test_split.joblib")


class Detector:
    """Wraps a saved model bundle from train.py and scores flow tables."""

    def __init__(self, model_path: str):
        bundle = joblib.load(model_path)
        self.model_path = model_path
        self.model = bundle["model"]
        self.label_encoder = bundle["label_encoder"]
        self.feature_cols = list(bundle["feature_cols"])
        self.classes = [normalize_label(c) for c in self.label_encoder.classes_]

    def score(self, flows: pd.DataFrame, source: str = "") -> tuple[pd.DataFrame, dict]:
        """Score every row of a flow table. Returns (results, stats)."""
        X, meta, labels, coverage = to_model_frame(flows, self.feature_cols)
        start = time.perf_counter()
        if len(X):
            values = X.to_numpy()
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(values)
                pred_idx = proba.argmax(axis=1)
                confidence = proba[np.arange(len(pred_idx)), pred_idx]
            else:
                pred_idx = self.model.predict(values)
                confidence = np.full(len(pred_idx), np.nan)
        else:
            pred_idx, confidence = np.array([], dtype=int), np.array([])
        elapsed = time.perf_counter() - start

        preds = [self.classes[i] for i in pred_idx]
        results = pd.DataFrame({
            "scored_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "Prediction": preds,
            "Confidence": np.round(confidence, 4),
            "Severity": [severity_for(p) for p in preds],
            "True Label": labels.values if labels is not None else "",
        })
        results = pd.concat([results, meta.reset_index(drop=True),
                             X.reset_index(drop=True)], axis=1)
        # one copy per column name, the feature table can repeat meta columns
        # like Destination Port
        results = results.loc[:, ~results.columns.duplicated()]

        stats = {
            "flows": len(X),
            "alerts": int((results["Prediction"] != "BENIGN").sum()),
            "seconds": elapsed,
            "flows_per_sec": len(X) / elapsed if elapsed > 0 else float("inf"),
            "feature_coverage": coverage,
        }
        return results, stats


def summarize(results: pd.DataFrame, stats: dict, source: str):
    cov = stats["feature_coverage"]
    print(f"[{source}] scored {stats['flows']:,} flows in {stats['seconds'] * 1000:.0f} ms "
          f"({stats['flows_per_sec']:,.0f} flows/s), "
          f"features matched {cov['found']}/{cov['expected']}")
    if cov["missing"]:
        print(f"  warning: {len(cov['missing'])} model features missing from input, "
              f"filled with 0: {', '.join(cov['missing'][:6])}"
              f"{' ...' if len(cov['missing']) > 6 else ''}")
    attacks = results[results["Prediction"] != "BENIGN"]
    if attacks.empty:
        print("  no attacks detected")
        return
    ranked = (attacks.assign(rank=attacks["Severity"].map(SEVERITY_RANK))
              .groupby(["Prediction", "Severity", "rank"]).size()
              .reset_index(name="flows").sort_values(["rank", "flows"], ascending=[True, False]))
    for _, r in ranked.iterrows():
        print(f"  {r['Severity']:<9} {r['Prediction']:<28} {r['flows']:>7,} flows")


def append_alerts(results: pd.DataFrame, alerts_path: str):
    """Append scored flows to the alerts file the dashboard tails."""
    if results.empty:
        return
    os.makedirs(os.path.dirname(alerts_path) or ".", exist_ok=True)
    write_header = not os.path.exists(alerts_path) or os.path.getsize(alerts_path) == 0
    results.to_csv(alerts_path, mode="a", header=write_header, index=False)


# --------------------------------------------------------------------------- #
# packet capture -> flows, using the python port of CICFlowMeter
# --------------------------------------------------------------------------- #

def _make_flow_session(idle_timeout: float, active_timeout: float):
    """A cicflowmeter FlowSession that hands finished flows to us instead of
    writing them to a file, with configurable timeouts.

    The package's own session only releases a flow after 240s idle, which is
    far too slow for a live alert feed.
    """
    from cicflowmeter.flow_session import FlowSession

    class CollectingSession(FlowSession):
        def __init__(self):
            super().__init__(output_mode="csv", output=os.devnull)
            self.finished = []

        def garbage_collect(self, latest_time) -> None:
            with self._lock:
                items = list(self.flows.items())
            for key, flow in items:
                if latest_time is not None:
                    idle = latest_time - flow.latest_timestamp
                    if idle < idle_timeout and flow.duration < active_timeout:
                        continue
                with self._lock:
                    if self.flows.pop(key, None) is None:
                        continue
                self.finished.append(flow.get_data())

        def flush_flows(self):
            self.garbage_collect(None)

        def drain(self) -> list:
            with self._lock:
                out, self.finished = self.finished, []
            return out

    return CollectingSession()


def pcap_to_flows(pcap_path: str, idle_timeout: float = 120.0,
                  active_timeout: float = 1800.0) -> pd.DataFrame:
    """Extract CICFlowMeter-style flow features from a .pcap/.pcapng file."""
    from scapy.layers.inet import IP
    from scapy.utils import PcapReader

    session = _make_flow_session(idle_timeout, active_timeout)
    # reading packets directly (instead of scapy's sniff(offline=..., filter=...))
    # avoids needing libpcap/tcpdump just to read a file. the session itself
    # skips anything that isn't TCP or UDP
    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            if IP in pkt:
                session.process(pkt)
    session.flush_flows()
    return pd.DataFrame(session.drain())


def load_input(path: str) -> pd.DataFrame:
    if path.lower().endswith((".pcap", ".pcapng", ".cap")):
        return pcap_to_flows(path)
    return pd.read_csv(path, low_memory=False, encoding="latin1")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_score(args):
    det = Detector(args.model)
    flows = load_input(args.input)
    results, stats = det.score(flows, source=os.path.basename(args.input))
    summarize(results, stats, os.path.basename(args.input))
    append_alerts(results, args.alerts)
    print(f"Appended {len(results):,} scored flows to {args.alerts}")
    return results, stats


def cmd_watch(args):
    det = Detector(args.model)
    done_dir = os.path.join(args.dir, "processed")
    os.makedirs(done_dir, exist_ok=True)
    print(f"Watching {args.dir}/ for .csv and .pcap files (Ctrl+C to stop). "
          f"Alerts -> {args.alerts}")
    patterns = ("*.csv", "*.pcap", "*.pcapng")
    try:
        while True:
            paths = sorted(p for pat in patterns for p in glob.glob(os.path.join(args.dir, pat)))
            for path in paths:
                # skip files still being written: wait until the size settles
                size = os.path.getsize(path)
                time.sleep(0.5)
                if os.path.getsize(path) != size:
                    continue
                try:
                    results, stats = det.score(load_input(path), source=os.path.basename(path))
                    summarize(results, stats, os.path.basename(path))
                    append_alerts(results, args.alerts)
                except Exception as e:  # keep watching even if one file is bad
                    print(f"[{os.path.basename(path)}] failed: {e}")
                shutil.move(path, os.path.join(done_dir, os.path.basename(path)))
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopped watching.")


def cmd_live(args):
    from scapy.sendrecv import AsyncSniffer

    det = Detector(args.model)
    session = _make_flow_session(args.idle_timeout, args.active_timeout)
    # a BPF filter needs libpcap; without one, the session still ignores
    # anything that isn't TCP/UDP, it just sees more packets first
    sniffer = AsyncSniffer(iface=args.iface, filter=args.bpf, store=False,
                           lfilter=lambda p: p.haslayer("IP"), prn=session.process)
    sniffer.start()
    print(f"Capturing on {args.iface or 'default interface'}; a flow is scored once it has "
          f"been idle {args.idle_timeout:g}s. Alerts -> {args.alerts} (Ctrl+C to stop)")

    stop = threading.Event()
    try:
        while not stop.is_set():
            time.sleep(args.interval)
            session.garbage_collect(time.time())
            batch = session.drain()
            if batch:
                results, stats = det.score(pd.DataFrame(batch), source=f"live:{args.iface or 'default'}")
                summarize(results, stats, "live")
                append_alerts(results, args.alerts)
    except KeyboardInterrupt:
        print("Stopping capture...")
    finally:
        sniffer.stop()
        session.flush_flows()
        batch = session.drain()
        if batch:
            results, _ = det.score(pd.DataFrame(batch), source=f"live:{args.iface or 'default'}")
            append_alerts(results, args.alerts)


def build_parser():
    parser = argparse.ArgumentParser(description="Automated NIDS detection")
    parser.add_argument("--model", default=None,
                        help="Model bundle from train.py (default: first of "
                             + ", ".join(MODEL_CANDIDATES) + ")")
    parser.add_argument("--alerts", default=DEFAULT_ALERTS,
                        help="CSV that scored flows are appended to")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("score", help="score one CSV or PCAP file")
    p.add_argument("--input", required=True)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("watch", help="score every new file dropped in a folder")
    p.add_argument("--dir", default="inbox")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--once", action="store_true", help="process what's there and exit")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("live", help="sniff an interface and score flows as they finish")
    p.add_argument("--iface", default=None, help="interface name, e.g. eth0, en0, Wi-Fi")
    p.add_argument("--bpf", default=None,
                   help='optional BPF capture filter (needs libpcap), e.g. "tcp or udp"')
    p.add_argument("--idle_timeout", type=float, default=15.0,
                   help="seconds of silence before a flow is considered finished")
    p.add_argument("--active_timeout", type=float, default=120.0,
                   help="long flows are cut and scored after this many seconds")
    p.add_argument("--interval", type=float, default=2.0)
    p.set_defaults(func=cmd_live)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.model is None:
        args.model = find_default_model()
        if args.model is None:
            sys.exit("No trained model found in models/. Run src/train.py first "
                     "or pass --model.")
    return args.func(args)


if __name__ == "__main__":
    main()
