"""One-command launcher for the NIDS demo.

    python demo.py                      # open the alert console
    python demo.py --watch              # + score any CSV/PCAP dropped into inbox/
    sudo python demo.py --live eth0     # + live capture on an interface (root/admin)

The dashboard opens in your browser. Pick a traffic source in the sidebar:
"Replay CIC-IDS-2017 test traffic" works with nothing but a trained model,
"Replay sample PCAP" runs the bundled capture through the full
packets -> flows -> model pipeline, and "Live: detector output" shows what the
--watch / --live detector is finding right now.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--watch", action="store_true",
                        help="also run the folder watcher on inbox/")
    parser.add_argument("--live", metavar="IFACE", default=None,
                        help="also capture live traffic on this interface (needs root/admin)")
    parser.add_argument("--port", default="8501")
    args = parser.parse_args()

    os.chdir(ROOT)  # streamlit reads .streamlit/config.toml from here

    from detect import find_default_model
    if find_default_model(ROOT) is None:
        sys.exit(
            "No trained model in models/. Train one first (about 10 minutes on the full dataset):\n"
            "  python src/preprocess.py --raw_dir data/raw\n"
            "  python src/train.py --target multiclass --model xgb"
        )

    procs = []
    detect = [sys.executable, os.path.join("src", "detect.py")]
    if args.watch:
        os.makedirs("inbox", exist_ok=True)
        procs.append(subprocess.Popen(detect + ["watch", "--dir", "inbox"]))
        print("Watcher running: drop .csv or .pcap files into inbox/")
    if args.live:
        procs.append(subprocess.Popen(detect + ["live", "--iface", args.live]))
        print(f"Live capture running on {args.live}")

    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", os.path.join("app", "dashboard.py"),
                        "--server.port", args.port])
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
