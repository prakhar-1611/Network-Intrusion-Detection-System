"""Turn flow records from different extractors into the exact feature table the
model was trained on.

The model expects the 78 CIC-IDS-2017 columns (as written by the Java
CICFlowMeter that built the dataset). Live capture and PCAP conversion in this
repo use the Python port of CICFlowMeter (`pip install cicflowmeter`), which
writes snake_case column names and measures time in seconds instead of
microseconds. This module maps both formats onto the training columns and
reports how many of the model's features were actually found.
"""
import numpy as np
import pandas as pd

from severity import normalize_label

# the 78 feature columns of the CIC-IDS-2017 CSVs, in file order, after
# preprocess.py strips the spaces. the header repeats "Fwd Header Length",
# which pandas loads the second time as "Fwd Header Length.1"
CIC2017_FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Header Length.1", "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# python cicflowmeter column -> CIC-IDS-2017 column
CICFLOWMETER_PY_TO_CIC2017 = {
    "dst_port": "Destination Port",
    "flow_duration": "Flow Duration",
    "tot_fwd_pkts": "Total Fwd Packets",
    "tot_bwd_pkts": "Total Backward Packets",
    "totlen_fwd_pkts": "Total Length of Fwd Packets",
    "totlen_bwd_pkts": "Total Length of Bwd Packets",
    "fwd_pkt_len_max": "Fwd Packet Length Max",
    "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean",
    "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max",
    "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean",
    "bwd_pkt_len_std": "Bwd Packet Length Std",
    "flow_byts_s": "Flow Bytes/s",
    "flow_pkts_s": "Flow Packets/s",
    "flow_iat_mean": "Flow IAT Mean",
    "flow_iat_std": "Flow IAT Std",
    "flow_iat_max": "Flow IAT Max",
    "flow_iat_min": "Flow IAT Min",
    "fwd_iat_tot": "Fwd IAT Total",
    "fwd_iat_mean": "Fwd IAT Mean",
    "fwd_iat_std": "Fwd IAT Std",
    "fwd_iat_max": "Fwd IAT Max",
    "fwd_iat_min": "Fwd IAT Min",
    "bwd_iat_tot": "Bwd IAT Total",
    "bwd_iat_mean": "Bwd IAT Mean",
    "bwd_iat_std": "Bwd IAT Std",
    "bwd_iat_max": "Bwd IAT Max",
    "bwd_iat_min": "Bwd IAT Min",
    "fwd_psh_flags": "Fwd PSH Flags",
    "bwd_psh_flags": "Bwd PSH Flags",
    "fwd_urg_flags": "Fwd URG Flags",
    "bwd_urg_flags": "Bwd URG Flags",
    "fwd_header_len": "Fwd Header Length",
    "bwd_header_len": "Bwd Header Length",
    "fwd_pkts_s": "Fwd Packets/s",
    "bwd_pkts_s": "Bwd Packets/s",
    "pkt_len_min": "Min Packet Length",
    "pkt_len_max": "Max Packet Length",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance",
    "fin_flag_cnt": "FIN Flag Count",
    "syn_flag_cnt": "SYN Flag Count",
    "rst_flag_cnt": "RST Flag Count",
    "psh_flag_cnt": "PSH Flag Count",
    "ack_flag_cnt": "ACK Flag Count",
    "urg_flag_cnt": "URG Flag Count",
    "cwr_flag_count": "CWE Flag Count",
    "ece_flag_cnt": "ECE Flag Count",
    "down_up_ratio": "Down/Up Ratio",
    "pkt_size_avg": "Average Packet Size",
    "fwd_seg_size_avg": "Avg Fwd Segment Size",
    "bwd_seg_size_avg": "Avg Bwd Segment Size",
    "fwd_byts_b_avg": "Fwd Avg Bytes/Bulk",
    "fwd_pkts_b_avg": "Fwd Avg Packets/Bulk",
    "fwd_blk_rate_avg": "Fwd Avg Bulk Rate",
    "bwd_byts_b_avg": "Bwd Avg Bytes/Bulk",
    "bwd_pkts_b_avg": "Bwd Avg Packets/Bulk",
    "bwd_blk_rate_avg": "Bwd Avg Bulk Rate",
    "subflow_fwd_pkts": "Subflow Fwd Packets",
    "subflow_fwd_byts": "Subflow Fwd Bytes",
    "subflow_bwd_pkts": "Subflow Bwd Packets",
    "subflow_bwd_byts": "Subflow Bwd Bytes",
    "init_fwd_win_byts": "Init_Win_bytes_forward",
    "init_bwd_win_byts": "Init_Win_bytes_backward",
    "fwd_act_data_pkts": "act_data_pkt_fwd",
    "fwd_seg_size_min": "min_seg_size_forward",
    "active_mean": "Active Mean",
    "active_std": "Active Std",
    "active_max": "Active Max",
    "active_min": "Active Min",
    "idle_mean": "Idle Mean",
    "idle_std": "Idle Std",
    "idle_max": "Idle Max",
    "idle_min": "Idle Min",
    # identifying columns, never fed to the model, only shown in the alert feed
    "src_ip": "Source IP",
    "dst_ip": "Destination IP",
    "src_port": "Source Port",
    "protocol": "Protocol",
    "timestamp": "Timestamp",
}

# the Java CICFlowMeter measures these in microseconds, the python port in
# seconds, so they are scaled by 1e6 when converting
MICROSECOND_COLUMNS = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

# columns kept next to each scored flow for display, when the input has them
META_COLUMNS = ["Timestamp", "Source IP", "Source Port", "Destination IP",
                "Destination Port", "Protocol"]

LABEL_COLUMN = "Label"


def is_python_cicflowmeter(df: pd.DataFrame) -> bool:
    return "flow_duration" in df.columns and "Flow Duration" not in df.columns


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename any supported flow format to CIC-IDS-2017 column names."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if is_python_cicflowmeter(df):
        df = df.rename(columns=CICFLOWMETER_PY_TO_CIC2017)
        for col in MICROSECOND_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce") * 1e6
    # the 2017 CSVs repeat "Fwd Header Length", which pandas loads as
    # "Fwd Header Length.1". other sources only have the one column.
    if "Fwd Header Length.1" not in df.columns and "Fwd Header Length" in df.columns:
        df["Fwd Header Length.1"] = df["Fwd Header Length"]
    # some exports call it "Dst Port" / "Src IP"
    df = df.rename(columns={"Dst Port": "Destination Port", "Src IP": "Source IP",
                            "Dst IP": "Destination IP", "Src Port": "Source Port"})
    return df


def to_model_frame(df: pd.DataFrame, feature_cols: list):
    """Build the model input from any supported flow table.

    Returns (X, meta, labels, coverage):
      X        DataFrame with exactly feature_cols, numeric, no NaN/inf
      meta     identifying columns (IPs, ports, timestamp) for display
      labels   ground-truth labels if the input had a Label column, else None
      coverage dict with how many of the model's features were found
    """
    df = standardize_columns(df).reset_index(drop=True)

    missing = [c for c in feature_cols if c not in df.columns]
    X = df.reindex(columns=feature_cols)
    X = X.apply(pd.to_numeric, errors="coerce")
    # unlike training, we can't drop rows here: every flow needs a verdict.
    # inf comes from rates on zero-duration flows, so treat it as 0 like
    # missing features
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float64")

    meta = pd.DataFrame(index=df.index)
    for col in META_COLUMNS:
        if col in df.columns:
            meta[col] = df[col]

    labels = None
    if LABEL_COLUMN in df.columns:
        labels = df[LABEL_COLUMN].map(normalize_label)

    coverage = {
        "found": len(feature_cols) - len(missing),
        "expected": len(feature_cols),
        "missing": missing,
    }
    return X, meta, labels, coverage
