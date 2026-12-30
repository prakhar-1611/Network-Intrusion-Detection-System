"""Shared label clean-up and severity triage used by the detector and dashboard."""
import re

# a manually written lookup table mapping each attack label to a rough severity
# word, this isn't learned by the model, it's just our own triage decision
SEVERITY_MAP = {
    "BENIGN": "Info",
    "ATTACK": "High",  # the binary model only says benign vs attack
    "DDoS": "Critical",
    "Bot": "Critical",
    "Heartbleed": "Critical",
    "Infiltration": "Critical",
    "PortScan": "Low",
    "DoS Hulk": "High",
    "DoS GoldenEye": "High",
    "DoS slowloris": "High",
    "DoS Slowhttptest": "High",
    "FTP-Patator": "Medium",
    "SSH-Patator": "Medium",
    "Web Attack - Brute Force": "Medium",
    "Web Attack - XSS": "High",
    "Web Attack - Sql Injection": "High",
}

# ordering used to sort alerts so the worst ones float to the top
SEVERITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Unknown": 4, "Info": 5}

# severity -> accent color, kept in one place so the alert card, the tables,
# and the charts in the dashboard all agree
SEVERITY_COLORS = {
    "Critical": "#E5484D",
    "High": "#F2994A",
    "Medium": "#F2C94C",
    "Low": "#5B9DD9",
    "Info": "#3DD68C",
    "Unknown": "#8B95A1",
}

# the raw CIC-IDS-2017 CSVs write the dash in "Web Attack – XSS" as a cp1252
# en dash. depending on how the file was decoded it comes out as "\x96", the
# unicode replacement character, or the mojibake "ï¿½". this collapses every
# variant to a plain " - " so labels match SEVERITY_MAP
_WEB_ATTACK_PREFIX = re.compile(r"^Web Attack(?:\s|ï¿½|[^\w])*")


def normalize_label(label) -> str:
    label = str(label).strip()
    return _WEB_ATTACK_PREFIX.sub("Web Attack - ", label)


def severity_for(label) -> str:
    return SEVERITY_MAP.get(normalize_label(label), "Unknown")
