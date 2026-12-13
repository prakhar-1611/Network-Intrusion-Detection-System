import pandas as pd
import pytest

from severity import SEVERITY_MAP, normalize_label, severity_for


@pytest.mark.parametrize("raw", [
    "Web Attack \x96 XSS",          # cp1252 en dash read as latin1
    "Web Attack � XSS",        # unicode replacement character
    "Web Attack ï¿½ XSS",           # utf-8 replacement char read as latin1
    "Web Attack - XSS",
    "  Web Attack – XSS ",
])
def test_web_attack_labels_normalize(raw):
    assert normalize_label(raw) == "Web Attack - XSS"
    assert severity_for(raw) == "High"


def test_every_known_label_has_a_severity():
    assert all(severity_for(label) != "Unknown" for label in SEVERITY_MAP)


def test_preprocess_cleans_labels_and_leaky_columns():
    from preprocess import clean_dataset

    df = pd.DataFrame({
        "Source IP": ["1.1.1.1", "2.2.2.2", "3.3.3.3"],
        " Flow Duration": [10, 20, float("inf")],
        "Label": ["BENIGN", "Web Attack \x96 Brute Force", "DDoS"],
    })
    out = clean_dataset(df)
    assert "Source IP" not in out.columns
    assert list(out["Label"]) == ["BENIGN", "Web Attack - Brute Force"]  # inf row dropped
