"""Download and prepare the Diabetes 130-US Hospitals dataset (UCI #296).

    python scripts/download_data.py                 # downloads from UCI
    python scripts/download_data.py --zip file.zip  # uses a zip you downloaded by hand

Writes data/diabetic_data.csv (101,766 rows, 50 columns) and checks its size.
All cleaning (removing expired/hospice discharges, invalid sex) happens in src/data.py.
"""
import argparse
import io
import pathlib
import urllib.request
import zipfile

URL = ("https://archive.ics.uci.edu/static/public/296/"
       "diabetes+130-us+hospitals+for+years+1999-2008.zip")
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "diabetic_data.csv"


def find_csv(zbytes):
    """Return diabetic_data.csv bytes; handles a nested zip (UCI ships one)."""
    z = zipfile.ZipFile(io.BytesIO(zbytes))
    for n in z.namelist():
        if n.endswith("diabetic_data.csv"):
            return z.read(n)
    for n in z.namelist():
        if n.endswith(".zip"):
            found = find_csv(z.read(n))
            if found:
                return found
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to a zip downloaded from the UCI page")
    a = ap.parse_args()
    if a.zip:
        raw = pathlib.Path(a.zip).read_bytes()
    else:
        print("Downloading", URL)
        raw = urllib.request.urlopen(URL, timeout=120).read()
    csv = find_csv(raw)
    if csv is None:
        raise SystemExit("diabetic_data.csv not found in the zip")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_bytes(csv)
    n = csv.count(b"\n") - 1
    print(f"Wrote {OUT} ({n:,} rows)")
    if n != 101766:
        print("Warning: expected 101,766 rows; results may differ.")


if __name__ == "__main__":
    main()
