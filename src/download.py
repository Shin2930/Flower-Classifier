"""
download.py - Download the Oxford Flowers 102 dataset.

The Oxford server does NOT reliably honour HTTP Range requests, so
"resuming" a half-finished download appends duplicates and produces a
corrupt, oversized archive. The robust approach is:
  1. Each attempt is a FRESH full download (no Range header) into a temp
     file outside the OneDrive-managed folder (OneDrive locks files).
  2. After each attempt, verify the archive: open it, count images.
  3. When verified, copy into project/data/.

Run:
    python src/download.py
"""
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from config import DATA

URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
TGZ = Path(os.environ.get("TEMP", "/tmp")) / "102flowers.tgz"
EXPECTED_JPG = 8189


def is_complete() -> bool:
    try:
        with tarfile.open(TGZ, "r:gz") as t:
            n = sum(1 for m in t.getmembers() if m.name.endswith(".jpg"))
        ok = n >= 8000
        print(f"    integrity check: {n} jpg images (expect ~{EXPECTED_JPG}) "
              f"{'OK' if ok else 'NOT ENOUGH'}")
        return ok
    except Exception as e:
        print(f"    integrity check failed: {e}")
        return False


def download_once(timeout_s: int = 600) -> None:
    """One fresh full download using curl (no resume)."""
    # always start from scratch
    TGZ.unlink(missing_ok=True)
    cmd = [
        "curl", "-L", "--fail", "--max-time", str(timeout_s),
        "--retry", "0", "--show-error",
        "-o", str(TGZ), URL,
    ]
    print("  curl:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 60)
    if r.returncode != 0:
        raise RuntimeError(f"curl exit {r.returncode}: {r.stderr.strip()[:200]}")
    size_mb = TGZ.stat().st_size / 1e6 if TGZ.exists() else 0.0
    print(f"  finished: {size_mb:.1f} MB")


def verify_and_copy() -> bool:
    if not is_complete():
        return False
    dst = DATA / "102flowers.tgz"
    print(f"  verified -> copying to {dst}")
    dst.unlink(missing_ok=True)
    shutil.copy2(str(TGZ), str(dst))
    return True


def main():
    print("Oxford Flowers 102 download (full download each attempt, no resume)\n")
    for attempt in range(1, 10):
        print(f"\n== attempt {attempt} ==")
        try:
            download_once(timeout_s=600)
        except Exception as e:
            print(f"  download failed: {e} - retrying in 10s")
            time.sleep(10)
            continue
        if verify_and_copy():
            print("\nDownload complete.")
            return
        print("  archive not complete - retrying")
    raise SystemExit(
        "Could not verify after 9 attempts. The Oxford server is being "
        "unreliable. You can retry later, or download manually from:\n"
        f"  {URL}\n  and place it at: {DATA / '102flowers.tgz'}")


if __name__ == "__main__":
    main()
