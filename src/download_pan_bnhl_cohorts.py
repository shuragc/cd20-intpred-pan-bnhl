"""
Verified 8-stream 512KiB Range-chunk downloader for all Pan-B-NHL GEO cohorts & platform annotations.
Uses local proxy (auto-detected system proxy via urllib.request.getproxies()), exact byte-length check per chunk,
live progress reporting, and gzip integrity validation before atomic rename.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import subprocess
import time
import urllib.request
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RAW = WS / "data" / "raw"

DOWNLOAD_MANIFEST: list[tuple[str, str]] = [
    # Priority 1: Platform annotations & small critical files
    ("platforms/GPL96.annot.gz", "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz"),
    ("platforms/GPL10558.annot.gz", "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz"),
    ("GSE93291/GSE93291_survival.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93291/suppl/GSE93291_survival.txt.gz"),
    ("GSE271664/GSE271664_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271664/matrix/GSE271664_series_matrix.txt.gz"),
    ("GSE271664/GSE271664_HTSeq_counts.csv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271664/suppl/GSE271664_HTSeq_counts.csv.gz"),
    ("GSE10793/GSE10793_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE10nnn/GSE10793/matrix/GSE10793_series_matrix.txt.gz"),
    # Priority 2: Core clinical validation cohorts (DLBCL LYSA, FL R-chemo & Pre-R, MCL R-chemo) + Deconv Benchmark
    ("GSE68092/GSE68092_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE68nnn/GSE68092/matrix/GSE68092_series_matrix.txt.gz"),
    ("GSE119214/GSE119214_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119214/matrix/GSE119214_series_matrix.txt.gz"),
    ("GSE16131/GSE16131-GPL96_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE16nnn/GSE16131/matrix/GSE16131-GPL96_series_matrix.txt.gz"),
    ("GSE93291/GSE93291_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93291/matrix/GSE93291_series_matrix.txt.gz"),
    ("GSE87371/GSE87371_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87371/matrix/GSE87371_series_matrix.txt.gz"),
    # Priority 3: Pan-B-NHL Atlases, MZL, MCL LN/PB, CLL Anchors
    ("GSE70910/GSE70910_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70910/matrix/GSE70910_series_matrix.txt.gz"),
    ("GSE146814/GSE146814_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146814/matrix/GSE146814_series_matrix.txt.gz"),
    ("GSE35348/GSE35348_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE35nnn/GSE35348/matrix/GSE35348_series_matrix.txt.gz"),
    ("GSE15490/GSE15490_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE15nnn/GSE15490/matrix/GSE15490_series_matrix.txt.gz"),
    ("GSE22762/GSE22762-GPL570_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE22nnn/GSE22762/matrix/GSE22762-GPL570_series_matrix.txt.gz"),
    ("GSE39671/GSE39671_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39671/matrix/GSE39671_series_matrix.txt.gz"),
    ("GSE132929/GSE132929_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE132nnn/GSE132929/matrix/GSE132929_series_matrix.txt.gz"),
    ("GSE79196/GSE79196_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE79nnn/GSE79196/matrix/GSE79196_series_matrix.txt.gz"),
    # Priority 4: Large HMRN real-world DLBCL (n=1,310) + Illumina GPL14951
    ("platforms/GPL14951.annot.gz", "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL14nnn/GPL14951/annot/GPL14951.annot.gz"),
    ("GSE181063/GSE181063_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE181nnn/GSE181063/matrix/GSE181063_series_matrix.txt.gz"),
]


def _get_proxy_args() -> list[str]:
    proxies = urllib.request.getproxies()
    p = proxies.get("https") or proxies.get("http")
    return ["-x", p, "--ssl-no-revoke"] if p else ["--ssl-no-revoke"]


def _verify_file(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 100:
        return False
    if p.suffix == ".gz":
        try:
            with gzip.open(p, "rb") as gf:
                gf.seek(0, 2)
            return True
        except Exception:
            return False
    return True


def _head_info(url: str, base_args: list[str]) -> tuple[int | None, bool]:
    for att in range(1, 5):
        proc = subprocess.run(
            ["curl.exe", *base_args, "-f", "-L", "-I", "-s", "--connect-timeout", "15", "--max-time", "25", url],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            cl, ranges = None, False
            for line in proc.stdout.splitlines():
                low = line.lower()
                if low.startswith("content-length:"):
                    try:
                        cl = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif low.startswith("accept-ranges:") and "bytes" in low:
                    ranges = True
            return cl, ranges
        time.sleep(1.5 * att)
    return None, False


def _dl_chunk(url: str, start: int, end: int, base_args: list[str], retries: int = 8) -> bytes:
    exp = end - start + 1
    for att in range(1, retries + 1):
        proc = subprocess.run(
            ["curl.exe", *base_args, "-f", "-L", "-s", "-r", f"{start}-{end}",
             "--connect-timeout", "20", "--max-time", "90", url],
            capture_output=True,
        )
        if proc.returncode == 0 and len(proc.stdout) == exp:
            return proc.stdout
        time.sleep(min(1.5 * att, 6))
    raise RuntimeError(f"Chunk {start}-{end} failed for {url}")


def download_file(rel_path: str, url: str, base_args: list[str]) -> None:
    dest = RAW / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _verify_file(dest):
        print(f"  [Cache OK] {rel_path:48s} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    if dest.exists():
        dest.unlink(missing_ok=True)

    total_size, supports_ranges = _head_info(url, base_args)
    part = dest.with_suffix(dest.suffix + ".part")
    part.unlink(missing_ok=True)
    t0 = time.time()

    if total_size and supports_ranges and total_size > 1_200_000:
        chunk = 524_288  # 512 KiB
        ranges = [(s, min(s + chunk - 1, total_size - 1)) for s in range(0, total_size, chunk)]
        out_chunks: list[bytes | None] = [None] * len(ranges)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            fmap = {ex.submit(_dl_chunk, url, s, e, base_args): i for i, (s, e) in enumerate(ranges)}
            for fut in concurrent.futures.as_completed(fmap):
                idx = fmap[fut]
                data = fut.result()
                out_chunks[idx] = data
                done += len(data)
        with part.open("wb") as f:
            for c in out_chunks:
                assert c is not None
                f.write(c)
        if not _verify_file(part):
            part.unlink(missing_ok=True)
            raise RuntimeError(f"gzip integrity check failed for {rel_path}")
        part.replace(dest)
        dt = max(time.time() - t0, 0.1)
        print(f"  [OK {len(ranges):3d}x512K] {rel_path:46s} ({dest.stat().st_size / 1e6:.2f} MB in {dt:.1f}s, {dest.stat().st_size / dt / 1024:.0f} KB/s)", flush=True)
        return

    for att in range(1, 6):
        proc = subprocess.run(
            ["curl.exe", *base_args, "-f", "-L", "-s", "-S", "--connect-timeout", "20", "--max-time", "180",
             "-o", str(part), url],
            capture_output=True, text=True,
        )
        if proc.returncode == 0 and _verify_file(part):
            part.replace(dest)
            dt = max(time.time() - t0, 0.1)
            print(f"  [OK small   ] {rel_path:46s} ({dest.stat().st_size / 1e6:.2f} MB in {dt:.1f}s)", flush=True)
            return
        part.unlink(missing_ok=True)
        time.sleep(min(2 * att, 8))
    raise RuntimeError(f"Failed download {rel_path}")


def main() -> None:
    for p in RAW.rglob("*.part"):
        p.unlink(missing_ok=True)
    base_args = _get_proxy_args()
    print(f"Starting 8-stream 512KiB verified download of {len(DOWNLOAD_MANIFEST)} GEO files ({base_args})...", flush=True)
    t_all = time.time()
    failed = []
    for idx, (rp, u) in enumerate(DOWNLOAD_MANIFEST, 1):
        try:
            print(f"[{idx:2d}/{len(DOWNLOAD_MANIFEST)}]", end="", flush=True)
            download_file(rp, u, base_args)
        except Exception as e:
            print(f"  [FAIL] {rp}: {e}", flush=True)
            failed.append(rp)
    print(f"\nCompleted in {time.time() - t_all:.1f}s | Failed ({len(failed)}): {failed}", flush=True)


if __name__ == "__main__":
    main()
