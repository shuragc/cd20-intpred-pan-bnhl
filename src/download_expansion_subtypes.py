"""
Resumable 6-stream 512KiB chunk-on-disk Range downloader for the 16 Pan-B-NHL expansion files
(FL PRIMA RCT, MCL Cohort 2 + GPL570, WM/LPL 4 cohorts, Burkitt BL 2 cohorts, MZL/MALT RNA-seq,
and CLL 2nd survival + normal-B reference cohorts).

Uses dynamic system proxy detection (urllib.request.getproxies()), on-disk chunk caching,
19 retries per chunk, and gzip/xlsx integrity validation before atomic rename.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
RAW = WS / "data" / "raw"

EXPANSION_MANIFEST: list[tuple[str, str]] = [
    # Priority A: Small & medium high-impact clinical/subtype cohorts
    ("GSE271503/GSE271503_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271503/matrix/GSE271503_series_matrix.txt.gz"),
    ("GSE271503/GSE271503_HTseq_counts.csv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271503/suppl/GSE271503_HTseq_counts.csv.gz"),
    ("GSE232994/GSE232994_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232994/matrix/GSE232994_series_matrix.txt.gz"),
    ("GSE232994/GSE232994_Processed-Counts.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232994/suppl/GSE232994_Processed-Counts.txt.gz"),
    ("GSE4475/GSE4475_Clinical.csv", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE4nnn/GSE4475/suppl/GSE4475_Clinical.csv"),
    ("GSE22762/GSE22762-GPL96_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE22nnn/GSE22762/matrix/GSE22762-GPL96_series_matrix.txt.gz"),
    ("GSE9656/GSE9656-GPL570_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE9nnn/GSE9656/matrix/GSE9656-GPL570_series_matrix.txt.gz"),
    ("GSE6691/GSE6691_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE6nnn/GSE6691/matrix/GSE6691_series_matrix.txt.gz"),
    ("GSE21452/GSE21452_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE21nnn/GSE21452/matrix/GSE21452_series_matrix.txt.gz"),
    ("GSE216340/GSE216340_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216340/matrix/GSE216340_series_matrix.txt.gz"),
    ("GSE216340/GSE216340_genes.rawcount.anno.xlsx", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216340/suppl/GSE216340_genes.rawcount.anno.xlsx"),
    # Priority B: Larger clinical & progression cohorts (31-39 MB each)
    ("GSE171739/GSE171739_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171739/matrix/GSE171739_series_matrix.txt.gz"),
    ("GSE93261/GSE93261_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93261/matrix/GSE93261_series_matrix.txt.gz"),
    ("GSE4475/GSE4475_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE4nnn/GSE4475/matrix/GSE4475_series_matrix.txt.gz"),
    ("GSE69051/GSE69051_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE69nnn/GSE69051/matrix/GSE69051_series_matrix.txt.gz"),
    # Priority C: Largest supplementary cohort (61 MB CLL vs Normal B)
    ("GSE50006/GSE50006_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50006/matrix/GSE50006_series_matrix.txt.gz"),
]


def _get_proxy_args() -> list[str]:
    proxies = urllib.request.getproxies()
    p = proxies.get("https") or proxies.get("http")
    return ["-x", p, "--ssl-no-revoke"] if p else ["--ssl-no-revoke"]


def _verify_file(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 100:
        return False
    suf = p.suffix.lower()
    if suf == ".gz":
        try:
            with gzip.open(p, "rb") as gf:
                gf.seek(0, 2)
            return True
        except Exception:
            return False
    if suf == ".xlsx":
        try:
            with zipfile.ZipFile(p, "r") as zf:
                return zf.testzip() is None and len(zf.namelist()) > 0
        except Exception:
            return False
    return True


def _head_info(url: str, base_args: list[str]) -> tuple[int | None, bool]:
    for att in range(1, 6):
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


def _dl_chunk_to_disk(url: str, start: int, end: int, chunk_path: Path, base_args: list[str], retries: int = 19) -> int:
    exp = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == exp:
        return exp
    tmp_path = chunk_path.with_suffix(".tmp")
    for att in range(1, retries + 1):
        proc = subprocess.run(
            ["curl.exe", *base_args, "-f", "-L", "-s", "-r", f"{start}-{end}",
             "--connect-timeout", "20", "--max-time", "90", "-o", str(tmp_path), url],
            capture_output=True,
        )
        if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size == exp:
            tmp_path.replace(chunk_path)
            return exp
        tmp_path.unlink(missing_ok=True)
        time.sleep(min(1.5 * att, 8.0))
    raise RuntimeError(f"Chunk {start}-{end} failed after {retries} attempts for {url}")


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
        chunk_dir = dest.parent / f".chunks_{dest.name}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk = 524_288  # 512 KiB
        ranges = [(s, min(s + chunk - 1, total_size - 1)) for s in range(0, total_size, chunk)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [
                ex.submit(_dl_chunk_to_disk, url, s, e, chunk_dir / f"{i:05d}.bin", base_args)
                for i, (s, e) in enumerate(ranges)
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        with part.open("wb") as out_f:
            for i in range(len(ranges)):
                cp = chunk_dir / f"{i:05d}.bin"
                out_f.write(cp.read_bytes())

        if not _verify_file(part):
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Integrity verification failed for {rel_path}")
        part.replace(dest)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        dt = max(time.time() - t0, 0.1)
        print(
            f"  [OK {len(ranges):3d}x512K] {rel_path:46s} "
            f"({dest.stat().st_size / 1e6:.2f} MB in {dt:.1f}s, {dest.stat().st_size / dt / 1024:.0f} KB/s)",
            flush=True,
        )
        return

    for att in range(1, 10):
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
        time.sleep(min(2.0 * att, 8.0))
    raise RuntimeError(f"Failed download {rel_path}")


def main() -> None:
    base_args = _get_proxy_args()
    print(f"Starting resumable 6-stream 512KiB download of {len(EXPANSION_MANIFEST)} expansion files ({base_args})...", flush=True)
    t_all = time.time()
    failed = []
    for idx, (rp, u) in enumerate(EXPANSION_MANIFEST, 1):
        try:
            print(f"[{idx:2d}/{len(EXPANSION_MANIFEST)}]", end="", flush=True)
            download_file(rp, u, base_args)
        except Exception as e:
            print(f"  [FAIL] {rp}: {e}", flush=True)
            failed.append(rp)
    print(f"\nCompleted in {time.time() - t_all:.1f}s | Failed ({len(failed)}): {failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
