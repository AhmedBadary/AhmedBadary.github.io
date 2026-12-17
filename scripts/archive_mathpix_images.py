#!/usr/bin/env python3
"""Self-host images that the notes hotlink from cdn.mathpix.com.

For every tracked text file (outside _site/ and vendor/) this script:
  1. finds cdn.mathpix.com image URLs,
  2. downloads each image once (originals cached in --cache, default .mathpix-cache/),
  3. saves a web copy as assets/images/mathpix/<id>.webp
     (capped at MAX_WIDTH px wide, WebP quality QUALITY),
  4. rewrites the URL in place to /assets/images/mathpix/<id>.webp,
  5. appends the mapping to scripts/mathpix_manifest.csv.

Safe to re-run: already-converted images are skipped, and files with no
Mathpix URLs are left untouched.

Usage (from the repo root):
    pip install pillow
    python3 scripts/archive_mathpix_images.py            # convert + rewrite
    python3 scripts/archive_mathpix_images.py --dry-run  # only report
"""
import argparse
import concurrent.futures as cf
import csv
import io
import os
import re
import subprocess
import sys
import urllib.request

from PIL import Image

MAX_WIDTH = 2000
QUALITY = 90
OUT_DIR = "assets/images/mathpix"
MANIFEST = "scripts/mathpix_manifest.csv"
URL_RE = re.compile(r"https?://cdn\.mathpix\.com/snip/images/[^\s)\"'<>\]}]+")
SKIP_PREFIXES = ("_site/", "vendor/", ".mathpix-cache/", "scripts/")


def image_id(url):
    snip = url.rsplit("/", 1)[1].split(".", 1)[0]
    # Jekyll never publishes files whose names start with "_" or ".", so
    # those snips get a prefix to keep them visible on the site.
    return "mp" + snip if snip[0] in "_." else snip


def tracked_text_files():
    out = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
    for path in out.decode().split("\0"):
        if path and not path.startswith(SKIP_PREFIXES) and not path.endswith(
            (".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".PDF", ".zip")
        ):
            yield path


def fetch(url, cache):
    path = os.path.join(cache, image_id(url) + ".png")
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if not data.startswith(b"\x89PNG"):
            raise ValueError(f"not a PNG ({len(data)} bytes)")
        with open(path, "wb") as fh:
            fh.write(data)
    return path


def convert(url, cache):
    dst = os.path.join(OUT_DIR, image_id(url) + ".webp")
    if os.path.exists(dst):
        return url, dst, "exists"
    try:
        src = fetch(url, cache)
    except Exception as exc:  # keep going; report at the end
        return url, None, f"FAILED: {exc}"
    im = Image.open(src)
    im.load()
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=QUALITY, method=6)
    with open(dst, "wb") as fh:
        fh.write(buf.getvalue())
    return url, dst, "converted"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cache", default=".mathpix-cache")
    args = ap.parse_args()

    refs = {}
    for path in tracked_text_files():
        try:
            text = open(path, encoding="utf-8", newline="").read()
        except (UnicodeDecodeError, IsADirectoryError):
            continue
        urls = URL_RE.findall(text)
        if urls:
            refs[path] = urls
    unique = sorted({u for us in refs.values() for u in us})
    print(f"{sum(map(len, refs.values()))} references, {len(unique)} unique images, {len(refs)} files")
    if args.dry_run or not unique:
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    with cf.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda u: convert(u, args.cache), unique))

    done = {u: "/" + d for u, d, _ in results if d}
    failed = [(u, s) for u, d, s in results if not d]
    for u, s in failed:
        print(f"  {s}: {u}", file=sys.stderr)

    for path, urls in refs.items():
        text = open(path, encoding="utf-8", newline="").read()
        new = URL_RE.sub(lambda m: done.get(m.group(0), m.group(0)), text)
        if new != text:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)

    known = set()
    if os.path.exists(MANIFEST):
        known = {row[0] for row in csv.reader(open(MANIFEST))}
    with open(MANIFEST, "a", newline="") as fh:
        w = csv.writer(fh)
        if not known:
            w.writerow(["mathpix_url", "local_path"])
        for u in unique:
            if u in done and u not in known:
                w.writerow([u, done[u]])

    print(f"converted/kept {len(done)}, failed {len(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
