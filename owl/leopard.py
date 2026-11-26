"""The public LEOPARD bucket on AWS: same 508 training slides, masks and labels as OWL, no account needed."""

import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from owl.data import MASK_SUFFIX

BUCKET = "https://leopard-challenge.s3.us-west-2.amazonaws.com"
LABELS_KEY = "training"  # the labels CSV is stored without an extension
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
CHUNK = 32 << 20  # bytes per range request
CONNECTIONS = 16


def list_objects():
    """{key: size} for everything in the bucket."""
    objects, token = {}, None
    while True:
        url = f"{BUCKET}/?list-type=2&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        root = ET.fromstring(urllib.request.urlopen(url).read())
        for c in root.findall("s3:Contents", NS):
            objects[c.find("s3:Key", NS).text] = int(c.find("s3:Size", NS).text)
        token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        if not token:
            return objects


def slide_keys(objects):
    """{case_id: key} of the slides (not the masks)."""
    return {Path(k).stem: k for k in sorted(objects)
            if k.endswith(".tif") and not Path(k).stem.endswith(MASK_SUFFIX)}


def download(key, size, target):
    """Download unless a file of the right size is already there. Returns True if downloaded."""
    target = Path(target)
    if target.exists() and target.stat().st_size == size:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    url = f"{BUCKET}/{urllib.parse.quote(key)}"
    if size < 2 * CHUNK:
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=8 << 20)
    else:
        # one connection to the US bucket is slow (~4 MB/s from Europe): fetch byte ranges in parallel
        with open(tmp, "wb") as f:
            f.truncate(size)
        starts = range(0, size, CHUNK)
        with ThreadPoolExecutor(max_workers=CONNECTIONS) as pool:
            list(pool.map(lambda start: _fetch_range(url, start, min(start + CHUNK, size) - 1, tmp), starts))
    if tmp.stat().st_size != size:
        raise IOError(f"{key}: got {tmp.stat().st_size} bytes, expected {size}")
    tmp.replace(target)
    return True


def _fetch_range(url, first, last, path, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != last - first + 1:
                raise IOError("short read")
            with open(path, "r+b") as f:
                f.seek(first)
                f.write(data)
            return
        except (OSError, IOError):
            if attempt == retries - 1:
                raise
