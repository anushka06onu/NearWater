"""Read a small window of Overture Maps GeoParquet over plain HTTPS."""
import io
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from config import OVERTURE_RELEASE

BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/"
NS = {"a": "http://s3.amazonaws.com/doc/2006-03-01/"}
SESSION = requests.Session()


class HttpFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(self, key, size):
        self.url, self.size, self.pos = BUCKET + key, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else n
        if n == 0:
            return b""
        headers = {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}
        for attempt in range(5):
            try:
                r = SESSION.get(self.url, headers=headers, timeout=90)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
        self.pos += len(r.content)
        return r.content

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def list_files(prefix):
    files, token = [], None
    while True:
        params = {"list-type": 2, "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = SESSION.get(BUCKET, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("a:Contents", NS):
            files.append((c.find("a:Key", NS).text, int(c.find("a:Size", NS).text)))
        nxt = root.find("a:NextContinuationToken", NS)
        if nxt is None:
            return files
        token = nxt.text


def fetch(theme, kind, box, columns):
    """Return rows whose bounding box intersects box = (west, south, east, north)."""
    west, south, east, north = box

    def one(entry):
        f = pq.ParquetFile(HttpFile(*entry), pre_buffer=False)
        meta, found = f.metadata, []
        col = {meta.schema.column(i).path: i for i in range(meta.num_columns)}
        for g in range(meta.num_row_groups):
            def stats(name):
                return meta.row_group(g).column(col["bbox." + name]).statistics
            if (stats("xmin").min > east or stats("xmax").max < west
                    or stats("ymin").min > north or stats("ymax").max < south):
                continue
            t = f.read_row_group(g, columns=columns + ["bbox"])
            b = t["bbox"].combine_chunks()
            keep = pc.and_(
                pc.and_(pc.less(b.field("xmin"), east), pc.greater(b.field("xmax"), west)),
                pc.and_(pc.less(b.field("ymin"), north), pc.greater(b.field("ymax"), south)))
            found.append(t.filter(keep).drop(["bbox"]))
        return found

    files = list_files(f"release/{OVERTURE_RELEASE}/theme={theme}/type={kind}/")
    with ThreadPoolExecutor(12) as pool:
        return pa.concat_tables([t for part in pool.map(one, files) for t in part])
