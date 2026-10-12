"""Descarga las teselas FABDEM que cubren Bogotá (etapa 1, decisión D23; especificación 4b).

FABDEM (Forest And Buildings removed Copernicus DEM; Hawker et al. 2022) es el Copernicus GLO-30
sin edificios ni árboles. La Universidad de Bristol lo publica en bloques zip de 10 x 10 grados; el
bloque que cubre Bogotá (N00W080-N10W070) pesa unos 2 GB. Como el servidor acepta peticiones por
rango (HTTP 206), este script lee el directorio central del zip a distancia y extrae solo las teselas
de 1 x 1 grado del TOML, sin bajar el bloque completo.

Todo sale de [download.dem_fabdem]: URL, versión, DOI, licencia, bloque y teselas. Escribe en
raw_dir/<subdir>/ las teselas, el readme y la licencia del conjunto, y un manifiesto con SHA-256,
bytes, CRC del zip y cabeceras HTTP (ETag, Last-Modified).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import io
import json
import sys
import time
import zipfile
import zlib

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import sha256  # noqa: E402


class HttpRangeFile(io.RawIOBase):
    """Archivo de solo lectura sobre HTTP con peticiones por rango (lo que necesita zipfile)."""

    def __init__(self, url: str, session: requests.Session, retries: int, wait_s: float):
        self.url = url
        self.session = session
        self.retries = retries
        self.wait_s = wait_s
        head = self._request("HEAD")
        if head.headers.get("Accept-Ranges") != "bytes":
            raise RuntimeError(f"El servidor no acepta rangos: {url}")
        self.size = int(head.headers["Content-Length"])
        self.headers = {k: head.headers.get(k) for k in ("ETag", "Last-Modified", "Content-Length", "Content-Type")}
        self.pos = 0
        self.bytes_fetched = 0
        self.requests_made = 1

    def _request(self, method: str, headers: dict | None = None) -> requests.Response:
        last: object = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self.session.request(method, self.url, headers=headers or {}, timeout=300)
                if response.status_code in (200, 206):
                    return response
                last = f"HTTP {response.status_code}"
            except requests.RequestException as exc:  # noqa: PERF203
                last = exc
            time.sleep(self.wait_s * attempt)
        raise RuntimeError(f"{method} {self.url} falló: {last!r}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n is None or n < 0 else min(self.size - 1, self.pos + n - 1)
        response = self._request("GET", {"Range": f"bytes={self.pos}-{end}"})
        if response.status_code != 206:
            raise RuntimeError("El servidor devolvió el archivo completo en vez de un rango")
        data = response.content
        self.requests_made += 1
        self.bytes_fetched += len(data)
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:  # noqa: ANN001
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def main() -> int:
    started = datetime.now(timezone.utc)
    t0 = time.time()
    cfg = load_config()
    fcfg = cfg["download"]["dem_fabdem"]
    out_dir = ROOT / cfg["paths"]["raw_dir"] / fcfg["subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": cfg["download"]["user_agent"]})
    retries = int(fcfg["retries"])
    wait_s = float(fcfg["retry_wait_seconds"])
    base = str(fcfg["base_url"]).rstrip("/")

    files: list[dict] = []
    for name in fcfg["extra_files"]:
        response = session.get(f"{base}/{name}", timeout=120)
        response.raise_for_status()
        path = out_dir / name
        path.write_bytes(response.content)
        files.append({"file": str(path.relative_to(ROOT)), "source": f"{base}/{name}", "bytes": path.stat().st_size, "sha256": sha256(path)})

    remote = HttpRangeFile(f"{base}/{fcfg['zip_name']}", session, retries, wait_s)
    archive = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20))
    members = {Path(info.filename).name: info for info in archive.infolist()}
    tiles = []
    for tile in fcfg["tiles"]:
        member = members.get(f"{tile}.tif")
        if member is None:
            raise KeyError(f"La tesela {tile}.tif no está en {fcfg['zip_name']}")
        target = out_dir / f"{tile}.tif"
        tmp = target.with_suffix(".tif.part")
        crc = 0
        with archive.open(member) as source, tmp.open("wb") as sink:
            while True:
                block = source.read(1 << 20)
                if not block:
                    break
                crc = zlib.crc32(block, crc)
                sink.write(block)
        if crc != member.CRC:
            raise RuntimeError(f"CRC distinto en {tile}")
        tmp.replace(target)
        tiles.append(
            {
                "tile": tile,
                "zip_member": member.filename,
                "file": str(target.relative_to(ROOT)),
                "bytes": target.stat().st_size,
                "sha256": sha256(target),
                "zip_crc32": f"{member.CRC:08x}",
                "zip_compressed_bytes": member.compress_size,
                "zip_member_date_time": list(member.date_time),
            }
        )

    finished = datetime.now(timezone.utc)
    manifest = {
        "script": "scripts/13a_download_fabdem_tiles.py",
        "task": "Etapa 1, D23 (especificación 4b)",
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
        "dataset": fcfg["dataset"],
        "dataset_doi": fcfg["doi"],
        "paper_doi": fcfg["paper_doi"],
        "license": fcfg["license"],
        "zip_url": remote.url,
        "zip_http_headers": remote.headers,
        "zip_members_total": len(members),
        "range_requests": remote.requests_made,
        "bytes_fetched_over_http": remote.bytes_fetched,
        "tiles": tiles,
        "files": files,
    }
    manifest_path = out_dir / "manifest_fabdem.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
