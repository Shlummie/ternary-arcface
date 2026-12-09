"""Download only the selected first-party MS1MV2 R100; reject HTML and other models."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse
from datetime import datetime, timezone
import argparse
import hashlib
import json
import shutil
import zipfile
import requests

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action, self.fields = None, {}
        self.inside = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action, self.inside = attrs.get("action"), True
        if tag == "input" and self.inside and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.inside = False


def drive_response(file_id, session=None, range_header=None):
    session = session or requests.Session()
    headers={"Range":range_header} if range_header else {}
    response = session.get("https://drive.google.com/uc", params={"export": "download", "id": file_id},
                           headers=headers,stream=True, timeout=(30, 120))
    response.raise_for_status()
    if "text/html" in response.headers.get("Content-Type", ""):
        parser = DownloadForm()
        parser.feed(response.text)
        response.close()
        if not parser.action or urlparse(parser.action).hostname != "drive.usercontent.google.com":
            raise RuntimeError("Official Drive download unavailable (permission/quota/login page); manual download required.")
        response = session.get(parser.action, params=parser.fields, headers=headers,stream=True, timeout=(30, 120))
        response.raise_for_status()
    if "text/html" in response.headers.get("Content-Type", ""):
        quota = "Quota exceeded" in response.text
        response.close()
        raise RuntimeError("Official Drive download quota exceeded; try later or use a local copy." if quota else "Official Drive returned HTML instead of a checkpoint; manual download required.")
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a manually downloaded model-r100-ii.zip")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/model.json").read_text())
    archive = ROOT / config["archive"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    evidence = ROOT / "results/evidence/model_download.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    record = {"model_id": config["id"], "source_url": config["source_url"],
              "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    try:
        if args.archive:
            if args.archive.resolve() != archive.resolve():
                if archive.exists():
                    raise FileExistsError(f"Will not replace {archive}")
                shutil.copyfile(args.archive, archive)
        elif not archive.exists():
            response = drive_response(config["google_drive_id"])
            temp = archive.with_suffix(".zip.part")
            count, next_log = 0, 32 * 1024 * 1024
            with response, temp.open("wb") as target:
                for chunk in response.iter_content(1024 * 1024):
                    target.write(chunk)
                    count += len(chunk)
                    if count >= next_log:
                        print(f"Downloaded {count / 1024**2:.0f} MiB", flush=True)
                        next_log += 32 * 1024 * 1024
            if not zipfile.is_zipfile(temp):
                raise RuntimeError("Downloaded payload is not a ZIP checkpoint.")
            temp.replace(archive)
        if config.get("archive_sha256") and sha256(archive) != config["archive_sha256"]:
            raise ValueError("Archive hash differs from the selected official checkpoint")
        target = ROOT / config["original_dir"]
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            members = {}
            for required in [config["symbol"], config["parameters"]]:
                matches = [n for n in zipped.namelist() if Path(n).name == required]
                if len(matches) != 1:
                    raise RuntimeError(f"Expected exactly one {required}, found {matches}")
                members[required] = matches[0]
            for filename, member in members.items():
                destination = target / filename
                with zipped.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
        record.update(status="downloaded", archive_sha256=sha256(archive), archive_size_bytes=archive.stat().st_size,
                      files={n: {"sha256": sha256(target / n), "size_bytes": (target / n).stat().st_size}
                             for n in members})
        if record["files"][config["parameters"]]["sha256"] != config["sha256"] or record["files"][config["symbol"]]["sha256"] != config["symbol_sha256"]:
            raise ValueError("Extracted checkpoint hashes differ from the selected model")
        (target / "provenance.json").write_text(json.dumps({**config, **record}, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))
    except Exception as exc:
        record.update(status="blocked", error=f"{type(exc).__name__}: {exc}",
                      missing_files=[str(ROOT / config["original_dir"] / config[k]) for k in ["symbol", "parameters"]])
        raise
    finally:
        evidence.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
