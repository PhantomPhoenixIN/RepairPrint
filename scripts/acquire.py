"""Capture the exact remote artifact revisions and checksum downloaded data."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
MANIFEST = ROOT / "data/manifests/downloads.json"

def fetch(url, destination):
    part = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "150", url, "-o", str(part)], check=True)
    part.replace(destination)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    entries = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for dataset, names in {
        "bigcode/humanevalpack": ("python", "java", "cpp"),
        "Rtian/DebugBench": ("default",),
    }.items():
        url = f"https://huggingface.co/api/datasets/{dataset}"
        with urllib.request.urlopen(url + "/revision/refs%2Fconvert%2Fparquet", timeout=30) as response:
            revision = json.load(response)["sha"]
        with urllib.request.urlopen(url + f"/tree/{revision}?recursive=true", timeout=30) as response:
            paths = [item["path"] for item in json.load(response) if item["path"].endswith(".parquet")]
        for name in names:
            candidates = [path for path in paths if path.split("/")[0] == name or (name == "default" and path.startswith("data/"))]
            if len(candidates) != 1:
                raise ValueError((dataset, name, paths))
            file = RAW / f"{dataset.split('/')[-1]}-{name}.parquet"
            download = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{candidates[0]}"
            if not file.exists() or entries.get(file.name, {}).get("url") != download:
                fetch(download, file)
            entries[file.name] = {"url": download, "revision": revision, "sha256": digest(file)}
            temp = MANIFEST.with_suffix(".tmp")
            temp.write_text(json.dumps(entries, indent=2) + "\n")
            temp.replace(MANIFEST)

if __name__ == "__main__":
    main()
