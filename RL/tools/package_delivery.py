"""Package source, reproducible evidence and inference weights; omit replay blobs."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def files():
    sources = [ROOT / name for name in ("README.md", "GDD_Splendor_RL_Arena.md", "pyproject.toml", "requirements.txt", ".gitignore")]
    for folder in ("agents", "backend", "data", "docs", "environment", "experiments", "frontend", "game_engine", "rl", "tests", "tools"):
        sources += [p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    allowed = {"best.pt", "training.pt", "heldout.pt", "training.json", "heldout.json", "config.json", "training.csv", "validation.jsonl",
               "summary.json", "test.json", "plan.json", "suite.json", "comparison.csv", "selected_model.json",
               "terminal.log", "suite.log", "evaluation.log"}
    sources += [p for p in (ROOT / "checkpoints").rglob("*") if p.is_file() and p.name in allowed]
    sources += [p for p in (ROOT / "results").rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".png", ".pdf", ".xml")
                and "human_matches" not in p.parts and "server_runtime" not in p.parts]
    return sorted(set(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/splendor_rl_delivery.zip"))
    args = parser.parse_args()
    paths = files()
    manifest = {"format": 1, "omitted": ["last.pt replay/optimizer resume blobs", "human participant logs", "local credentials", "Python caches"],
                "resume_note": "Exact resume blobs remain in local checkpoints/; the archive contains inference weights and experiment logs.",
                "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                           "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
    manifest_path = ROOT / "docs/delivery_manifest.json"
    # Manifest cannot include its own checksum.
    manifest["files"] = [f for f in manifest["files"] if f["path"] != "docs/delivery_manifest.json"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for p in paths:
            if p != manifest_path:
                archive.write(p, p.relative_to(ROOT))
        archive.write(manifest_path, manifest_path.relative_to(ROOT))
    with ZipFile(args.output) as archive:
        assert archive.testzip() is None
    print(json.dumps({"archive": str(args.output.resolve()), "files": len(manifest["files"]), "bytes": args.output.stat().st_size,
                      "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
