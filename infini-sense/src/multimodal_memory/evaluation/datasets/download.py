"""Download fixed official releases without executing dataset scripts."""

import json
import tarfile
import zipfile
from pathlib import Path

from os import getenv as get_secret

REPOSITORIES = {
    "mem-gallery": "Ethan-Bei/Mem-Gallery",
    "memlens": "xiyuRenBill/MEMLENS",
    "worldmemarena": "LCZZZZ/WorldMemArena",
    "memeye": "MemEyeBench/MemEye",
}


def download(dataset: str, root: Path, revision: str) -> None:
    """Require explicit release revision and reject unsafe archive members."""
    from huggingface_hub import snapshot_download

    if revision in ("main", "master"):
        raise ValueError("Use a fixed Hugging Face revision commit")
    snapshot_download(
        REPOSITORIES[dataset],
        repo_type="dataset",
        revision=revision,
        local_dir=root,
        token=get_secret("HF_TOKEN") or False,
    )
    for archive in root.rglob("*.zip"):
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                if (
                    not (archive.parent / member.filename)
                    .resolve()
                    .is_relative_to(root.resolve())
                    or (member.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("Unsafe dataset archive member")
            handle.extractall(archive.parent)
    for archive in root.rglob("*.tar.gz"):
        with tarfile.open(archive) as handle:
            for member in handle.getmembers():
                if not (archive.parent / member.name).resolve().is_relative_to(
                    root.resolve()
                ) or not (member.isfile() or member.isdir()):
                    raise ValueError("Unsafe dataset archive member")
            handle.extractall(archive.parent, filter="data")
    (root / "release_manifest.json").write_text(
        json.dumps({"repository": REPOSITORIES[dataset], "revision": revision})
    )
