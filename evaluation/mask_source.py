"""Builds one reference-masking condition's `source.tar.gz` and `masked.txt` from a mask spec, for bundle authoring
(agent-evaluation-profile, author mode):

    python -m evaluation.mask_source SPEC CONDITION --clone .cache/sources/inference --out <bundle root>/<task_id>

The spec is JSON: {"commit", "paths": [archived paths], "base": [masks every condition applies, such as the
reference values], "conditions": {id: {"title", "description", "masks": [...]}}}. A mask either deletes a file
({"path", "delete": true, "what"}) or replaces exact text ({"path", "old", "new", "what", optional "count"}); text
that is absent, or present a number of times other than a given "count", stops the build, so a mask never silently
misses. The archive is `git archive` of the commit's paths with the masks
applied, written with fixed ownership and times so a rebuild is byte-identical.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path


class MaskError(ValueError):
    """A mask spec does not apply to the source as written."""


def apply_masks(root: Path, masks: list[dict]) -> list[str]:
    record = []
    for mask in masks:
        path = root / mask["path"]
        if not path.is_file():
            raise MaskError(f"{mask['path']} is not in the source")
        if mask.get("delete"):
            path.unlink()
            record.append(f"{mask['path']}: deleted ({mask['what']})")
            continue
        text = path.read_text()
        found = text.count(mask["old"])
        expected = mask.get("count")
        if found == 0 or (expected is not None and found != expected):
            raise MaskError(f"{mask['path']}: {mask['old'][:60]!r} occurs {found} times, the spec expects "
                            f"{expected if expected is not None else 'at least one'}")
        path.write_text(text.replace(mask["old"], mask["new"]))
        record.append(f"{mask['path']}: edited ({mask['what']})")
    return record


def export(clone: Path, commit: str, paths: list[str], into: Path) -> None:
    archive = subprocess.run(["git", "-C", str(clone), "archive", "--format=tar", commit, *paths], check=True,
                             capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(into, filter="tar")


def write_archive(root: Path, out: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(root.rglob("*")):
            info = tar.gettarinfo(str(path), path.relative_to(root).as_posix())
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            if info.isfile():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)
    with out.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as packed:
        packed.write(buffer.getvalue())


def build_condition(spec: dict, condition: str, clone: Path, out: Path) -> Path:
    if condition not in spec["conditions"]:
        raise MaskError(f"the spec has no condition {condition}; it has {', '.join(spec['conditions'])}")
    entry = spec["conditions"][condition]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        export(clone, spec["commit"], spec["paths"], root)
        record = apply_masks(root, spec["base"]) + apply_masks(root, entry["masks"])
        write_archive(root, out / "source.tar.gz")
    header = (f"{condition.upper()}: {entry['title']}. {entry.get('description', '')}".rstrip() + "\n"
              f"source.tar.gz is git archive of {spec['commit']}, paths {', '.join(spec['paths'])}, with these masks:\n")
    (out / "masked.txt").write_text(header + "".join(f"- {line}\n" for line in record))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("condition")
    parser.add_argument("--clone", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = build_condition(json.loads(args.spec.read_text()), args.condition, args.clone, args.out)
    print(f"{args.condition} -> {out}")


if __name__ == "__main__":
    main()
