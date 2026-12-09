"""Score the two final VID prediction sets received from prod_chain."""

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
from project_config import VID_VAL_ZIP as ZIP, LOCAL_INBOX
TOOLS = ROOT / "video_readiness"


def sha(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def score(archive, output, workers, expansion=None, chain_sha256=None, architecture=None):
    receipt = json.loads(archive.with_name(archive.name + ".json").read_text())
    receipt_chain = receipt["members"]["chain_identity.json"]["sha256"]
    if chain_sha256 is not None and receipt_chain != chain_sha256:
        raise ValueError("Transfer receipt belongs to a different chain")
    digest = sha(archive)
    if (
        receipt["archive_sha256"] != digest
        or receipt["remote_filename"] != archive.name
        or receipt["archive_bytes"] != archive.stat().st_size
        or not 0 < receipt["archive_bytes"] <= 300_000_000
    ):
        raise ValueError("prediction archive does not match its transfer receipt")
    audit = json.loads((TOOLS / "assets/visdrone_vid_val/audit.json").read_text())
    annotations = audit["annotation_sha256"]
    names = {Path(name).name for name in annotations}
    modes = ("dense", "event")
    fixed = {"status.json", "best_ema.json", "exclusive.json", "chain_identity.json"}
    fixed |= {f"{mode}.timing.jsonl" for mode in modes}
    expected = fixed | {f"{mode}/{name}" for mode in modes for name in names}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v6-vid-score-", dir=output.parent) as tmp:
        work = Path(tmp)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if (
                {m.name for m in members} != expected | {"transfer_manifest.json"}
                or len(members) != len(expected) + 1
                or any(not m.isfile() for m in members)
            ):
                raise ValueError("unexpected files in prediction archive")
            manifest = json.load(tar.extractfile("transfer_manifest.json"))
            if (
                manifest["members"] != receipt["members"]
                or set(manifest["members"]) != expected
            ):
                raise ValueError("transfer manifest mismatch")
            for name in sorted(expected):
                entry = manifest["members"][name]
                if tar.getmember(name).size != entry["bytes"]:
                    raise ValueError(f"incorrect size for {name}")
                dst = work / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(name) as source, dst.open("xb") as target:
                    shutil.copyfileobj(source, target)
                if sha(dst) != entry["sha256"]:
                    raise ValueError(f"incorrect SHA-256 for {name}")
        actual_chain = sha(work / "chain_identity.json")
        if actual_chain != receipt_chain:
            raise ValueError(
                "Archived chain identity differs from the transfer receipt"
            )
        status = json.loads((work / "status.json").read_text())
        best = json.loads((work / "best_ema.json").read_text())
        version = manifest["architecture"]
        if architecture is not None and version != architecture:
            raise ValueError("Prediction archive architecture differs from the requested release")
        if version == "v62" and chain_sha256 is None:
            raise ValueError("V6.2 scoring requires the expected chain identity SHA-256")
        if version in ("v61", "v62", "v7"):
            source_key = f"{version}_sources"
            library_key = f"{version}_graph_library_sha256"
            gate = json.loads((work / "chain_identity.json").read_text())
            ident = status["checkpoint_identity"]
            if (
                status.get("architecture") != version
                or ident.get("architecture") != version
                or gate["arguments"].get("architecture") != version
                or not ident.get(source_key)
                or ident[source_key] != gate.get(source_key)
                or not status.get(library_key)
                or status[library_key]
                != gate.get(library_key)
            ):
                raise ValueError(
                    f"{version} prediction sources do not match its own deployment and training chain"
                )
        if version == "v7":
            from project_config import V7_INIT_SHA, V7_EPOCHS
            if (chain_sha256 is None or gate["init_sha256"] != V7_INIT_SHA
                or ident["initial_sha256"] != V7_INIT_SHA or ident["epochs"] != V7_EPOCHS
                or not 1 <= best["epoch"] <= V7_EPOCHS or status["checkpoint_epoch"] != best["epoch"]
                or status["batch"] != 1 or "5090" not in status["gpu"]):
                raise ValueError("V7 scoring requires the locked temporal training chain")
        frozen = version == "v62_frozen_frontend"
        if frozen:
            gate = json.loads((work / "chain_identity.json").read_text())
            deployment = status["frozen_deployment"]
            if (
                chain_sha256 is None
                or status.get("architecture") != "v62"
                or status.get("checkpoint_epoch") != 48
                or best.get("epoch") != 48
                or status.get("batch") != 1
                or status.get("precision") != "BF16 autocast"
                or "5090" not in status.get("gpu", "")
                or deployment.get("release") != version
                or not deployment.get("sources")
                or deployment.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
                or deployment.get("ema_state_sha256") != manifest["state_sha256"]
                or deployment.get("graph_library_sha256") != status.get("v62_graph_library_sha256")
                or status.get("theta") != deployment.get("theta")
                or gate.get("frozen_deployment") != deployment
                or any(not re.fullmatch(r"[0-9a-f]{64}", gate.get(key, ""))
                       or gate[key] != status.get(key)
                       for key in ("gate_sha256", "gemini_review_sha256"))
            ):
                raise ValueError("Frozen V6.2 scoring identity mismatch")
        if version == "v62":
            from project_config import V62_BACKBONE_SHA, V62_EPOCHS, V62_VAL_INTERVAL

            if (
                gate.get("backbone_checkpoint_sha256") != V62_BACKBONE_SHA
                or not re.fullmatch(r"[0-9a-f]{40}", gate.get("code_revision", ""))
                or not re.fullmatch(r"[0-9a-f]{64}", gate.get("code_greenlight_sha256", ""))
                or ident.get("epochs") != V62_EPOCHS
                or ident.get("pretrained", {}).get("file_sha256") != V62_BACKBONE_SHA
                or best.get("epoch") not in range(V62_VAL_INTERVAL, V62_EPOCHS + 1, V62_VAL_INTERVAL)
                or status.get("batch") != 1
                or "5090" not in status.get("gpu", "")
            ):
                raise ValueError("V6.2 chain recipe or video device differs from the locked release")
        if manifest["architecture"] == "modern":
            expansion_locked = manifest["expansion"]
            ident = status["checkpoint_identity"]
            gate = json.loads((work / "chain_identity.json").read_text())
            if (
                expansion_locked not in (2, 3)
                or (expansion is not None and expansion_locked != expansion)
                or status.get("expansion") != expansion_locked
                or status.get("architecture") != "modern"
                or ident.get("architecture") != "modern"
                or ident.get("expansion") != expansion_locked
                or gate["arguments"].get("architecture") != "modern"
                or gate["arguments"].get("expansion") != expansion_locked
                or not ident.get("modern_sources")
                or ident["modern_sources"] != gate.get("modern_sources")
            ):
                raise ValueError(
                    "Modern prediction expansion/source does not match checkpoint"
                )
        elif expansion is not None:
            raise ValueError("--expansion only matches modern predictions")
        if (
            status["status"] != "inference_complete"
            or status["ema_state_sha256"] != manifest["state_sha256"]
            or best["state_sha256"] != manifest["state_sha256"]
            or status["checkpoint_sha256"] != manifest["checkpoint_sha256"]
            or best["checkpoint_sha256"] != manifest["checkpoint_sha256"]
            or set(status["sequence_counts"]) != {Path(name).stem for name in names}
            or sum(status["sequence_counts"].values()) != 2846
            or json.loads((work / "exclusive.json").read_text())["passed"] is not True
        ):
            raise ValueError("incomplete inference or inconsistent checkpoint identity")
        if ZIP.stat().st_size != audit["archive_bytes"]:
            raise ValueError("validation ZIP length mismatch")
        data = work / "data"
        frames = {}
        with zipfile.ZipFile(ZIP) as val:
            for name, digest_gt in sorted(annotations.items()):
                gt = val.read(name)
                if hashlib.sha256(gt).hexdigest() != digest_gt:
                    raise ValueError(f"annotation SHA mismatch for {name}")
                seq = Path(name).stem
                jpg = val.read(f"VisDrone2019-VID-val/sequences/{seq}/0000001.jpg")
                frames[seq] = hashlib.sha256(jpg).hexdigest()
                for path, payload in (
                    (data / "annotations" / Path(name).name, gt),
                    (data / "sequences" / seq / "0000001.jpg", jpg),
                ):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
        results = {}
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for mode in modes:
            result = work / f"{mode}.official.json"
            subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "vid_parallel.py"),
                    "--data",
                    str(data),
                    "--predictions",
                    str(work / mode),
                    "--output",
                    str(result),
                    "--workers",
                    str(workers),
                    "--ap-only",
                    "--fast-integral",
                ],
                check=True,
                env=env,
            )
            scores = json.loads(result.read_text())
            if scores["predictions_sha256"] != {
                name: manifest["members"][f"{mode}/{name}"]["sha256"] for name in names
            }:
                raise ValueError("author scoring consumed different predictions")
            results[mode] = scores
        report = {
            "status": "complete",
            "archive_sha256": digest,
            "chain_identity_sha256": actual_chain,
            "architecture": manifest["architecture"],
            "expansion": manifest.get("expansion"),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "state_sha256": manifest["state_sha256"],
            "sequence_counts": status["sequence_counts"],
            "modern_sources": status.get("checkpoint_identity", {}).get(
                "modern_sources"
            ),
            "v61_graph_library_sha256": status.get("v61_graph_library_sha256"),
            **({"v62_graph_library_sha256": status["v62_graph_library_sha256"],
                "code_revision": gate["code_revision"]} if version=="v62" else {}),
            **(gate if frozen else {}),
            **({"code_revision": gate["code_revision"], "training_data": status["training_data"]} if version=="v7" else {}),
            "validation_source": audit["provenance"],
            "validation_revision": audit["revision"],
            "first_jpeg_sha256": frames,
            "scores": results,
        }
        final = work / "report.json"
        final.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.link(final, output)


def find_matching_archive(inbox, chain_sha256):
    matches = []
    for path in sorted(inbox.glob("v6_*_video_*.tar.gz.json")):
        try:
            receipt = json.loads(path.read_bytes())
            run_sha = receipt["members"]["chain_identity.json"]["sha256"]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
        if run_sha != chain_sha256:
            continue
        name = path.name.removesuffix(".json")
        if (
            receipt["remote_filename"] != name
            or receipt.get("status") != "awaiting_official_score"
        ):
            raise ValueError(f"Malformed transfer receipt for requested chain: {path}")
        matches.append(inbox / name)
    if len(matches) > 1:
        raise ValueError(f"Ambiguous predictions for chain {chain_sha256}: {matches}")
    if matches and matches[0].is_file():
        return matches[0]
    return None


def wait_and_score(inbox, output, workers, expansion, chain_sha256, poll_seconds, architecture=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(output.name + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            done = json.loads(output.read_bytes())
            if (
                done.get("status") != "complete"
                or done.get("chain_identity_sha256") != chain_sha256
                or (architecture is not None and done.get("architecture") != architecture)
                or (expansion is not None and done.get("expansion") != expansion)
            ):
                raise ValueError(
                    "Existing output belongs to a different or incomplete scoring run"
                )
            print(output, flush=True)
            return
        print(
            f"Waiting for chain_identity SHA-256 {chain_sha256} in {inbox}", flush=True
        )
        while (archive := find_matching_archive(inbox, chain_sha256)) is None:
            time.sleep(poll_seconds)
        print(f"Matched {archive}", flush=True)
        score(archive, output, workers, expansion, chain_sha256=chain_sha256, architecture=architecture)
        print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--wait-chain-sha256")
    parser.add_argument("--architecture", choices=("v61", "v62", "modern", "v62_frozen_frontend", "v7"))
    parser.add_argument("--inbox", type=Path, default=LOCAL_INBOX)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--expansion",
        type=int,
        choices=(3, 2),
        help="Check the expected modern expansion",
    )
    args = parser.parse_args()
    if (args.archive is None) == (args.wait_chain_sha256 is None):
        parser.error("provide exactly one archive path or --wait-chain-sha256")
    if args.wait_chain_sha256 is not None:
        digest = args.wait_chain_sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or args.poll_seconds < 1:
            parser.error(
                "waiting requires a SHA-256 digest and positive polling interval"
            )
        wait_and_score(
            args.inbox,
            args.output,
            args.workers,
            args.expansion,
            digest,
            args.poll_seconds,
            architecture=args.architecture,
        )
    else:
        if args.output.exists():
            parser.error("output already exists")
        score(args.archive, args.output, args.workers, args.expansion, architecture=args.architecture)
