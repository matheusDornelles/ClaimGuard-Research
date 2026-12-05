"""Collect, train, and inspect media locally with the cross-media pilot models."""

import argparse
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
from media_dataset import collect_manifest
from media_features import EXTRACTORS
from media_models import ABSTAIN, decisions, in_range, train_medium
from PIL.Image import DecompressionBombError

EXTENSIONS = {
    "images": {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif", ".bmp", ".gif"},
    "music": {".mp3", ".flac", ".wav", ".ogg", ".opus", ".m4a", ".aac"},
    "video": {".mp4", ".webm", ".mov", ".mkv", ".avi"},
    "writing": {".txt", ".md"},
}
MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
}
SCOPE = {
    "images": "Still photographs and diffusion variants comparable to Synthbuster Plus",
    "music": "20-second music excerpts comparable to Echoes and Free Music Archive",
    "video": "Four-second clips comparable to MSVD and ComGenVid",
    "writing": "English academic abstracts comparable to the RAID abstracts subset",
}


def provenance(path):
    media_type = MIME.get(path.suffix.lower())
    if media_type is None:
        return {"status": "unsupported_format"}
    try:
        import c2pa
    except ImportError:
        return {"status": "reader_unavailable"}
    try:
        # The reader context suppresses remote manifest retrieval and OCSP requests.
        settings = c2pa.Settings.from_dict(
            {
                "core": {"allowed_network_hosts": []},
                "verify": {"remote_manifest_fetch": False, "ocsp_fetch": False},
            }
        )
        with c2pa.Context(settings=settings) as context, path.open("rb") as stream:
            with c2pa.Reader(media_type, stream, context=context) as reader:
                data = json.loads(reader.json())
    except c2pa.C2paError as error:
        if "ManifestNotFound" in type(error).__name__:
            return {"status": "no_embedded_manifest"}
        return {"status": "validation_unavailable", "detail": str(error)}
    active = data.get("active_manifest")
    manifest = data.get("manifests", {}).get(active, {})
    checks = data.get("validation_results", {}).get("activeManifest", {})
    success = {row["code"] for row in checks.get("success", [])}
    failure = {row["code"] for row in checks.get("failure", [])}
    signer = manifest.get("signature_info", {}) or {}
    return {
        "status": data.get("validation_state", "unknown"),
        "signature_valid": None if not checks else "claimSignature.validated" in success,
        "file_hash_matches": None
        if not checks
        else any(
            code in success
            for code in (
                "assertion.dataHash.match",
                "assertion.bmffHash.match",
                "assertion.boxesHash.match",
            )
        ),
        "signer_trusted": (
            True
            if "signingCredential.trusted" in success
            else False
            if "signingCredential.untrusted" in failure
            else None
        ),
        "signer": {key: signer[key] for key in ("common_name", "issuer") if key in signer},
        "actions": [
            action
            for assertion in manifest.get("assertions", [])
            if assertion["label"].startswith("c2pa.actions")
            for action in assertion.get("data", {}).get("actions", [])
        ],
    }


def inspect(
    path, directory, in_scope, variant, edit_directory=Path("artifacts/image-edit-detector")
):
    if not path.is_file():
        return {"decision": ABSTAIN, "reason": "Input is not a readable local file"}
    medium = next(
        (name for name, extensions in EXTENSIONS.items() if path.suffix.lower() in extensions), None
    )
    result = {"medium": medium, "decision": ABSTAIN, "provenance": provenance(path)}
    if medium is None:
        return dict(result, reason="Unsupported file extension")
    if variant == "three-class":
        if medium != "images":
            return dict(result, reason="The three-class model supports still images only")
        if not (edit_directory / "detector.joblib").exists():
            return dict(result, reason="No three-class model is available")
        from image_edit_detector import predict

        try:
            return dict(
                result,
                **predict(path.read_bytes(), edit_directory, in_scope),
                model_variant=variant,
            )
        except (OSError, ValueError, DecompressionBombError) as error:
            return dict(result, reason=f"Cannot extract supported features: {error}")
    report_path = directory / f"{medium}-metrics.json"
    if not report_path.exists():
        return dict(result, reason="No trained model available for this media type")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    generator = report["default_inspector_generator_holdout"]
    artifact = joblib.load(directory / f"{medium}-{generator}-{variant}.joblib")
    try:
        data = (
            path.read_text(encoding="utf-8-sig")
            if medium == "writing"
            else path.read_bytes()
            if medium == "images"
            else path
        )
        values = np.asarray(EXTRACTORS[medium](data))[None, artifact["columns"]]
    except (OSError, ValueError, subprocess.SubprocessError, DecompressionBombError) as error:
        return dict(result, reason=f"Cannot extract supported features: {error}")
    if not np.isfinite(values).all():
        return dict(result, reason="Input produced non-finite features")
    support = in_range(values, artifact["minimum"], artifact["maximum"])
    scores = artifact["model"].predict_proba(values)[:, 1]
    result.update(
        ai_generated_score=float(scores[0]),
        model_variant=variant,
        heldout_generator=generator,
        calibration_scope=SCOPE[medium],
        calibration_limits="Small balanced benchmark; scores may not transfer to other sources",
        decision=str(decisions(scores, artifact["width"], support & in_scope)[0]),
    )
    if not in_scope:
        result["reason"] = "Input has not been confirmed comparable to the calibration scope"
    elif not support[0]:
        result["reason"] = "Features fall outside the training and calibration range"
    elif result["decision"] == ABSTAIN:
        result["reason"] = "Score falls within the calibrated abstention band"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/media-detectors"))
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "train"):
        commands.add_parser(name).add_argument(
            "medium", choices=[*EXTRACTORS, "all"], default="all", nargs="?"
        )
    check = commands.add_parser("inspect")
    check.add_argument("file", type=Path)
    check.add_argument(
        "--in-scope", action="store_true", help="Confirm comparable benchmark content"
    )
    check.add_argument(
        "--variant", choices=["baseline", "augmented", "three-class"], default="baseline"
    )
    check.add_argument("--edit-model-dir", type=Path, default=Path("artifacts/image-edit-detector"))
    args = parser.parse_args()
    if args.command == "inspect":
        print(
            json.dumps(
                inspect(args.file, args.output, args.in_scope, args.variant, args.edit_model_dir),
                indent=2,
            )
        )
        return
    for medium in EXTRACTORS if args.medium == "all" else [args.medium]:
        if args.command == "collect":
            collect_manifest(medium, args.output / "data")
        else:
            train_medium(medium, args.output)


if __name__ == "__main__":
    main()
