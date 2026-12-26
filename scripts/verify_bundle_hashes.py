#!/usr/bin/env python3
"""Zero-dependency stdlib SHA-256 integrity verifier for the public verification bundle.

Checks:
  1. Canonical payload SHA-256 (L007 recursive string-key serialization) for all 6 JSON proofs
     and both sealed manifests (`figures_manifest.json`, `demo_manifest.json`).
  2. Cross-links in `figures_manifest.json` (`source_proof_sha256`) and exact file SHA-256 + byte
     sizes of `fig1_award_ssvep_pareto_and_latency.pdf` and `fig2_award_provenance_and_autonomic.pdf`.
  3. Exact file SHA-256 + byte size of `demo/bci_award_2027_causal_replay.html` AND root
     `index.html` against `demo_manifest.json`, plus byte-for-byte identity between the two.

Exits 0 only on 100% match.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_PROOF_JSONS = (
    "proofs/all70_beta_audit.json",
    "proofs/ssvep_pareto_all88.json",
    "proofs/latency_1000pkt_dual_branch_proof.json",
    "proofs/provenance_gate_benchmark.json",
    "proofs/all50_causal_calibration.json",
    "proofs/sprint4b_facts.json",
    "proofs/sprint5c_audit_fixes.json",
    "proofs/figures_manifest.json",
    "proofs/demo_manifest.json",
)

SEALED_FIGURE_PDFS = (
    "fig1_award_ssvep_pareto_and_latency.pdf",
    "fig2_award_provenance_and_autonomic.pdf",
)

REPLAY_NAME = "bci_award_2027_causal_replay.html"


def stringify_keys(obj: Any) -> Any:
    """Recursively stringify dict keys for round-trip-invariant canonical JSON hashing."""
    if isinstance(obj, dict):
        return {str(k): stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [stringify_keys(v) for v in obj]
    return obj


def canon_sha256(payload: Any) -> str:
    norm = stringify_keys(payload)
    encoded = json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle(bundle_root: Path) -> list[str]:
    errors: list[str] = []
    loaded_digests: dict[str, str] = {}
    loaded_docs: dict[str, dict[str, Any]] = {}

    # 1. Canonical payload SHA-256 of every required JSON proof & manifest
    for rel in REQUIRED_PROOF_JSONS:
        path = bundle_root / rel
        if not path.is_file():
            errors.append(f"MISSING_FILE: {rel}")
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"UNREADABLE_JSON: {rel} ({exc})")
            continue
        if not isinstance(doc, dict) or "payload" not in doc or "sha256" not in doc:
            errors.append(f"INVALID_PROOF_SCHEMA: {rel}")
            continue
        computed = canon_sha256(doc["payload"])
        stored = doc["sha256"]
        if computed != stored:
            errors.append(f"CANON_SHA256_MISMATCH: {rel} stored={stored} computed={computed}")
        loaded_digests[path.name] = stored
        loaded_docs[rel] = doc

    # 2. Verify sealed figure PDFs & source proof cross-links against figures_manifest.json
    fig_manifest = loaded_docs.get("proofs/figures_manifest.json")
    if fig_manifest is not None:
        payload = fig_manifest["payload"]
        for src_name, expected_sha in payload.get("source_proof_sha256", {}).items():
            actual_sha = loaded_digests.get(src_name)
            if actual_sha is None:
                errors.append(f"FIG_MANIFEST_MISSING_SOURCE_PROOF: {src_name}")
            elif actual_sha != expected_sha:
                errors.append(
                    f"FIG_MANIFEST_SOURCE_SHA256_MISMATCH: {src_name} expected={expected_sha} actual={actual_sha}"
                )
        figures = payload.get("figures", {})
        for pdf_name in SEALED_FIGURE_PDFS:
            meta = figures.get(pdf_name)
            pdf_path = bundle_root / "proofs" / pdf_name
            if not isinstance(meta, dict):
                errors.append(f"FIG_MANIFEST_MISSING_ENTRY: {pdf_name}")
                continue
            if not pdf_path.is_file():
                errors.append(f"MISSING_FIGURE_PDF: proofs/{pdf_name}")
                continue
            actual_size = pdf_path.stat().st_size
            actual_sha = file_sha256(pdf_path)
            if actual_size != int(meta.get("size_bytes", -1)):
                errors.append(
                    f"FIGURE_SIZE_MISMATCH: proofs/{pdf_name} expected={meta.get('size_bytes')} actual={actual_size}"
                )
            if actual_sha != meta.get("sha256"):
                errors.append(
                    f"FIGURE_SHA256_MISMATCH: proofs/{pdf_name} expected={meta.get('sha256')} actual={actual_sha}"
                )

    # 3. Verify root index.html and demo/bci_award_2027_causal_replay.html against demo_manifest.json
    demo_manifest = loaded_docs.get("proofs/demo_manifest.json")
    if demo_manifest is not None:
        artifacts = demo_manifest["payload"].get("artifacts", {})
        replay_meta = artifacts.get(REPLAY_NAME)
        if not isinstance(replay_meta, dict):
            errors.append(f"DEMO_MANIFEST_MISSING_ENTRY: {REPLAY_NAME}")
        else:
            expected_size = int(replay_meta.get("size_bytes", -1))
            expected_sha = str(replay_meta.get("sha256", ""))
            replay_paths = (bundle_root / "index.html", bundle_root / "demo" / REPLAY_NAME)
            raw_copies: list[bytes] = []
            for rp in replay_paths:
                rel_rp = rp.relative_to(bundle_root).as_posix()
                if not rp.is_file():
                    errors.append(f"MISSING_REPLAY_HTML: {rel_rp}")
                    continue
                data = rp.read_bytes()
                raw_copies.append(data)
                actual_sha = hashlib.sha256(data).hexdigest()
                if len(data) != expected_size:
                    errors.append(f"REPLAY_SIZE_MISMATCH: {rel_rp} expected={expected_size} actual={len(data)}")
                if actual_sha != expected_sha:
                    errors.append(f"REPLAY_SHA256_MISMATCH: {rel_rp} expected={expected_sha} actual={actual_sha}")
            if len(raw_copies) == 2 and raw_copies[0] != raw_copies[1]:
                errors.append("REPLAY_COPY_MISMATCH: index.html != demo/bci_award_2027_causal_replay.html")

    return errors


def main() -> int:
    bundle_root = Path(__file__).resolve().parents[1]
    errors = verify_bundle(bundle_root)
    if errors:
        print(f"verify_bundle_hashes: FAIL ({len(errors)} errors)")
        for err in errors:
            print(f"  FAIL {err}")
        return 1
    print(
        f"verify_bundle_hashes: PASS "
        f"(proofs_and_manifests={len(REQUIRED_PROOF_JSONS)}, figure_pdfs={len(SEALED_FIGURE_PDFS)}, replay_copies=2)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
