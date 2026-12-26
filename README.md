# BCI Award 2027 — Causal SSVEP & Provenance-Gate Verification Bundle

Companion zero-leakage verification package containing standalone reference code, SHA-256-locked empirical proofs, sealed figure PDFs, unit tests, and an offline interactive causal replay for reviewer inspection.

## Interactive Replay

- **Live GitHub Pages replay**: [https://mohava1992-del.github.io/bci-award-2027-causal-ssvep-verification/](https://mohava1992-del.github.io/bci-award-2027-causal-ssvep-verification/)
- **Offline double-click replay**: Open `index.html` (or the byte-identical copy `demo/bci_award_2027_causal_replay.html`) directly in any modern browser. No server, network access, or installation is required.

## Quick Verification (1-Command Audit & Unit Tests)

Requires Python 3.11+ with `numpy`, `scipy`, and `pytest` (`pip install -e .`).

```bash
# 1. Verify canonical SHA-256 digests of every JSON proof, manifest, figure PDF, and replay HTML
python scripts/verify_bundle_hashes.py

# 2. Run standalone causality (1e6 future-shock invariance), incremental eTRCA parity (< 1e-10),
#    and provenance-gate unit tests
pytest -q
```

## Authors & Affiliation

- **Vahid Saqagandomabadi** (`vahid.saqagandomabadi@unipa.it`)
- **Bianca-Alexandra Costea**
- **Matin Pooladi**
- **Valentina Di Felice**

Department of Biomedicine, Neuroscience and Advanced Diagnostics (BiND), Università degli Studi di Palermo, Palermo, Italy.

## Bundle Layout

| Path | Contents |
| --- | --- |
| `index.html`, `demo/bci_award_2027_causal_replay.html` | Byte-identical offline interactive causal SSVEP replay (served at GitHub Pages root) |
| `src/vigilance_bci/` | `dynamic_ssvep.py` (incl. `IncrementalEnsembleTRCAState`), `causal_autonomic_calib.py`, `bci_provenance_gate.py` |
| `proofs/` | 7 SHA-256-verified JSON proofs, `figures_manifest.json`, `demo_manifest.json`, `claims_manuscript.md`, sealed `fig1`/`fig2` PDFs |
| `tests/` | Standalone causality, incremental eTRCA parity, and provenance-gate tests |
| `scripts/verify_bundle_hashes.py` | Zero-dependency stdlib SHA-256 integrity verifier |

## Dataset Attribution & License Table

Zero raw dataset binaries are redistributed in this repository. All empirical proof files contain aggregate statistics and metadata only.

| Dataset | DOI | Redistribution in Bundle | License / Usage Terms |
| --- | --- | --- | --- |
| **BETA** | `doi:10.3389/fnins.2020.00627` | None (aggregate metrics & illustrative excerpts only) | Non-commercial research use |
| **MMV** | `doi:10.1038/s41597-024-03729-8` | None (aggregate metrics only) | CC BY 4.0 |
| **MPD-DF** | `doi:10.1038/s41597-026-06634-4` | None (aggregate metrics only) | CC BY 4.0 |

## License Summary

Original software code in this repository is licensed under the **MIT License**. Any BETA-derived illustrative excerpts and aggregate metrics are governed exclusively by non-commercial research-use terms; see `LICENSE`.
