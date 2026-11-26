"""Frozen, fingerprinted probe artifacts.

An artifact is everything needed to score new examples, and nothing that could drift:
the selected (position, layer, C), the fitted weights and standardisation, Platt calibration, the
decision threshold, and the *fingerprint* of the features it was trained on (model id, revision,
precision, prompt template and its hash). Scoring features from any other configuration is refused.

On disk: ``probe.json`` (metadata) + ``probe.safetensors`` (arrays). The artifact id is the SHA-256
of both, so any edit to either is detected at load time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from safetensors.numpy import load_file, save_file

from daimonion.evaluation.protocol import Calibration, Candidate, NestedResult
from daimonion.features.store import Segment
from daimonion.probes.linear import LogisticProbe, ProbeState

ARTIFACT_VERSION = 1
FINGERPRINT_KEYS = (
    "model_key",
    "hf_id",
    "revision",
    "precision",
    "template_id",
    "template_hash",
    "mode",
)


class ArtifactError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProbeArtifact:
    artifact_id: str
    candidate: Candidate
    state: ProbeState
    calibration: Calibration
    threshold: float
    fingerprint: dict[str, Any]
    training: dict[str, Any]
    estimate: dict[str, Any]
    protocol: dict[str, Any]
    provenance: dict[str, Any]

    def check_compatible(self, segment: Segment, ignore: tuple[str, ...] = ()) -> None:
        """Refuses features unlike the training features; ``ignore`` names keys a deliberate,
        logged cross-condition evaluation may let differ (only ``precision`` is allowed)."""
        if not set(ignore) <= {"precision"}:
            raise ArtifactError(f"Only 'precision' may be ignored, not {sorted(ignore)}")
        segment_fp = fingerprint_of(segment)
        mismatched = {
            k: (self.fingerprint.get(k), segment_fp.get(k))
            for k in FINGERPRINT_KEYS
            if k not in ignore and self.fingerprint.get(k) != segment_fp.get(k)
        }
        if mismatched:
            raise ArtifactError(
                f"Artifact {self.artifact_id[:12]} does not match segment: {mismatched}"
            )
        if (
            self.candidate.position not in segment.positions
            or self.candidate.layer not in segment.layers
        ):
            raise ArtifactError(f"Segment lacks {self.candidate.position}/{self.candidate.layer}")

    def score(
        self, segment: Segment, rows: npt.NDArray[np.int64], ignore: tuple[str, ...] = ()
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """(raw, calibrated) P(hallucinated) for the given segment rows."""
        self.check_compatible(segment, ignore)
        features = np.asarray(
            segment.load(self.candidate.position, self.candidate.layer), dtype=np.float32
        )
        raw = LogisticProbe.from_state(self.state).predict_proba(features[rows])
        return raw, self.calibration.apply(raw)


def fingerprint_of(segment: Segment) -> dict[str, Any]:
    return {k: segment.manifest.get(k) for k in FINGERPRINT_KEYS}


def _arrays(state: ProbeState) -> dict[str, npt.NDArray[np.float64]]:
    return {"mean": state.mean, "scale": state.scale, "weight": state.weight}


def _digest(meta: dict[str, Any], arrays: dict[str, npt.NDArray[np.float64]]) -> str:
    h = hashlib.sha256(json.dumps(meta, sort_keys=True, default=str).encode("utf-8"))
    for name in sorted(arrays):
        h.update(name.encode("utf-8"))
        h.update(np.ascontiguousarray(arrays[name], dtype=np.float64).tobytes())
    return h.hexdigest()


def build_artifact(
    result: NestedResult,
    segment: Segment,
    training: dict[str, Any],
    provenance: dict[str, Any],
) -> ProbeArtifact:
    state = result.final_state
    estimate = result.outer_estimate
    meta: dict[str, Any] = {
        "version": ARTIFACT_VERSION,
        "candidate": asdict(result.final_candidate),
        "state": {
            "bias": state.bias,
            "C": state.C,
            "converged": state.converged,
            "iterations": state.iterations,
        },
        "calibration": asdict(result.calibration),
        "threshold": result.threshold,
        "fingerprint": fingerprint_of(segment),
        "training": training,
        "estimate": {
            "method": "nested grouped CV (outer out-of-fold)",
            "auroc": estimate.estimate,
            "auroc_low": estimate.low,
            "auroc_high": estimate.high,
            "n_boot": estimate.n_boot,
        },
        "protocol": asdict(result.config),
        "provenance": {**provenance, "created": datetime.now(UTC).isoformat()},
    }
    return _from_meta(meta, _arrays(state), _digest(meta, _arrays(state)))


def _from_meta(
    meta: dict[str, Any], arrays: dict[str, npt.NDArray[np.float64]], artifact_id: str
) -> ProbeArtifact:
    s = meta["state"]
    state = ProbeState(
        mean=arrays["mean"],
        scale=arrays["scale"],
        weight=arrays["weight"],
        bias=float(s["bias"]),
        C=float(s["C"]),
        converged=bool(s["converged"]),
        iterations=int(s["iterations"]),
    )
    return ProbeArtifact(
        artifact_id=artifact_id,
        candidate=Candidate(**meta["candidate"]),
        state=state,
        calibration=Calibration(**meta["calibration"]),
        threshold=float(meta["threshold"]),
        fingerprint=meta["fingerprint"],
        training=meta["training"],
        estimate=meta["estimate"],
        protocol=meta["protocol"],
        provenance=meta["provenance"],
    )


def _meta(artifact: ProbeArtifact) -> dict[str, Any]:
    s = artifact.state
    return {
        "version": ARTIFACT_VERSION,
        "candidate": asdict(artifact.candidate),
        "state": {"bias": s.bias, "C": s.C, "converged": s.converged, "iterations": s.iterations},
        "calibration": asdict(artifact.calibration),
        "threshold": artifact.threshold,
        "fingerprint": artifact.fingerprint,
        "training": artifact.training,
        "estimate": artifact.estimate,
        "protocol": artifact.protocol,
        "provenance": artifact.provenance,
    }


def save_artifact(artifact: ProbeArtifact, directory: Path) -> Path:
    target = directory / artifact.artifact_id[:16]
    target.mkdir(parents=True, exist_ok=False)
    save_file(_arrays(artifact.state), str(target / "probe.safetensors"))
    payload = {"artifact_id": artifact.artifact_id, **_meta(artifact)}
    (target / "probe.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return target


def load_artifact(path: Path) -> ProbeArtifact:
    payload = json.loads((path / "probe.json").read_text(encoding="utf-8"))
    claimed = payload.pop("artifact_id")
    if payload.get("version") != ARTIFACT_VERSION:
        raise ArtifactError(f"Unsupported artifact version {payload.get('version')}")
    arrays = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in load_file(str(path / "probe.safetensors")).items()
    }
    actual = _digest(payload, arrays)
    if actual != claimed:
        raise ArtifactError(f"Artifact at {path} has been modified (hash mismatch)")
    return _from_meta(payload, arrays, claimed)
