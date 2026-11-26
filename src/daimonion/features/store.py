"""Layer-major, resumable on-disk store for extracted hidden states.

Layout of one *segment* (one extraction job: one model fingerprint x one example set x one mode)::

    features/{model_fp}/{segment_id}/
        manifest.json          # what produced these features (model, revision, precision, ...)
        keys.parquet           # one row per example: ids, keys, token counts, resolved positions
        done.npy               # bool[N] — rows fully written (replaced atomically after each chunk)
        extras/*.parquet       # per-chunk scalar statistics (e.g. log-prob baseline features)
        {position}/L{nn}.npy   # float16 memmap [N, hidden_size] for each position and layer

Storing each (position, layer) as its own file means a layer sweep reads one small file at a time
instead of every example's full activation stack.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

FP16_MAX = 65504.0


class StoreError(RuntimeError):
    pass


def layer_name(layer_index: int) -> str:
    """0-based decoder layer index -> file stem (matches ``hidden_states[i + 1]`` numbering)."""
    return f"L{layer_index + 1:02d}"


@dataclass(frozen=True)
class SegmentSpec:
    positions: tuple[str, ...]
    layers: tuple[int, ...]
    hidden_size: int
    manifest: dict[str, Any]


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(payload)
    os.replace(partial, path)


def _save_done(path: Path, done: npt.NDArray[np.bool_]) -> None:
    partial = path.with_name(path.name + ".partial.npy")
    np.save(partial, done)
    os.replace(partial, path)


class SegmentWriter:
    """Create or resume a segment and write feature rows by index."""

    def __init__(self, root: Path, spec: SegmentSpec, keys: pd.DataFrame) -> None:
        if "row" not in keys.columns or not np.array_equal(
            keys["row"].to_numpy(), np.arange(len(keys))
        ):
            raise StoreError("keys must have a 'row' column equal to 0..N-1")
        self.root = root
        self.spec = spec
        self.n_rows = len(keys)
        manifest = {
            **spec.manifest,
            "positions": list(spec.positions),
            "layers": [layer_name(i) for i in spec.layers],
            "hidden_size": spec.hidden_size,
            "n_rows": self.n_rows,
        }
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing.pop("complete", None)
            if existing != manifest:
                raise StoreError(
                    f"Existing segment at {root} was produced by a different configuration"
                )
            stored_keys = pd.read_parquet(root / "keys.parquet")
            if not stored_keys["feature_key"].equals(keys["feature_key"]):
                raise StoreError(f"Existing segment at {root} has different rows")
            mode = "r+"
        else:
            root.mkdir(parents=True, exist_ok=True)
            keys.to_parquet(root / "keys.parquet", index=False)
            _save_done(root / "done.npy", np.zeros(self.n_rows, dtype=bool))
            _atomic_write_bytes(
                manifest_path, json.dumps({**manifest, "complete": False}, indent=2).encode()
            )
            mode = "w+"

        (root / "extras").mkdir(exist_ok=True)
        self._maps: dict[tuple[str, int], np.memmap[Any, np.dtype[np.float16]]] = {}
        for position in spec.positions:
            (root / position).mkdir(exist_ok=True)
            for layer in spec.layers:
                path = root / position / f"{layer_name(layer)}.npy"
                self._maps[(position, layer)] = np.lib.format.open_memmap(
                    path, mode=mode, dtype=np.float16, shape=(self.n_rows, spec.hidden_size)
                )
        self._done = np.load(root / "done.npy")
        self._chunk = len(list((root / "extras").glob("*.parquet")))

    def pending_rows(self) -> npt.NDArray[np.int64]:
        return np.flatnonzero(~self._done).astype(np.int64)

    def write(
        self,
        rows: npt.NDArray[np.int64],
        features: dict[str, npt.NDArray[np.float32]],
        extras: pd.DataFrame | None = None,
    ) -> None:
        """Write rows; ``features[position]`` is fp32 [n_layers, len(rows), hidden_size]."""
        for position in self.spec.positions:
            block = features[position]
            expected = (len(self.spec.layers), len(rows), self.spec.hidden_size)
            if block.shape != expected:
                raise StoreError(f"{position}: got shape {block.shape}, expected {expected}")
            if not np.isfinite(block).all():
                raise StoreError(f"{position}: non-finite hidden state values")
            peak = float(np.abs(block).max())
            if peak >= FP16_MAX:
                raise StoreError(f"{position}: |value| {peak} exceeds the float16 range")
            for slot, layer in enumerate(self.spec.layers):
                self._maps[(position, layer)][rows] = block[slot].astype(np.float16)
        for mm in self._maps.values():
            mm.flush()
        if extras is not None:
            if len(extras) != len(rows):
                raise StoreError("extras must have one row per written row")
            extras.assign(row=rows).to_parquet(
                self.root / "extras" / f"chunk_{self._chunk:06d}.parquet", index=False
            )
            self._chunk += 1
        self._done[rows] = True
        _save_done(self.root / "done.npy", self._done)

    def finalise(self) -> None:
        if not self._done.all():
            raise StoreError(f"{int((~self._done).sum())} rows are still pending")
        self.close()
        manifest_path = self.root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["complete"] = True
        _atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode())

    def close(self) -> None:
        for mm in self._maps.values():
            mm.flush()
        self._maps.clear()


class Segment:
    """Read-only access to a completed segment."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest: dict[str, Any] = json.loads(
            (root / "manifest.json").read_text(encoding="utf-8")
        )
        if not self.manifest.get("complete"):
            raise StoreError(f"Segment {root} is incomplete; resume the extraction first")
        self.keys = pd.read_parquet(root / "keys.parquet")

    @property
    def positions(self) -> list[str]:
        return list(self.manifest["positions"])

    @property
    def layers(self) -> list[str]:
        return list(self.manifest["layers"])

    def load(self, position: str, layer: str, mmap: bool = True) -> npt.NDArray[np.float16]:
        path = self.root / position / f"{layer}.npy"
        array: npt.NDArray[np.float16] = np.load(path, mmap_mode="r" if mmap else None)
        return array

    def extras(self) -> pd.DataFrame:
        chunks = sorted((self.root / "extras").glob("*.parquet"))
        if not chunks:
            return pd.DataFrame({"row": np.arange(len(self.keys))})
        frame = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
        return frame.sort_values("row").drop_duplicates("row", keep="last").reset_index(drop=True)
