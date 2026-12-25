"""Engine configuration and index factory for AetherVec."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from Backend.engine.indexes.base_index import BaseIndex
from Backend.engine.indexes.brute_force import BruteForceIndex
from Backend.engine.indexes.hnsw import HNSWIndex
from Backend.engine.indexes.kd_tree import KDTreeIndex
from Backend.engine.indexes.lsh import LSHIndex


VALID_INDEX_TYPES = ("brute_force", "kd_tree", "lsh", "hnsw")


@dataclass
class EngineConfig:
    """Single config object to control which index the engine uses."""

    index_type: str = "hnsw"
    dim: Optional[int] = None
    index_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index_type = self.index_type.lower().strip()
        if self.index_type not in VALID_INDEX_TYPES:
            raise ValueError(
                f"Unknown index_type {self.index_type!r}. "
                f"Choose from: {', '.join(VALID_INDEX_TYPES)}"
            )


def build_index(config: EngineConfig) -> BaseIndex:
    """Instantiate the configured BaseIndex implementation."""
    params = dict(config.index_params)
    if config.dim is not None and "dim" not in params:
        params["dim"] = config.dim

    if config.index_type == "brute_force":
        return BruteForceIndex()
    if config.index_type == "kd_tree":
        return KDTreeIndex(**params)
    if config.index_type == "lsh":
        return LSHIndex(**params)
    if config.index_type == "hnsw":
        return HNSWIndex(**params)

    raise ValueError(f"Unsupported index_type: {config.index_type!r}")