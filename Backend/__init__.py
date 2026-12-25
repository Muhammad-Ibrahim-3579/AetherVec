from Backend.engine.config import EngineConfig, build_index
from typing import Optional
class VectorEngine:
    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self._config = config or EngineConfig()
        self._index = build_index(self._config)
        # ... keep your existing metadata / id index setup here