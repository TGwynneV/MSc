"""daimonion: dual-mode hidden-state probing for LLM faithfulness hallucination."""

from daimonion.config import apply_runtime_environment

__version__ = "0.1.0"

# Must run before any submodule imports huggingface_hub/transformers (they read env at import time).
apply_runtime_environment()
