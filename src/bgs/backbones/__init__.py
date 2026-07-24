"""Backbone adapters -> unified interface. Blocks 1 & 3: siglip.py first, then dinov2.py, mae.py, convnext.py; extract shared logic only after the 2nd adapter exists."""

from .base import Backbone, REGISTRY

# Importing an adapter module is what registers it (each appends to REGISTRY
# at import time). Config-driven code does REGISTRY[cfg.backbone.name]().
from . import siglip  # noqa: F401  registers "siglip-so400m-384"
from . import dinov2  # noqa: F401  registers "dinov2-large"
from . import mae  # noqa: F401      registers "mae-large"
from . import convnext  # noqa: F401 registers "convnext-large"
