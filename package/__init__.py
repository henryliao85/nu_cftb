"""
package: tools for Virasoro recursion and conformal field theory bootstrap.

This top-level package exposes the main submodules:

    import package
    from package import mm_module
    from package.virasoro_recursion import env_th, virasoro_rec

For most advanced or experimental functionality, you can import directly from
the submodules (e.g. ``package.virasoro_recursion``).
"""

from importlib import metadata as _metadata

# Re-export important submodules so users can do:
#   import package
#   package.mm_module ...
#   package.virasoro_recursion ...
from . import mm_module
from . import virasoro_recursion

__all__ = [
    "mm_module",
    "virasoro_recursion",
]

# Expose a __version__ attribute that matches the installed distribution.
# When running from a source tree without installation, fall back gracefully.
try:
    __version__ = _metadata.version("package")
except _metadata.PackageNotFoundError:  # pragma: no cover - best-effort only
    __version__ = "0.0.0"
