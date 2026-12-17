from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("pf3dxrd")   # from pyproject.toml, set at install
except PackageNotFoundError:            # not installed (source tree only)
    __version__ = "unknown"

from . import crystal_structure
from . import grain_stress_fit
from . import peak_mapping
from . import phase_mapping
from . import pixelmap
from . import orientation
from . import utils
from . import odf
