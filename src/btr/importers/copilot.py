"""Compatibility shim forwarding `btr.importers.copilot` to optional `btr_extras.importers.copilot`."""
import sys as _sys

import btr_extras.importers.copilot as _impl
from btr_extras.importers.copilot import *  # noqa: F403

_sys.modules[__name__] = _impl
