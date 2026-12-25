"""Compatibility shim forwarding `btr.importers.agy` to optional `btr_extras.importers.agy`."""
import sys as _sys

import btr_extras.importers.agy as _impl
from btr_extras.importers.agy import *  # noqa: F403

_sys.modules[__name__] = _impl
