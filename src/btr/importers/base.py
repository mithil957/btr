"""Compatibility shim forwarding `btr.importers.base` to optional `btr_extras.importers.base`."""
import sys as _sys

import btr_extras.importers.base as _impl
from btr_extras.importers.base import *  # noqa: F403

_sys.modules[__name__] = _impl
