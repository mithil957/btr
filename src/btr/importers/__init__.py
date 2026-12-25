"""Compatibility shim forwarding `btr.importers` to optional `btr_extras.importers`."""
import sys as _sys

import btr_extras.importers as _impl
from btr_extras.importers import *  # noqa: F403

_sys.modules[__name__] = _impl
