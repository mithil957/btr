"""Compatibility shim forwarding `btr.providers.agy` to optional `btr_extras.providers.agy`."""
import sys as _sys

import btr_extras.providers.agy as _impl
from btr_extras.providers.agy import *  # noqa: F403

_sys.modules[__name__] = _impl
