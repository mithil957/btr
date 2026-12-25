"""Compatibility shim forwarding `btr.providers.copilot` to optional `btr_extras.providers.copilot`."""
import sys as _sys

import btr_extras.providers.copilot as _impl
from btr_extras.providers.copilot import *  # noqa: F403

_sys.modules[__name__] = _impl
