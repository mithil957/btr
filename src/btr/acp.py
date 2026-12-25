"""Compatibility shim forwarding `btr.acp` to optional `btr_extras.acp`."""
import sys as _sys

import btr_extras.acp as _impl
from btr_extras.acp import *  # noqa: F403

_sys.modules[__name__] = _impl
