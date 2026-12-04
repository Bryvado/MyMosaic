"""Which renderer draws the window, and whether to go easy on it.

On a machine with no GPU, OpenGL is done in software (Mesa's llvmpipe or
softpipe) and every pixel the interface paints is paid for on the CPU, the
same CPU the search is using. "Light rendering" is the interface drawn with
as few painted pixels as it can be; see RenderMixin for what that changes.

Nothing here touches Dear PyGui, so the decision can be tested without a
window.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from typing import Optional

ENV_VAR = "MOSAIC_SOFTWARE_RENDER"
SOFTWARE_MARKERS = ("llvmpipe", "softpipe")
_GL_RENDERER = 0x1F01


def is_software_renderer(renderer: str) -> bool:
    """Is this GL_RENDERER string one of Mesa's software rasterizers?"""
    name = (renderer or "").lower()
    return any(marker in name for marker in SOFTWARE_MARKERS)


def env_override(environ=None) -> Optional[bool]:
    """``MOSAIC_SOFTWARE_RENDER``: 1 forces light rendering on, 0 forces it
    off, anything else (or unset) leaves the decision to detection."""
    value = (os.environ if environ is None else environ).get(ENV_VAR, "")
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return None


def gl_renderer() -> str:
    """GL_RENDERER of the OpenGL context current on this thread, or "".

    Call it on the interface thread once the viewport is shown: that is when
    Dear PyGui's context exists and is current. Only Linux draws through
    OpenGL here (Windows uses Direct3D, macOS Metal), so elsewhere there is
    no string to read and the answer is "".
    """
    if not sys.platform.startswith("linux"):
        return ""
    for name in ("libGL.so.1", "libOpenGL.so.0", ctypes.util.find_library("GL")):
        if not name:
            continue
        try:
            get_string = ctypes.CDLL(name).glGetString
        except (OSError, AttributeError):
            continue
        get_string.restype = ctypes.c_char_p
        get_string.argtypes = [ctypes.c_uint]
        try:
            value = get_string(_GL_RENDERER)
        except Exception:
            continue
        if value:
            return value.decode("utf-8", "replace")
    return ""


def decide(renderer: str, env: Optional[bool],
           saved: Optional[bool]) -> tuple[bool, str]:
    """(light rendering on?, why) from the three things that can say so.

    The environment variable wins, because it is how a session is forced one
    way without touching saved settings; then the choice the user last made
    with the Appearance toggle; then the renderer itself.
    """
    if env is not None:
        return env, f"{ENV_VAR}={'1' if env else '0'}"
    if saved is not None:
        return saved, "saved Appearance setting"
    if is_software_renderer(renderer):
        return True, "software renderer detected"
    return False, "hardware renderer" if renderer else "renderer not reported"
