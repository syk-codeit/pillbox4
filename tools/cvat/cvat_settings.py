"""CVAT production settings for the private PillBox4 editor."""

from .production import *  # noqa: F403
from .production import AUTHENTICATION_BACKENDS

AUTHENTICATION_BACKENDS = [
    "cvat.apps.iam.pillbox4_viewer.PillBox4ViewerBackend",
    *AUTHENTICATION_BACKENDS,
]
CSRF_TRUSTED_ORIGINS = [
    *globals().get("CSRF_TRUSTED_ORIGINS", []),
    "https://sykim.tail671b6e.ts.net",
]
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
