"""Authenticate the existing PillBox4 viewer account in this CVAT instance."""

from hashlib import sha256
from hmac import compare_digest
from pathlib import Path

from django.contrib.auth import get_user_model
from django.contrib.auth.backends import ModelBackend


USERNAME = "pillbox4"
CREDENTIAL_DIGEST = Path("/run/pillbox4-viewer/digest")


class PillBox4ViewerBackend(ModelBackend):
    def authenticate(self, request, username=None, password=None, **kwargs):
        if username != USERNAME or not isinstance(password, str):
            return None
        try:
            expected = bytes.fromhex(CREDENTIAL_DIGEST.read_text().strip())
            credential = "{}:{}".format(USERNAME, password).encode("utf-8")
        except (OSError, ValueError):
            return None
        if len(expected) != 32 or not compare_digest(sha256(credential).digest(), expected):
            return None
        user = get_user_model().objects.filter(username=USERNAME).first()
        return user if user is not None and self.user_can_authenticate(user) else None
