"""
AWS SSO credential helper.

Usage
-----
From CLI tools or pytest fixtures:

    from dynQ.utils.aws_sso import ensure_sso_login

    ensure_sso_login(profile="your-aws-profile")   # no-op if already valid
"""

import subprocess
import sys


def _credentials_valid(profile: str | None = None) -> bool:
    """Return True if the current AWS credentials (for *profile*) are usable."""
    try:
        import boto3
        from botocore.exceptions import (
            ClientError,
            NoCredentialsError,
            TokenRetrievalError,
        )
        session = boto3.Session(profile_name=profile)
        sts = session.client("sts")
        sts.get_caller_identity()
        return True
    except Exception:
        return False


def ensure_sso_login(profile: str | None = None, *, use_device_code: bool = True) -> None:
    """
    Ensure AWS SSO credentials are valid; log in interactively if they are not.

    The check is a lightweight ``sts:GetCallerIdentity`` call that costs nothing
    and completes in < 1 s.  If credentials are already valid the function
    returns immediately (no subprocess, no prompt).

    When credentials are expired or missing the function spawns::

        aws sso login --profile <profile> [--use-device-code]

    with inherited stdin / stdout so the user sees the device-code URL and can
    complete the browser step.  After the subprocess exits, credentials are
    re-validated and a ``RuntimeError`` is raised if login still failed.

    Args:
        profile: AWS named profile (for example ``"your-aws-profile"``).  Pass ``None`` to use
                 the default credential chain.
        use_device_code: Pass ``--use-device-code`` to ``aws sso login``
                         (avoids automatic browser launch).  Default ``True``.

    Raises:
        RuntimeError: If ``aws sso login`` exits non-zero **or** credentials
                      are still invalid after a successful login invocation.
        FileNotFoundError: If the ``aws`` CLI is not on PATH.
    """
    if _credentials_valid(profile):
        return  # credentials already good, nothing to do

    profile_label = profile or "(default)"
    print(f"[aws_sso] Credentials for profile '{profile_label}' are expired or missing.")
    print(f"[aws_sso] Running: aws sso login --profile {profile_label}"
          + (" --use-device-code" if use_device_code else ""))

    cmd = ["aws", "sso", "login"]
    if profile:
        cmd += ["--profile", profile]
    if use_device_code:
        cmd += ["--use-device-code"]

    try:
        result = subprocess.run(cmd, check=False)
    except FileNotFoundError:
        raise FileNotFoundError(
            "The 'aws' CLI was not found on PATH.  "
            "Install it from https://aws.amazon.com/cli/"
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"'aws sso login' exited with code {result.returncode}.  "
            "Please log in manually and retry."
        )

    # Verify credentials are now valid
    if not _credentials_valid(profile):
        raise RuntimeError(
            "AWS SSO login appeared to succeed but credentials are still invalid.  "
            "Check that the profile name and region are correct."
        )

    print(f"[aws_sso] Credentials for profile '{profile_label}' are now valid.")
