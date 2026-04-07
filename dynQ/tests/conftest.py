"""
pytest configuration and shared fixtures for DynQ tests.

Braket fixture selection
------------------------
--braket-backend controls which backend the Braket tests use:

  local      (default) BraketLocalBackend – no AWS credentials, free, CI-safe
  sv1                  BraketProvider/SV1 – AWS credentials needed, small cost
  ankaa-3              BraketProvider/Ankaa-3 – real QPU, costs money

Examples:
  pytest dynQ/tests/test_braket_sanity.py -v
  pytest dynQ/tests/test_braket_sanity.py -v --braket-backend sv1
  pytest dynQ/tests/test_braket_sanity.py -v --braket-backend ankaa-3
"""

import os
import pytest

# ---------------------------------------------------------------------------
# CLI options
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption(
        "--braket-backend",
        default="local",
        choices=["local", "sv1", "ankaa-3", "ankaa-2"],
        help=(
            "Braket backend for integration tests: "
            "'local' (BraketLocalBackend, no AWS needed), "
            "'sv1' (managed Braket simulator), "
            "'ankaa-3' / 'ankaa-2' (real QPU)."
        ),
    )
    parser.addoption(
        "--aws-profile",
        default=None,
        help="AWS SSO/credential profile (for sv1 / ankaa-* backends)",
    )
    parser.addoption(
        "--aws-region",
        default="us-east-1",
        help="AWS region (for sv1 / ankaa-* backends)",
    )


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "braket_local: test uses BraketLocalBackend (no AWS credentials required)"
    )
    config.addinivalue_line(
        "markers",
        "braket_remote: test requires real AWS credentials"
    )
    config.addinivalue_line(
        "markers",
        "integration: end-to-end integration test (may be slow)"
    )
    config.addinivalue_line(
        "markers",
        "qpu: test runs on a real QPU and incurs charges"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def braket_backend_name(request):
    """Return the backend name selected via --braket-backend."""
    mapping = {
        "local":   "local",
        "sv1":     "SV1",
        "ankaa-3": "Ankaa-3",
        "ankaa-2": "Ankaa-2",
    }
    return mapping[request.config.getoption("--braket-backend")]


@pytest.fixture(scope="session")
def braket_backend(request, braket_backend_name):
    """
    Provide a Qiskit-compatible Braket backend for tests.

    - 'local': uses BraketLocalBackend (no AWS credentials, CI-safe).
    - anything else: uses BraketProvider (AWS credentials required).

    Skip automatically if qiskit-braket-provider is not installed.
    """
    try:
        from qiskit_braket_provider import BraketLocalBackend, BraketProvider
    except ImportError:
        pytest.skip("qiskit-braket-provider not installed")

    if braket_backend_name == "local":
        # BraketLocalBackend: runs on the local machine, no AWS needed.
        # Uses Braket's local state-vector simulator by default.
        return BraketLocalBackend(name="default")

    # Remote backend: need AWS credentials
    profile = request.config.getoption("--aws-profile") or os.environ.get("AWS_PROFILE")
    region = request.config.getoption("--aws-region") or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

    if profile:
        os.environ["AWS_PROFILE"] = profile
    os.environ["AWS_DEFAULT_REGION"] = region

    # Auto-refresh SSO credentials if expired
    try:
        from dynQ.utils.aws_sso import ensure_sso_login
        ensure_sso_login(profile=profile)
    except (RuntimeError, FileNotFoundError) as exc:
        pytest.skip(f"AWS SSO login failed: {exc}")

    try:
        provider = BraketProvider()
        backend = provider.get_backend(braket_backend_name)
        return backend
    except Exception as exc:
        pytest.skip(f"Could not connect to Braket backend '{braket_backend_name}': {exc}")


@pytest.fixture(scope="session")
def fake_backend():
    """
    Pure Qiskit fake backend (GenericBackendV2) – no AWS, no IBM.
    Used for testing DynQ allocation logic independent of any provider.
    """
    from qiskit.providers.fake_provider import GenericBackendV2
    # 32 qubits ≈ Ankaa-3 size; fully connected for simplicity
    return GenericBackendV2(num_qubits=32)
