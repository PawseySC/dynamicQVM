# DynQ Test Guide

Run the default suite:

```bash
pytest dynQ/tests/ -v
```

## Test Files

| File | Purpose |
|---|---|
| `test_allocation_state.py` | Allocation bookkeeping and state transitions |
| `test_braket_sanity.py` | Braket local, managed simulator, and QPU paths |
| `test_circuit_combiner.py` | Circuit combining and result demultiplexing |
| `test_community_detection.py` | Atomic-unit discovery behavior |
| `test_hardware_graph.py` | Backend topology and calibration graph loading |
| `test_integration.py` | End-to-end allocation and execution flows |
| `test_qvm_request.py` | Logical QVM request validation |
| `test_scoring.py` | Atomic-unit scoring and ranking |
| `conftest.py` | Pytest fixtures and Braket CLI options |

## Braket Test Tiers

| Tier | Command | Credentials | Cost |
|---|---|---|---|
| Local | `pytest dynQ/tests/test_braket_sanity.py -v -m braket_local` | No | Free |
| SV1 | `pytest -v --braket-backend sv1 --aws-profile your-aws-profile` | AWS | Low |
| Ankaa-3 | `pytest -v --braket-backend ankaa-3 --aws-profile your-aws-profile --aws-region us-west-1` | AWS | QPU charges |

The default test run uses the local Braket backend when
`qiskit-braket-provider` is installed. Remote Braket tests are skipped unless a
remote backend and AWS profile are supplied.

## Useful Commands

```bash
# Core local tests only
pytest dynQ/tests/ -v -m "not braket_remote and not qpu"

# Braket local path only
pytest dynQ/tests/test_braket_sanity.py -v -m braket_local

# Managed simulator
pytest dynQ/tests/test_braket_sanity.py -v \
  --braket-backend sv1 \
  --aws-profile your-aws-profile \
  --aws-region us-east-1

# Real QPU
pytest dynQ/tests/test_braket_sanity.py -v \
  --braket-backend ankaa-3 \
  --aws-profile your-aws-profile \
  --aws-region us-west-1
```
