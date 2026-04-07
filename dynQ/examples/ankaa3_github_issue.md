# Bug Report: Ankaa-3 qubit-label overflow

**Provider**: `qiskit-braket-provider`
**Device**: Rigetti Ankaa-3
**Minimal repro**: `ankaa3_qubit_label_overflow_repro.py`

## Error

```text
An error occurred (ValidationException) when calling the CreateQuantumTask operation:
Used 84 qubits, which is more than the device qubit count of 82
```

## Root Cause

Ankaa-3 reports 82 active qubits, but its physical qubit labels are not
contiguous:

```text
Labels:  0, 1, ..., 41,      43, 44, 45, 46, 47,      49, 50, ..., 83
Missing:              42                           48
```

The highest physical label is 83, while `paradigm.qubitCount` is 82.

In `adapter.py`, `_qpu_target()` creates a contiguous Qiskit index space from
the physical labels:

```python
indices = {q: i for i, q in enumerate(sorted(topology.nodes))}
target = _SubstitutedTarget(num_qubits=len(indices), ...)
```

For Ankaa-3 this sets `backend.num_qubits = 82`, which makes Qiskit indices
0 through 81 valid. Later, `BraketAwsBackend.__init__()` stores the original
physical labels:

```python
self._qubit_labels = tuple(sorted(self._device.topology_graph.nodes))
```

That creates the following mapping:

| Qiskit index | Physical label | `label + 1` | `qubitCount` | Valid for Braket? |
|---:|---:|---:|---:|---|
| 79 | 81 | 82 | 82 | Yes |
| 80 | 82 | 83 | 82 | No |
| 81 | 83 | 84 | 82 | No |

Braket validates circuit width as:

```text
max(used_physical_labels) + 1 <= paradigm.qubitCount
```

Using Qiskit index 81 therefore maps to physical label 83, and Braket counts
the circuit as using 84 qubits on an 82-qubit device.

## Minimal Example

```python
qc = QuantumCircuit(82, 2)
qc.h(80)         # Qiskit index 80 maps to physical label 82
qc.cx(80, 81)    # Qiskit index 81 maps to physical label 83
qc.measure([80, 81], [0, 1])
backend.run(qc, shots=10)
```

This fails during task creation before QPU time is consumed.

## Possible Fixes

### Option A: trim `num_qubits` in `_qpu_target()`

Only expose physical qubits whose label satisfies `label + 1 <= qubitCount`:

```python
safe_nodes = [
    q for q in sorted(topology.nodes)
    if q + 1 <= properties.paradigm.qubitCount
]
indices = {q: i for i, q in enumerate(safe_nodes)}
target = _SubstitutedTarget(num_qubits=len(indices), ...)
```

For Ankaa-3 this would expose 80 Qiskit indices instead of 82 and avoid the
overflow labels.

### Option B: validate inside `_translate_to_braket()`

Raise a clear local error before the Braket API call if a Qiskit index maps to
a physical label outside the device limit.

### Option C: filter `qubit_labels`

Filter `self._qubit_labels` in `BraketAwsBackend.__init__()` so labels greater
than or equal to `paradigm.qubitCount` are not exposed.

## Affected Devices

Any backend with non-contiguous physical labels can hit this if:

```text
max(physical_label) + 1 > paradigm.qubitCount
```

Known case:

| Device | Active qubits | Max label | `qubitCount` | Overflow |
|---|---:|---:|---:|---|
| Ankaa-3 | 82 | 83 | 82 | Yes |
| Ankaa-2 | 84 | 83 | 84 | No |
