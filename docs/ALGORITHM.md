# DynQ Algorithm Notes

DynQ maps a batch of small quantum circuits onto disjoint regions of a larger
backend. The workflow has four stages:

1. Build a calibrated hardware graph.
2. Discover candidate atomic units.
3. Allocate circuits to available units online.
4. Combine the circuits into one backend submission and demultiplex results.

## Hardware Graph

`dynQ.graph.hardware_graph.HardwareGraph` converts backend topology and
calibration data into an undirected graph:

- Nodes represent backend qubits.
- Edges represent two-qubit couplers.
- Node attributes store readout error and coherence data when available.
- Edge attributes store gate error and gate duration when available.

The graph builder also handles provider-specific quirks. For Braket backends
with non-contiguous physical labels, DynQ computes an effective usable qubit
range so circuit construction does not target labels rejected by Braket
validation.

## Atomic-Unit Discovery

Atomic units are connected qubit regions that are large enough for requested
circuits and have acceptable calibration quality.

The default discovery method uses Louvain community detection on the hardware
graph. Candidate regions are then scored by:

- connectivity density inside the region;
- average two-qubit gate error;
- readout quality;
- error uniformity across the region.

After scoring, DynQ selects a non-overlapping set of units with greedy set
packing. This keeps the online allocator simple: each accepted unit can be
assigned independently without qubit conflicts.

## Online Allocation

`dynQ.online.allocator.QVMAllocator` receives `LogicalQVMRequest` objects and
chooses an available atomic unit for each circuit. The allocator currently
supports:

- `best_fit`: choose the smallest high-scoring unit that satisfies the request;
- `first_fit`: choose the first available unit that satisfies the request;
- `smallest_fit`: choose the smallest available unit regardless of score.

Allocation state is stored in `AllocationState`. It tracks occupied qubits,
program IDs, deallocation, and summary statistics.

## Circuit Combining

`dynQ.compiler.circuit_combiner.CircuitCombiner` creates a single physical
`QuantumCircuit` with the backend qubit count. For each allocated circuit it:

1. maps logical qubits to the allocated physical region;
2. creates a dedicated classical register;
3. appends the circuit instructions with remapped qubits and classical bits;
4. records each circuit's classical-bit width for result splitting.

When the backend returns counts for the combined circuit, DynQ slices each
bitstring from right to left using the stored classical-bit widths. This
produces one counts dictionary per original circuit.

## Execution Paths

`dynQ.compiler.qiskit_backend.QiskitBackendRunner` uses two execution paths:

- IBM backends use Qiskit Runtime `SamplerV2`.
- Other Qiskit-compatible backends use `backend.run()`, including Braket
  backends from `qiskit-braket-provider`.

Both paths use the same circuit-combining and demultiplexing interface.

## Fidelity Workflow

Benchmark fidelity analysis compares sampled results with ideal noiseless
probability distributions:

1. `generate_ideal.py` creates reference distributions with Aer.
2. `dynq_runner.py` or `run_baseline.py` produces sampled counts.
3. `analyze_fidelity.py` normalizes counts and computes L1 distance.
4. Fidelity is reported as `1 - L1 / 2`.

The checked-in benchmark result files and cached backend `.pkl` state support
reproducing these reports without refetching all backend metadata.
