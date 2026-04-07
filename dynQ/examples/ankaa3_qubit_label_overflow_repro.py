"""
Minimal reproduction of the ValidationException on Rigetti Ankaa-3.

Provider: qiskit-braket-provider
Device:   Rigetti Ankaa-3 (arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3)

=== BUG SUMMARY ===

backend.num_qubits == 82, so Qiskit "accepts" circuit qubit indices 0..81 as valid.
However, backend.qubit_labels maps:

    index 80 -> physical label 82
    index 81 -> physical label 83

Braket validates circuit width as:
    max(used_physical_labels) + 1  <=  paradigm.qubitCount  (== 82)

Using Qiskit index 81 produces physical label 83, so:
    max_used = 83 -> 83 + 1 = 84 > 82 -> ValidationException.

=== HOW TO RUN ===

Prerequisites:
    pip install -e ./qiskit-braket-provider
    aws sso login --profile <your_profile>   (or set AWS_ACCESS_KEY_ID / SECRET)

Edit AWS_PROFILE / AWS_DEFAULT_REGION below, then:
    python ankaa3_qubit_label_overflow_repro.py

NOTE: Submitting to Ankaa-3 will incur AWS Braket charges.
      The circuit is designed to hit the error immediately during task creation,
      before any quantum computation is performed.
"""
import os

# Uncomment when using a named SSO profile.
# os.environ.setdefault("AWS_PROFILE", "your-aws-profile")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

from qiskit import QuantumCircuit
from qiskit_braket_provider import BraketProvider

# ---------------------------------------------------------------------------
# 1.  Connect and inspect the label mismatch
# ---------------------------------------------------------------------------
provider = BraketProvider()
backend  = provider.get_backend("Ankaa-3")

n       = backend.num_qubits                                    # 82
labels  = backend.qubit_labels                                  # (0,1,...,41,43,...,47,49,...,83)
qcount  = backend._device.properties.paradigm.qubitCount        # 82

print("=" * 60)
print("Qubit label analysis for Rigetti Ankaa-3")
print("=" * 60)
print(f"  backend.num_qubits          : {n}")
print(f"  len(qubit_labels)           : {len(labels)}")
print(f"  min(qubit_labels)           : {min(labels)}")
print(f"  max(qubit_labels)           : {max(labels)}")      # 83 — EXCEEDS qubitCount
print(f"  paradigm.qubitCount         : {qcount}")
print()

# The two "dangerous" Qiskit indices
for qi in [n - 2, n - 1]:                                     # 80, 81
    phys = labels[qi]
    limit_exceeded = (phys + 1) > qcount
    print(f"  qubit_labels[{qi}] = {phys:2d}  →  "
          f"Braket would count {phys + 1} qubits  "
          f"{'<= OK' if not limit_exceeded else '> qubitCount=82  ← OVERFLOW'}")
print()

# ---------------------------------------------------------------------------
# 2.  Build adder_n4 (the exact circuit that fails in production)
#     QASMBench adder_n4: 4-qubit ripple-carry adder
# ---------------------------------------------------------------------------
def make_adder_n4() -> QuantumCircuit:
    """
    4-qubit ripple-carry adder (QASMBench adder_n4).

    Topology:
        q[0], q[1] = carry bits
        q[2], q[3] = input/output bits
    Implements one step of a binary adder with majority / unmajority gates.
    """
    qc = QuantumCircuit(4, 4, name="adder_n4")
    qc.x(0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    qc.ccx(2, 1, 0)
    qc.cx(0, 3)
    qc.ccx(3, 1, 0)
    qc.cx(0, 2)
    qc.cx(0, 1)
    qc.measure([0, 1, 2, 3], [0, 1, 2, 3])
    return qc

adder_n4 = make_adder_n4()
print(f"adder_n4: {adder_n4.num_qubits} qubits, {adder_n4.depth()} depth")

# ---------------------------------------------------------------------------
# 3.  Embed adder_n4 in a full-width n-qubit combined circuit,
#     mapping its 4 virtual qubits to the TOP of the register (indices 78..81).
#
#     This is exactly what DynQ's CircuitCombiner does when the hypervisor
#     allocates adder_n4 to a community containing qubits near index 80/81.
# ---------------------------------------------------------------------------
offset  = n - adder_n4.num_qubits   # 82 - 4 = 78
combined = QuantumCircuit(n, adder_n4.num_clbits, name="combined_adder_n4")
combined.compose(
    adder_n4,
    qubits=list(range(offset, offset + adder_n4.num_qubits)),   # [78, 79, 80, 81]
    clbits=list(range(adder_n4.num_clbits)),
    inplace=True,
)

used_qiskit_indices = sorted(
    combined.find_bit(q).index
    for inst in combined.data
    for q in inst.qubits
)
used_physical_labels = [labels[i] for i in used_qiskit_indices]

print()
print("Combined circuit (adder_n4 at top of 82-qubit register):")
print(f"  Qiskit qubit indices used  : {used_qiskit_indices}")     # [78, 79, 80, 81]
print(f"  Physical labels (Braket)   : {used_physical_labels}")    # [80, 81, 82, 83]
print(f"  max(labels) + 1            : {max(used_physical_labels) + 1}")  # 84
print(f"  paradigm.qubitCount        : {qcount}")                  # 82
print(f"  Result                     : 84 > 82  → ValidationException expected")
print()

# ---------------------------------------------------------------------------
# 4.  Submit — expect ValidationException: "Used 84 qubits > 82"
# ---------------------------------------------------------------------------
print("Submitting to Ankaa-3 ...")
try:
    job = backend.run(combined, shots=10)
    print(f"[UNEXPECTED] Job submitted without error: {job.job_id()}")
    print("The bug may have been fixed — please verify the device labels still show the mismatch.")
except Exception as exc:
    msg = str(exc)
    print(f"[EXPECTED ERROR] {msg}")
    if "Used 84 qubits" in msg and "82" in msg:
        print()
        print("✓ Bug confirmed: qubit_labels maps Qiskit index 81 → physical label 83,")
        print("  causing Braket to count 84 qubits (83+1) for a device with qubitCount=82.")

# ---------------------------------------------------------------------------
# 5.  Show the minimal two-qubit equivalent that GUARANTEES the same failure
#     without needing any particular allocation — useful for offline testing.
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("Minimal 2-qubit repro (same label overflow, simpler circuit):")
print("=" * 60)
mini = QuantumCircuit(n, 2)
mini.h(n - 2)          # Qiskit index 80 → physical label 82
mini.cx(n - 2, n - 1)  # Qiskit index 81 → physical label 83
mini.measure([n - 2, n - 1], [0, 1])

print(f"  mini circuit uses Qiskit qubits [{n-2}, {n-1}]")
print(f"  physical labels               [{labels[n-2]}, {labels[n-1]}]")
print(f"  Braket qubit count            {labels[n-1] + 1}  (> qubitCount={qcount})")
print()
print("Submitting mini circuit ...")
try:
    job2 = backend.run(mini, shots=10)
    print(f"[UNEXPECTED] Job submitted: {job2.job_id()}")
except Exception as exc2:
    print(f"[EXPECTED ERROR] {exc2}")
