"""
QASMBench loader - independent implementation for loading benchmark circuits.

Provides an interface to load benchmark circuits from QASMBench directory structure.
"""

import os
import glob
from typing import List, Optional
from qiskit import QuantumCircuit
from qiskit import qasm2


class QASMBenchLoader:
    """
    Standalone loader for QASMBench circuits.

    Loads quantum circuits from QASMBench directory structure without
    any external dependencies.
    """

    def __init__(
        self,
        qasmbench_path: str,
        category: str = 'small',
        num_qubits_list: Optional[List[int]] = None,
        remove_final_measurements: bool = False
    ):
        """
        Initialize QASMBench loader.

        Args:
            qasmbench_path: Path to QASMBench directory
            category: Benchmark category ('small', 'medium', 'large')
            num_qubits_list: Filter by number of qubits (None = all)
            remove_final_measurements: Whether to remove measurement gates
        """
        self.qasmbench_path = qasmbench_path
        self.category = category
        self.num_qubits_list = num_qubits_list
        self.remove_final_measurements = remove_final_measurements

        # Load circuits from directory
        self._circuits = []
        self._names = []
        self._load_circuits()

    def _load_with_fix(self, qasm_file: str) -> QuantumCircuit:
        """
        Load QASM file with automatic fixes for common issues.

        Fixes:
        - Undefined 'q' register in measurements (replace with actual register name)
        - Undefined 'c' classical register (add definition if missing)
        - Other common QASM syntax issues
        """
        import tempfile
        import re

        # Read the QASM file
        with open(qasm_file, 'r') as f:
            qasm_content = f.read()

        # Find the quantum register name (e.g., "qreg reg[4];")
        qreg_match = re.search(r'qreg\s+(\w+)\[(\d+)\]', qasm_content)
        if not qreg_match:
            raise ValueError(f"Could not find quantum register definition in {qasm_file}")

        actual_qreg_name = qreg_match.group(1)
        num_qubits = int(qreg_match.group(2))

        # Check if classical register is defined
        creg_match = re.search(r'creg\s+(\w+)\[', qasm_content)

        fixed_content = qasm_content

        # Fix: Add classical register definition if missing
        if not creg_match:
            # Add creg definition after qreg definition
            # Find the position after the qreg line
            qreg_line_match = re.search(r'(qreg\s+\w+\[\d+\];)', fixed_content)
            if qreg_line_match:
                qreg_line_end = qreg_line_match.end()
                # Insert creg definition
                creg_def = f"\ncreg c[{num_qubits}];"
                fixed_content = fixed_content[:qreg_line_end] + creg_def + fixed_content[qreg_line_end:]

        # Fix: Replace undefined 'q[' with actual register name
        # This fixes measurement statements like "measure q[0] -> c[0];"
        fixed_content = re.sub(
            r'\bmeasure\s+q\[',
            f'measure {actual_qreg_name}[',
            fixed_content
        )

        # Also fix any gate operations that use 'q[' instead of the actual register
        fixed_content = re.sub(
            r'\b(?!qreg)(\w+)\s+q\[',  # Match any instruction followed by 'q['
            rf'\1 {actual_qreg_name}[',
            fixed_content
        )

        # Write to temporary file and load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.qasm', delete=False) as tmp:
            tmp.write(fixed_content)
            tmp_path = tmp.name

        try:
            circuit = qasm2.load(
                tmp_path,
                custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
            )
            return circuit
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)

    def _load_circuits(self):
        """Load all circuits from QASMBench directory."""
        # Find QASM files in category directory
        pattern = os.path.join(
            self.qasmbench_path,
            self.category,
            '*',
            '*.qasm'
        )

        qasm_files = glob.glob(pattern)

        if not qasm_files:
            print(f"\n[DEBUG] No QASM files found!")
            print(f"[DEBUG] Search pattern used: {os.path.abspath(pattern)}")
            print(f"[DEBUG] QASMBench root assumed at: {os.path.abspath(self.qasmbench_path)}")
            if not os.path.exists(self.qasmbench_path):
                print(f"[DEBUG] ❌ ERROR: QASMBench root directory does not exist.")
            elif not os.path.exists(os.path.join(self.qasmbench_path, self.category)):
                print(f"[DEBUG] ❌ ERROR: Category directory '{self.category}' does not exist inside QASMBench.")
            else:
                print(f"[DEBUG] Directory exists but is empty or structure doesn't match 'category/circuit/file.qasm'")

        for qasm_file in sorted(qasm_files):
            # Skip transpiled versions to avoid duplicates
            # We want to load original circuits and let dynQ do its own transpilation
            if '_transpiled.qasm' in qasm_file:
                continue

            try:
                # Try loading directly first
                try:
                    circuit = qasm2.load(
                        qasm_file,
                        custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
                    )
                except Exception as e:
                    # If loading fails, try fixing common QASM issues
                    error_msg = str(e)
                    if "'q' is not defined" in error_msg or "'c' is not defined" in error_msg:
                        circuit = self._load_with_fix(qasm_file)
                    else:
                        raise

                # Filter by qubit count if specified
                if self.num_qubits_list is not None:
                    if circuit.num_qubits not in self.num_qubits_list:
                        continue

                # Remove measurements if requested
                if self.remove_final_measurements:
                    circuit.remove_final_measurements()

                # Extract name from filename (without .qasm extension)
                # Use filename instead of directory name to handle multiple files per directory
                name = os.path.splitext(os.path.basename(qasm_file))[0]

                self._circuits.append(circuit)
                self._names.append(name)

            except Exception as e:
                # Skip circuits that fail to load
                print(f"Warning: Could not load {qasm_file}: {e}")

    def __len__(self) -> int:
        """Number of circuits in the benchmark."""
        return len(self._circuits)

    def __getitem__(self, index) -> QuantumCircuit:
        """Get circuit by index."""
        return self._circuits[index]

    def get(self, name: str) -> Optional[QuantumCircuit]:
        """
        Get circuit by name.

        Args:
            name: Circuit name

        Returns:
            QuantumCircuit if found, None otherwise
        """
        try:
            idx = self._names.index(name)
            return self._circuits[idx]
        except ValueError:
            return None

    @property
    def circ_list(self) -> List[QuantumCircuit]:
        """List of all circuits."""
        return self._circuits

    @property
    def circ_name_list(self) -> List[str]:
        """List of all circuit names."""
        return self._names


def load_qasmbench_circuits(
    qasmbench_path: str = "../QASMBench",
    category: str = "small",
    exclude_tests: Optional[set] = None
) -> tuple:
    """
    Load QASMBench circuits with exclusions.

    Args:
        qasmbench_path: Path to QASMBench directory
        category: Benchmark category
        exclude_tests: Set of circuit names to exclude

    Returns:
        Tuple of (loader, filtered_circuits, circuit_names)
    """
    if exclude_tests is None:
        # Default exclusions - circuits with classical control flow
        # These circuits typically require special handling not supported in standard execution
        exclude_tests = {
            'ipea_n2', 'inverseqft_n4', 'vqe_uccsd_n4', 'pea_n5',
            'qec_sm_n5', 'shor_n5', 'vqe_uccsd_n6', 'hhl_n7', 'sat_n7',
            'vqe_uccsd_n8', 'qpe_n9', 'adder_n10', 'hhl_n10', 'cc_n12',
            'hhl_n14', 'factor247_n15', 'bwt_n21', 'vqe_n24', 'bb84_n8'
        }

    loader = QASMBenchLoader(
        qasmbench_path=qasmbench_path,
        category=category,
        remove_final_measurements=False  # Keep measurements for benchmarking
    )

    # Filter out excluded circuits and handle load errors
    filtered_circuits = []
    circuit_names = []

    for i in range(len(loader)):
        try:
            circuit = loader[i]
            name = loader.circ_name_list[i] if loader.circ_name_list else f"circuit_{i}"

            if name not in exclude_tests:
                filtered_circuits.append(circuit)
                circuit_names.append(name)
        except Exception as e:
            # Skip circuits that fail to load
            print(f"Warning: Skipping circuit {i} due to load error: {e}")
            continue

    return loader, filtered_circuits, circuit_names
