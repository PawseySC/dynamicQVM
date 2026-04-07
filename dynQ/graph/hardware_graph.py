"""
Hardware graph representation for quantum devices.

This module provides graph-based abstractions for physical quantum hardware,
representing qubits as nodes and couplers as edges with associated properties.
"""

from dataclasses import dataclass, field
from typing import Dict, Set, List, Tuple, Optional, Any
import networkx as nx
import numpy as np


@dataclass
class QubitProperties:
    """Properties of a physical qubit."""

    qubit_id: int
    t1: Optional[float] = None              # T1 relaxation time (μs)
    t2: Optional[float] = None              # T2 dephasing time (μs)
    single_qubit_error: Optional[float] = None  # Single-qubit gate error rate
    readout_error: Optional[float] = None   # Measurement error rate
    frequency: Optional[float] = None       # Qubit frequency (GHz)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def quality_score(self) -> float:
        """
        Compute overall quality score for this qubit.
        Lower is better (based on error rates).
        """
        errors = []
        if self.single_qubit_error is not None:
            errors.append(self.single_qubit_error)
        if self.readout_error is not None:
            errors.append(self.readout_error)

        if not errors:
            return 1.0  # Default if no data

        return np.mean(errors)


@dataclass
class CouplerProperties:
    """Properties of a coupler (two-qubit gate) between qubits."""

    qubit_pair: Tuple[int, int]
    gate_error: Optional[float] = None      # Two-qubit gate error rate
    gate_duration: Optional[float] = None   # Gate duration (ns)
    gate_type: str = "cx"                   # Gate type: cx, ecr, cz, etc.
    directional: bool = False               # Whether gate is directional
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def quality_score(self) -> float:
        """
        Compute overall quality score for this coupler.
        Lower is better (based on error rate).
        """
        if self.gate_error is not None:
            return self.gate_error
        return 1.0  # Default if no data


class HardwareGraph:
    """
    Graph representation of physical quantum hardware.

    Represents the device as G_phys = (V_phys, E_phys) where:
    - Nodes are physical qubits with QubitProperties
    - Edges are couplers with CouplerProperties

    This abstraction is topology-agnostic and works with any coupling graph.
    """

    def __init__(self, name: str = "hardware", directed: bool = False):
        """
        Initialize hardware graph.

        Args:
            name: Name of this hardware configuration
            directed: Whether to use directed graph (for directional gates)
        """
        self.name = name
        self.directed = directed
        self.graph = nx.DiGraph() if directed else nx.Graph()
        self._qubit_props: Dict[int, QubitProperties] = {}
        self._coupler_props: Dict[Tuple[int, int], CouplerProperties] = {}

    def add_qubit(self, qubit_id: int, properties: Optional[QubitProperties] = None):
        """
        Add a physical qubit to the graph.

        Args:
            qubit_id: Physical qubit identifier
            properties: QubitProperties object (created with defaults if None)
        """
        if properties is None:
            properties = QubitProperties(qubit_id=qubit_id)

        self._qubit_props[qubit_id] = properties
        self.graph.add_node(qubit_id, properties=properties)

    def add_coupler(self, q1: int, q2: int, properties: Optional[CouplerProperties] = None):
        """
        Add a coupler (two-qubit gate capability) between qubits.

        Args:
            q1: First qubit ID
            q2: Second qubit ID
            properties: CouplerProperties object (created with defaults if None)
        """
        # Ensure qubits exist
        if q1 not in self._qubit_props:
            self.add_qubit(q1)
        if q2 not in self._qubit_props:
            self.add_qubit(q2)

        if properties is None:
            properties = CouplerProperties(qubit_pair=(q1, q2))

        edge_key = (q1, q2)
        self._coupler_props[edge_key] = properties
        self.graph.add_edge(q1, q2, properties=properties)

        # For undirected graphs, also store reverse direction
        if not self.directed:
            self._coupler_props[(q2, q1)] = properties

    def get_qubit_properties(self, qubit_id: int) -> Optional[QubitProperties]:
        """Get properties of a specific qubit."""
        return self._qubit_props.get(qubit_id)

    def get_coupler_properties(self, q1: int, q2: int) -> Optional[CouplerProperties]:
        """Get properties of a specific coupler."""
        return self._coupler_props.get((q1, q2))

    @property
    def num_qubits(self) -> int:
        """Total number of qubits in the hardware."""
        return self.graph.number_of_nodes()

    @property
    def num_couplers(self) -> int:
        """Total number of couplers in the hardware."""
        return self.graph.number_of_edges()

    @property
    def qubits(self) -> Set[int]:
        """Set of all qubit IDs."""
        return set(self.graph.nodes())

    @property
    def coupling_map(self) -> List[List[int]]:
        """
        Get coupling map in Qiskit format.

        Returns:
            List of [q1, q2] pairs representing available two-qubit gates
        """
        return [[q1, q2] for q1, q2 in self.graph.edges()]

    def induced_subgraph(self, qubits: Set[int]) -> 'HardwareGraph':
        """
        Extract induced subgraph for a subset of qubits.

        Args:
            qubits: Set of qubit IDs to include

        Returns:
            New HardwareGraph containing only specified qubits and their couplers
        """
        subgraph = HardwareGraph(
            name=f"{self.name}_subgraph",
            directed=self.directed
        )

        # Add qubits
        for q in qubits:
            if q in self._qubit_props:
                subgraph.add_qubit(q, self._qubit_props[q])

        # Add couplers between qubits in the subset
        for q1, q2 in self.graph.edges():
            if q1 in qubits and q2 in qubits:
                props = self._coupler_props.get((q1, q2))
                subgraph.add_coupler(q1, q2, props)

        return subgraph

    def get_neighbors(self, qubit_id: int) -> Set[int]:
        """Get all qubits connected to the given qubit."""
        if qubit_id not in self.graph:
            return set()
        return set(self.graph.neighbors(qubit_id))

    def is_connected(self, qubits: Optional[Set[int]] = None) -> bool:
        """
        Check if the graph (or subgraph) is connected.

        Args:
            qubits: Optional subset to check. If None, checks entire graph.

        Returns:
            True if (sub)graph is connected
        """
        if qubits is None:
            graph_to_check = self.graph
        else:
            graph_to_check = self.graph.subgraph(qubits)

        if self.directed:
            return nx.is_weakly_connected(graph_to_check)
        else:
            return nx.is_connected(graph_to_check)

    def avg_gate_error(self, qubits: Optional[Set[int]] = None) -> float:
        """
        Compute average two-qubit gate error for the graph or subgraph.

        Args:
            qubits: Optional subset. If None, uses entire graph.

        Returns:
            Average gate error, or 1.0 if no error data available
        """
        errors = []

        if qubits is None:
            edges = self.graph.edges()
        else:
            subgraph = self.graph.subgraph(qubits)
            edges = subgraph.edges()

        for q1, q2 in edges:
            props = self._coupler_props.get((q1, q2))
            if props and props.gate_error is not None:
                errors.append(props.gate_error)

        return np.mean(errors) if errors else 1.0

    def avg_readout_error(self, qubits: Optional[Set[int]] = None) -> float:
        """
        Compute average readout error for the graph or subgraph.

        Args:
            qubits: Optional subset. If None, uses entire graph.

        Returns:
            Average readout error, or 1.0 if no error data available
        """
        errors = []

        qubits_to_check = qubits if qubits is not None else self.qubits

        for q in qubits_to_check:
            props = self._qubit_props.get(q)
            if props and props.readout_error is not None:
                errors.append(props.readout_error)

        return np.mean(errors) if errors else 1.0

    def connectivity_score(self, qubits: Optional[Set[int]] = None) -> float:
        """
        Compute connectivity score (edge density) for graph or subgraph.

        Args:
            qubits: Optional subset. If None, uses entire graph.

        Returns:
            Edge density (0 to 1, where 1 is fully connected)
        """
        if qubits is None:
            graph_to_check = self.graph
        else:
            graph_to_check = self.graph.subgraph(qubits)

        n = graph_to_check.number_of_nodes()
        if n <= 1:
            return 0.0

        m = graph_to_check.number_of_edges()
        max_edges = n * (n - 1) / 2 if not self.directed else n * (n - 1)

        return m / max_edges if max_edges > 0 else 0.0

    @classmethod
    def from_qiskit_backend(cls, backend) -> 'HardwareGraph':
        """
        Create HardwareGraph from a Qiskit backend.

        Args:
            backend: Qiskit BackendV2 object (e.g., from IBM Quantum)

        Returns:
            HardwareGraph populated with backend topology and calibration data
        """
        # Determine if gates are directional
        basis_gates = backend.operation_names
        directed = 'ecr' in basis_gates  # ECR gates are typically directional

        hw_graph = cls(name=backend.name, directed=directed)

        # Determine the effective qubit count.  qiskit-braket-provider may
        # report more topology nodes than the device's actual active qubit
        # limit (e.g. 84 vs 82 for Ankaa-3).  Additionally, non-contiguous
        # physical labels (gaps at positions 42, 48) mean that the last
        # few Qiskit indices map to physical labels >= num_qubits, which
        # triggers Braket's max_label+1 validation.  See the docstring of
        # _effective_num_qubits in qiskit_backend.py for details.
        effective_num_qubits = backend.num_qubits
        try:
            # For Braket QPUs, qubitCount and qubit_labels are both available.
            # Use them together: count only physical labels that satisfy
            #   label < qubitCount
            # so that Braket's validation (max_label + 1 <= qubitCount) is
            # never triggered for any Qiskit index we expose.
            # This also handles unpatched qiskit-braket-provider builds where
            # backend.num_qubits may still equal the topology size (84 for
            # Ankaa-3) rather than the safe count (80).
            _qc = backend._device.properties.paradigm.qubitCount
            _lbls = backend.qubit_labels
            if isinstance(_qc, int) and _qc > 0 and _lbls is not None:
                safe = sum(1 for lbl in _lbls if lbl < _qc)
                if safe < effective_num_qubits:
                    effective_num_qubits = safe
            elif isinstance(_qc, int) and 0 < _qc < effective_num_qubits:
                effective_num_qubits = _qc
        except Exception:
            pass

        # ── Pre-extract Braket calibration data ──────────────────────────────
        # BraketAwsBackend does not implement backend.properties(), so the
        # standard Qiskit IBM-style calibration path below yields no data.
        # Read T1/T2/readout/gate-error directly from the Braket device's
        # standardized schema (same source used by adapter.py::_qpu_target).
        #
        # _braket_1q: physical_label(int) → {t1, t2, readout_error, single_qubit_error}
        # _braket_2q: (phys_q1, phys_q2)  → best gate_error across all gate types
        _braket_1q: Dict[int, Dict[str, Optional[float]]] = {}
        _braket_2q: Dict[Tuple[int, int], float] = {}
        _braket_labels = getattr(backend, "qubit_labels", None)
        try:
            from braket.device_schema.standardized_gate_model_qpu_device_properties_v1 import (
                StandardizedGateModelQpuDeviceProperties as _BraketStdV1,
            )
            from braket.device_schema.standardized_gate_model_qpu_device_properties_v2 import (
                StandardizedGateModelQpuDeviceProperties as _BraketStdV2,
            )
            _std = backend._device.properties.standardized
            if isinstance(_std, (_BraketStdV1, _BraketStdV2)):
                for label_str, p in _std.oneQubitProperties.items():
                    label = int(label_str)
                    cal: Dict[str, Optional[float]] = {"t1": None, "t2": None,
                                                       "readout_error": None,
                                                       "single_qubit_error": None}
                    try:
                        # Braket stores T1/T2 in seconds; DynQ uses µs
                        cal["t1"] = p.T1.value * 1e6 if p.T1 else None
                        cal["t2"] = p.T2.value * 1e6 if p.T2 else None
                    except Exception:
                        pass
                    for fid in p.oneQubitFidelity:
                        name = fid.fidelityType.name.lower()
                        if name == "readout":
                            cal["readout_error"] = 1.0 - fid.fidelity
                        elif "readout_error" not in name:
                            # Take the worst (highest) error across fidelity entries
                            err = 1.0 - fid.fidelity
                            if cal["single_qubit_error"] is None or err > cal["single_qubit_error"]:
                                cal["single_qubit_error"] = err
                    _braket_1q[label] = cal
                for edge_str, p in _std.twoQubitProperties.items():
                    q_phys = [int(q) for q in edge_str.split("-")]
                    if len(q_phys) != 2:
                        continue
                    best_err: Optional[float] = None
                    for fid in p.twoQubitGateFidelity:
                        err = 1.0 - fid.fidelity
                        if best_err is None or err < best_err:
                            best_err = err
                    if best_err is not None:
                        _braket_2q[tuple(q_phys)] = best_err          # type: ignore[assignment]
                        _braket_2q[(q_phys[1], q_phys[0])] = best_err  # undirected
        except Exception:
            pass
        # ─────────────────────────────────────────────────────────────────────

        # Add all qubits with properties
        for qubit_id in range(effective_num_qubits):
            props = QubitProperties(qubit_id=qubit_id)

            # Try to get calibration data — IBM BackendV2 style
            if hasattr(backend, 'properties') and backend.properties() is not None:
                backend_props = backend.properties()

                # T1 and T2
                try:
                    props.t1 = backend_props.t1(qubit_id)
                    props.t2 = backend_props.t2(qubit_id)
                except:
                    pass

                # Readout error
                try:
                    props.readout_error = backend_props.readout_error(qubit_id)
                except:
                    pass

                # Single-qubit gate error (use sx or x gate)
                try:
                    if 'sx' in basis_gates:
                        props.single_qubit_error = backend_props.gate_error('sx', qubit_id)
                    elif 'x' in basis_gates:
                        props.single_qubit_error = backend_props.gate_error('x', qubit_id)
                except:
                    pass

                # Frequency
                try:
                    props.frequency = backend_props.frequency(qubit_id)
                except:
                    pass

            # Braket-specific calibration (fills in when IBM path yields nothing)
            if _braket_labels is not None and qubit_id < len(_braket_labels):
                phys = _braket_labels[qubit_id]
                cal = _braket_1q.get(phys, {})
                if props.t1 is None and cal.get("t1") is not None:
                    props.t1 = cal["t1"]
                if props.t2 is None and cal.get("t2") is not None:
                    props.t2 = cal["t2"]
                if props.readout_error is None and cal.get("readout_error") is not None:
                    props.readout_error = cal["readout_error"]
                if props.single_qubit_error is None and cal.get("single_qubit_error") is not None:
                    props.single_qubit_error = cal["single_qubit_error"]

            hw_graph.add_qubit(qubit_id, props)

        # Add couplers from coupling map
        coupling_map = backend.coupling_map
        n_qubits = effective_num_qubits  # already probed above
        if coupling_map is not None:
            for edge in coupling_map:
                q1, q2 = edge
                # Skip edges that reference qubits outside the declared qubit
                # range.  Some QPU providers (e.g. qiskit-braket-provider for
                # Rigetti Ankaa-3) include coupling-map entries whose qubit
                # indices exceed num_qubits-1 because the chip has more
                # physical positions than active qubits.  Silently adding
                # those out-of-range qubits via add_coupler() corrupts the
                # hardware graph and causes downstream IndexError or qubit-
                # count overflows in CircuitCombiner.
                if q1 >= n_qubits or q2 >= n_qubits:
                    continue
                coupler_props = CouplerProperties(
                    qubit_pair=(q1, q2),
                    directional=directed
                )

                # Determine gate type
                if 'ecr' in basis_gates:
                    coupler_props.gate_type = 'ecr'
                elif 'cx' in basis_gates:
                    coupler_props.gate_type = 'cx'
                elif 'cz' in basis_gates:
                    coupler_props.gate_type = 'cz'

                # Get gate error and duration — IBM BackendV2 style
                if hasattr(backend, 'properties') and backend.properties() is not None:
                    backend_props = backend.properties()
                    try:
                        coupler_props.gate_error = backend_props.gate_error(
                            coupler_props.gate_type, (q1, q2)
                        )
                    except:
                        pass

                    try:
                        coupler_props.gate_duration = backend_props.gate_length(
                            coupler_props.gate_type, (q1, q2)
                        )
                    except:
                        pass

                # Braket-specific gate error (fills in when IBM path yields nothing)
                if coupler_props.gate_error is None and _braket_labels is not None:
                    try:
                        phys_q1 = _braket_labels[q1]
                        phys_q2 = _braket_labels[q2]
                        err = _braket_2q.get((phys_q1, phys_q2))
                        if err is not None:
                            coupler_props.gate_error = err
                    except Exception:
                        pass

                hw_graph.add_coupler(q1, q2, coupler_props)

        else:
            # No coupling map (e.g. fully-connected simulators like AWS SV1/DM1).
            # Synthesise a 2-D grid topology so that community detection can
            # partition qubits into non-overlapping atomic units.
            # All edges carry zero error because the simulator is ideal.
            import math
            n = effective_num_qubits
            if n > 1:
                cols = math.ceil(math.sqrt(n))
                gate_type = 'cx' if 'cx' in basis_gates else 'cz'
                for q in range(n):
                    # Horizontal: connect q → q+1 (skip row boundaries)
                    if (q + 1) % cols != 0 and q + 1 < n:
                        hw_graph.add_coupler(q, q + 1, CouplerProperties(
                            qubit_pair=(q, q + 1),
                            gate_error=0.0,
                            gate_type=gate_type,
                        ))
                    # Vertical: connect q → q+cols
                    if q + cols < n:
                        hw_graph.add_coupler(q, q + cols, CouplerProperties(
                            qubit_pair=(q, q + cols),
                            gate_error=0.0,
                            gate_type=gate_type,
                        ))

        return hw_graph

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'HardwareGraph':
        """
        Create HardwareGraph from configuration dictionary.

        Args:
            config: Dictionary with keys:
                - 'name': str
                - 'directed': bool
                - 'qubits': List[Dict] with qubit properties
                - 'couplers': List[Dict] with coupler properties

        Returns:
            HardwareGraph populated from config
        """
        hw_graph = cls(
            name=config.get('name', 'hardware'),
            directed=config.get('directed', False)
        )

        # Add qubits
        for qubit_data in config.get('qubits', []):
            props = QubitProperties(**qubit_data)
            hw_graph.add_qubit(props.qubit_id, props)

        # Add couplers
        for coupler_data in config.get('couplers', []):
            q1, q2 = coupler_data['qubit_pair']
            props = CouplerProperties(**coupler_data)
            hw_graph.add_coupler(q1, q2, props)

        return hw_graph

    def to_config(self) -> Dict[str, Any]:
        """
        Export HardwareGraph to configuration dictionary.

        Returns:
            Dictionary suitable for JSON serialization
        """
        return {
            'name': self.name,
            'directed': self.directed,
            'qubits': [
                {
                    'qubit_id': props.qubit_id,
                    't1': props.t1,
                    't2': props.t2,
                    'single_qubit_error': props.single_qubit_error,
                    'readout_error': props.readout_error,
                    'frequency': props.frequency,
                    'metadata': props.metadata
                }
                for props in self._qubit_props.values()
            ],
            'couplers': [
                {
                    'qubit_pair': props.qubit_pair,
                    'gate_error': props.gate_error,
                    'gate_duration': props.gate_duration,
                    'gate_type': props.gate_type,
                    'directional': props.directional,
                    'metadata': props.metadata
                }
                for edge in self.graph.edges()
                for props in [self._coupler_props.get(edge)]
                if props is not None
            ]
        }

    def __repr__(self) -> str:
        return f"HardwareGraph(name='{self.name}', qubits={self.num_qubits}, couplers={self.num_couplers})"
