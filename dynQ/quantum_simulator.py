"""
Unified quantum circuit simulator
Supports both online and offline modes
"""
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional, List
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit.providers.exceptions import QiskitBackendNotFoundError

# Try to load dotenv for .env file support
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class QuantumSimulator:
    """Unified quantum circuit simulator class"""
    
    def __init__(
        self,
        backend_name: str = "ibm_kingston",
        token: Optional[str] = None,
        pkl_dir: str = "cache/backends",
        pkl_filename: Optional[str] = None,
        use_timestamp: bool = True,
        device: str = "CPU"
    ):
        """
        Initialize simulator
        
        Args:
            backend_name: Backend name
            token: IBM Quantum token (if None, will try to read from .env file or environment variables)
            pkl_dir: Directory to save pickle files
            pkl_filename: Pickle filename (if None, uses timestamped filename)
            use_timestamp: Whether to use timestamp in filename (default True)
            device: Simulation device, "CPU" or "GPU" (default "CPU")
        """
        self.backend_name = backend_name
        
        # Load token from .env file if not provided
        if token is None:
            token = os.getenv("QISKIT_IBM_TOKEN") or os.getenv("IBM_QUANTUM_TOKEN")
        
        self.token = token
        self.pkl_dir = Path(pkl_dir)
        self.use_timestamp = use_timestamp
        self.device = device
        
        if pkl_filename:
            self.pkl_filename = pkl_filename
            self.pkl_path = self.pkl_dir / self.pkl_filename
        else:
            # If filename not specified, use timestamped filename
            if use_timestamp:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.pkl_filename = f"{backend_name}_backend_data_{timestamp}.pkl"
            else:
                self.pkl_filename = f"{backend_name}_backend_data.pkl"
            self.pkl_path = self.pkl_dir / self.pkl_filename
        
        self.service = None
        self.backend = None
        self.sim_backend = None
        
    def _get_service(self):
        """Get or create QiskitRuntimeService"""
        if self.service is None:
            if self.token:
                self.service = QiskitRuntimeService(channel="ibm_quantum_platform", token=self.token)
            else:
                self.service = QiskitRuntimeService()
        return self.service
    
    def _list_available_backends(self) -> List:
        """
        List all available backends (shared by online and offline modes)
        
        Returns:
            List of available backends
        """
        service = self._get_service()
        print("Searching for available backends...")
        available_backends = service.backends()
        print(f"Found {len(available_backends)} available backends:")
        for backend in available_backends:
            print(f"  - {backend.name}")
        return available_backends
    
    def _get_backend(self, backend_name: Optional[str] = None):
        """
        Get specified backend (shared by online and offline modes)
        
        Args:
            backend_name: Backend name, if None uses self.backend_name
        
        Returns:
            Backend object
        """
        backend_name = backend_name or self.backend_name
        service = self._get_service()
        available_backends = self._list_available_backends()
        
        try:
            backend = service.backend(backend_name)
            print(f"Using backend: {backend.name}")
            return backend
        except QiskitBackendNotFoundError as e:
            if available_backends:
                print(f"Warning: Cannot get '{backend_name}', using first available backend: {available_backends[0].name}")
                return available_backends[0]
            else:
                raise RuntimeError("No available backends") from e
    
    def _download_backend_data(self):
        """Download and save backend data to pickle file"""
        print(f"Downloading backend data from {self.backend_name}...")
        
        # Use shared backend retrieval logic
        backend = self._get_backend()
        
        print(f"✓ Connected to backend: {backend.name}")
        
        # Extract noise model
        print("Extracting noise model...")
        noise_model = NoiseModel.from_backend(backend)
        print("✓ Noise model extraction completed")
        
        # Prepare data to save
        timestamp = datetime.now().isoformat()
        data = {
            "backend_name": backend.name,
            "noise_model": noise_model,
            "target": backend.target,  # Key: save target
            "coupling_map": backend.coupling_map,
            "basis_gates": backend.operation_names,
            "saved_timestamp": timestamp  # Save timestamp
        }
        
        # Ensure directory exists
        self.pkl_dir.mkdir(parents=True, exist_ok=True)
        
        # Save to pickle file (filename already includes timestamp)
        print(f"Saving data to {self.pkl_path}...")
        with open(self.pkl_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"✓ Data saved to {self.pkl_path}")
        if "saved_timestamp" in data:
            print(f"  Saved timestamp: {data['saved_timestamp']}")
        
        return data
    
    def _load_backend_data(self):
        """Load backend data from pickle file"""
        if not self.pkl_path.exists():
            raise FileNotFoundError(f"Pickle file does not exist: {self.pkl_path}")
        
        print(f"Loading data from {self.pkl_path}...")
        with open(self.pkl_path, "rb") as f:
            data = pickle.load(f)
        print("✓ Data loaded successfully")
        return data
    
    def _build_simulator_from_backend(self, backend):
        """Build simulator from real backend (online mode)"""
        print(f"Building simulator from backend {backend.name} (device={self.device})...")
        sim_backend = AerSimulator.from_backend(backend, device=self.device)
        print("✓ Simulator built successfully")
        return sim_backend
    
    def _plot_coupling_map_topology(self, coupling_map, max_qubits: int = 20):
        """
        Display connection list for first N qubits (no connection lines drawn)
        
        Args:
            coupling_map: CouplingMap object or edge list
            max_qubits: Maximum number of qubits to display
        """
        # Get edges
        if hasattr(coupling_map, 'get_edges'):
            edges = list(coupling_map.get_edges())
            num_qubits = coupling_map.size() if hasattr(coupling_map, 'size') else None
        elif isinstance(coupling_map, list):
            edges = coupling_map
            num_qubits = None
        else:
            print("Cannot display topology: unsupported coupling map format")
            return
        
        # Determine number of qubits
        if num_qubits is None:
            all_qubits = set()
            for edge in edges:
                if len(edge) >= 2:
                    all_qubits.add(edge[0])
                    all_qubits.add(edge[1])
            num_qubits = max(all_qubits) + 1 if all_qubits else 0
        
        # Only display first max_qubits qubits
        display_qubits = min(num_qubits, max_qubits)
        print(f"\nQubit information (first {display_qubits} qubits, total {num_qubits}):")
        print("=" * 60)
        
        # Collect connections for first max_qubits qubits
        connections = []
        for edge in edges:
            if len(edge) >= 2:
                src, dst = edge[0], edge[1]
                if src < display_qubits and dst < display_qubits:
                    connections.append((src, dst))
        
        print("=" * 60)
    
    def _build_simulator_from_data(self, data):
        """Build simulator from saved data (offline mode)"""
        noise_model = data["noise_model"]
        target = data.get("target")
        coupling_map = data["coupling_map"]
        basis_gates = data["basis_gates"]
        
        print(f"✓ Loaded noise data for {data['backend_name']}")
        if "saved_timestamp" in data:
            print(f"  Saved timestamp: {data['saved_timestamp']}")
        print(f"  - Noise model type: {type(noise_model).__name__}")
        
        # Get connection count
        if hasattr(coupling_map, 'get_edges'):
            num_connections = len(list(coupling_map.get_edges()))
        else:
            num_connections = len(list(coupling_map)) if hasattr(coupling_map, '__iter__') else 'N/A'
        print(f"  - Coupling map: {num_connections} connections")
        print(f"  - Basis gates: {basis_gates}")
        print(f"  - Target: {'Loaded' if target else 'Not found (using old format)'}")
        
        # Plot topology
        self._plot_coupling_map_topology(coupling_map, max_qubits=20)
        
        # Build simulator using target (consistent with AerSimulator.from_backend()).
        # Pass target directly — do NOT reconstruct an AerBackendConfiguration with
        # coupling_map=get_edges(), because get_edges() only returns connected pairs
        # and the max edge index may be smaller than target.num_qubits, causing
        # AerSimulator to reject circuits with more qubits than that edge max.
        if target:
            sim_backend = AerSimulator(
                target=target,
                noise_model=noise_model,
                device=self.device
            )
        else:
            # Fallback to old method (if no target)
            print("Warning: Target not found, using simplified construction (may be inaccurate)")
            sim_backend = AerSimulator(
                noise_model=noise_model,
                coupling_map=coupling_map,
                basis_gates=basis_gates,
                device=self.device
            )
        
        print("✓ Simulator built successfully")
        return sim_backend
    
    def _ensure_offline_data(self):
        """Ensure offline data exists, download if not"""
        # If using timestamp, need to find latest file
        if self.use_timestamp:
            # Find all matching files
            pattern = f"{self.backend_name}_backend_data_*.pkl"
            matching_files = list(self.pkl_dir.glob(pattern))
            if matching_files:
                # Use latest file
                latest_file = max(matching_files, key=lambda p: p.stat().st_mtime)
                self.pkl_path = latest_file
                self.pkl_filename = latest_file.name
                print(f"Found offline data file: {self.pkl_path}")
                return
        
        # Not using timestamp or no matching files found
        if not self.pkl_path.exists():
            print(f"Offline data file not found: {self.pkl_path}")
            print("Starting backend data download...")
            self._download_backend_data()
        else:
            print(f"Found offline data file: {self.pkl_path}")
    
    def simulate(
        self,
        circuit: QuantumCircuit,
        mode: str = "offline",
        shots: int = 1024,
        optimization_level: Optional[int] = None
    ):
        """
        Simulate quantum circuit
        
        Args:
            circuit: Quantum circuit to simulate
            mode: Mode, "online" or "offline"
            shots: Number of shots
            optimization_level: Optimization level (None means use default)
        
        Returns:
            Result object
        """
        if mode == "online":
            # Online mode: build simulator directly from real backend
            # Use shared backend retrieval logic
            backend = self._get_backend()
            
            # Plot topology
            self._plot_coupling_map_topology(backend.coupling_map, max_qubits=20)
            
            # Build simulator
            sim_backend = self._build_simulator_from_backend(backend)
            
        elif mode == "offline":
            # Offline mode: use saved data
            self._ensure_offline_data()
            data = self._load_backend_data()
            sim_backend = self._build_simulator_from_data(data)
            
        else:
            raise ValueError(f"Unsupported mode: {mode}. Please use 'online' or 'offline'")
        
        # Transpile circuit
        print("Transpiling circuit...")
        if optimization_level is not None:
            t_qc = transpile(circuit, sim_backend, optimization_level=optimization_level)
        else:
            t_qc = transpile(circuit, sim_backend)
        print("✓ Circuit transpilation completed")
        
        # Run simulation
        print(f"Running simulation (shots={shots})...")
        result = sim_backend.run(t_qc, shots=shots).result()
        print("✓ Simulation completed")
        
        return result


# Convenience function
def simulate_circuit(
    circuit: QuantumCircuit,
    mode: str = "offline",
    backend_name: str = "ibm_kingston",
    token: Optional[str] = None,
    shots: int = 1024,
    optimization_level: Optional[int] = None,
    pkl_dir: str = "cache/backends",
    pkl_filename: Optional[str] = None,
    device: str = "CPU"
):
    """
    Convenience function: Simulate quantum circuit
    
    Args:
        circuit: Quantum circuit to simulate
        mode: Mode, "online" or "offline"
        backend_name: Backend name
        token: IBM Quantum token (if None, will try to read from .env file)
        shots: Number of shots
        optimization_level: Optimization level (None means use default)
        pkl_dir: Directory to save pickle files
        pkl_filename: Pickle filename
        device: Simulation device, "CPU" or "GPU"
    
    Returns:
        Result object
    """
    simulator = QuantumSimulator(
        backend_name=backend_name,
        token=token,
        pkl_dir=pkl_dir,
        pkl_filename=pkl_filename,
        device=device
    )
    return simulator.simulate(
        circuit=circuit,
        mode=mode,
        shots=shots,
        optimization_level=optimization_level
    )


if __name__ == "__main__":
    # Example usage
    
    # Create test circuit
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure_all()
    
    # Offline mode (will automatically check and download data)
    print("=" * 80)
    print("Offline Mode Test")
    print("=" * 80)
    result_offline = simulate_circuit(
        qc,
        mode="offline",
        backend_name="ibm_kingston",
        shots=1024
    )
    print("\nOffline simulation Counts:", result_offline.get_counts())
    
    # Online mode
    print("\n" + "=" * 80)
    print("Online Mode Test")
    print("=" * 80)
    result_online = simulate_circuit(
        qc,
        mode="online",
        backend_name="ibm_kingston",
        shots=1024
    )
    print("\nOnline simulation Counts:", result_online.get_counts())
