"""
Basic usage example for dynQ hypervisor.

This script demonstrates the main features of the dynQ system.
"""

import sys
import os

# Add parent directories to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
grandparent_dir = os.path.dirname(parent_dir)
sys.path.insert(0, grandparent_dir)

from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit_aer import AerSimulator

from dynQ import DynQHypervisor


def create_example_circuit(num_qubits: int, name: str) -> QuantumCircuit:
    """Create a simple example circuit."""
    qc = QuantumCircuit(num_qubits, num_qubits, name=name)

    # Create entangled state
    qc.h(0)
    for i in range(num_qubits - 1):
        qc.cx(i, i + 1)

    # Measure all
    qc.measure(range(num_qubits), range(num_qubits))

    return qc


def example_1_basic_allocation():
    """Example 1: Basic allocation and execution."""
    print("\n" + "="*60)
    print("Example 1: Basic Allocation and Execution")
    print("="*60)

    # Create a fake backend for testing
    backend = GenericBackendV2(
        num_qubits=20,
        coupling_map=[[i, i+1] for i in range(19)] + [[i+1, i] for i in range(19)],
        basis_gates=['cx', 'id', 'rz', 'sx', 'x']
    )

    # Initialize hypervisor
    print("\n1. Initializing DynQ Hypervisor...")
    hypervisor = DynQHypervisor(backend)

    print(f"   ✓ Hardware: {backend.num_qubits} qubits")
    print(f"   ✓ Discovered {len(hypervisor.atomic_units)} atomic units")

    # Create a circuit
    print("\n2. Creating quantum circuit...")
    circuit = create_example_circuit(3, "bell_state")
    print(f"   ✓ Circuit: {circuit.num_qubits} qubits, {circuit.depth()} depth")

    # Allocate
    print("\n3. Allocating QVM region...")
    allocation = hypervisor.allocate(circuit, program_id="example_1")

    if allocation:
        print(f"   ✓ Allocated {len(allocation.physical_qubits)} physical qubits")
        print(f"   ✓ Qubits: {sorted(allocation.physical_qubits)}")
        print(f"   ✓ Score: {allocation.score:.4f}")
    else:
        print("   ✗ Allocation failed!")
        return

    # Deallocate
    print("\n4. Deallocating...")
    hypervisor.deallocate("example_1")
    print(f"   ✓ Deallocated. Utilization: {hypervisor.allocator.utilization:.1%}")


def example_2_batch_allocation():
    """Example 2: Batch allocation."""
    print("\n" + "="*60)
    print("Example 2: Batch Allocation")
    print("="*60)

    # Create backend
    backend = GenericBackendV2(
        num_qubits=30,
        coupling_map=[[i, i+1] for i in range(29)] + [[i+1, i] for i in range(29)]
    )

    # Initialize hypervisor
    print("\n1. Initializing hypervisor...")
    hypervisor = DynQHypervisor(backend)
    print(f"   ✓ Atomic units: {len(hypervisor.atomic_units)}")

    # Create multiple circuits
    print("\n2. Creating multiple circuits...")
    circuits = [
        create_example_circuit(3, "circuit_1"),
        create_example_circuit(4, "circuit_2"),
        create_example_circuit(5, "circuit_3"),
        create_example_circuit(3, "circuit_4"),
    ]
    print(f"   ✓ Created {len(circuits)} circuits")

    # Batch allocate
    print("\n3. Batch allocating...")
    allocations = hypervisor.allocate_batch(circuits)

    print(f"   ✓ Successfully allocated {len(allocations)}/{len(circuits)} circuits")

    for allocation in allocations:
        print(f"     - {allocation.program_id}: {len(allocation.physical_qubits)} qubits, "
              f"score={allocation.score:.3f}")

    # Check utilization
    print(f"\n4. Utilization: {hypervisor.allocator.utilization:.1%}")

    # Get stats
    stats = hypervisor.get_stats()
    print(f"   ✓ Free qubits: {stats['allocation']['free_qubits']}")
    print(f"   ✓ Used qubits: {stats['allocation']['used_qubits']}")


def example_3_custom_discovery():
    """Example 3: Custom atomic unit discovery."""
    print("\n" + "="*60)
    print("Example 3: Custom Atomic Unit Discovery")
    print("="*60)

    # Create backend
    backend = GenericBackendV2(num_qubits=25)

    # Initialize with custom discovery parameters
    print("\n1. Discovering atomic units with custom parameters...")
    hypervisor = DynQHypervisor(
        backend,
        auto_discover=True,
        discovery_params={
            'method': 'louvain',
            'resolution': 1.5,  # Higher resolution = smaller communities
            'min_size': 5,      # Larger minimum size
            'max_size': 15,     # Smaller maximum size
        }
    )

    print(f"   ✓ Discovered {len(hypervisor.atomic_units)} atomic units")

    # Show unit details
    print("\n2. Atomic unit details:")
    for i, unit in enumerate(hypervisor.atomic_units[:5]):  # Show first 5
        print(f"   Unit {i}: {unit.size} qubits, score={unit.score:.4f}, "
              f"connectivity={unit.connectivity:.2f}")


def example_4_save_load():
    """Example 4: Save and load atomic units."""
    print("\n" + "="*60)
    print("Example 4: Save and Load Atomic Units")
    print("="*60)

    import tempfile

    # Create backend and hypervisor
    backend = GenericBackendV2(num_qubits=20)

    print("\n1. Creating hypervisor and discovering units...")
    hypervisor1 = DynQHypervisor(backend)
    print(f"   ✓ Discovered {len(hypervisor1.atomic_units)} units")

    # Save atomic units
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        filepath = f.name

    print(f"\n2. Saving atomic units to {filepath}...")
    hypervisor1.save_atomic_units(filepath)
    print(f"   ✓ Saved")

    # Load into new hypervisor
    print(f"\n3. Loading atomic units into new hypervisor...")
    hypervisor2 = DynQHypervisor.load_atomic_units(backend, filepath)
    print(f"   ✓ Loaded {len(hypervisor2.atomic_units)} units")

    # Cleanup
    os.remove(filepath)


def example_5_statistics():
    """Example 5: Get hypervisor statistics."""
    print("\n" + "="*60)
    print("Example 5: Hypervisor Statistics")
    print("="*60)

    # Create backend
    backend = GenericBackendV2(num_qubits=25)
    hypervisor = DynQHypervisor(backend)

    # Allocate some circuits
    circuits = [create_example_circuit(3, f"circ_{i}") for i in range(3)]
    allocations = hypervisor.allocate_batch(circuits)

    # Get statistics
    print("\n" + "-"*60)
    stats = hypervisor.get_stats()

    print("Hardware:")
    for key, value in stats['hardware'].items():
        print(f"  {key}: {value}")

    print("\nAtomic Units:")
    for key, value in stats['atomic_units'].items():
        print(f"  {key}: {value}")

    print("\nAllocation:")
    for key, value in stats['allocation'].items():
        if key != 'allocated_programs':
            print(f"  {key}: {value}")

    print("\nCapacity:")
    for key, value in stats['capacity'].items():
        print(f"  {key}: {value}")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("DynQ Hypervisor - Usage Examples")
    print("="*60)

    try:
        example_1_basic_allocation()
        example_2_batch_allocation()
        example_3_custom_discovery()
        example_4_save_load()
        example_5_statistics()

        print("\n" + "="*60)
        print("All examples completed successfully!")
        print("="*60 + "\n")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
