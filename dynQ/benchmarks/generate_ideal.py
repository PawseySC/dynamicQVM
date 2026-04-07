"""
Generate ideal (noiseless) simulation results using DynQ infrastructure.

This script runs QASMBench circuits on a noiseless AerSimulator to generate
baseline probabilities for fidelity analysis.
"""

import sys
import os
import json
import argparse
from typing import List, Dict

from qiskit import transpile
from qiskit_aer import AerSimulator

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from dynQ.benchmarks.qasmbench_loader import load_qasmbench_circuits

def run_ideal_simulation(
    circuits: List,
    names: List[str],
    output_file: str,
    shots: int = 0,  # 0 means use statevector/probabilities (exact), >0 means sampling
    use_gpu: bool = False
):
    """
    Run circuits on noiseless simulator.
    
    Args:
        circuits: List of quantum circuits
        names: List of circuit names
        output_file: Path to save results
        shots: Number of shots (0 for exact probabilities)
        use_gpu: Whether to use GPU for simulation
    """
    print(f"\n{'='*60}")
    print(f"Generating Ideal Results (Noiseless)")
    print(f"Device: {'GPU' if use_gpu else 'CPU'}")
    print(f"{'='*60}")
    
    # Initialize noiseless simulator
    # method='statevector' allows exact probability calculation
    if use_gpu:
        try:
            simulator = AerSimulator(method='statevector', device='GPU')
        except Exception as e:
            print(f"Warning: Could not initialize GPU simulator: {e}")
            print("Falling back to CPU.")
            simulator = AerSimulator(method='statevector')
    else:
        simulator = AerSimulator(method='statevector')
    
    results = {}
    
    for i, (circuit, name) in enumerate(zip(circuits, names)):
        print(f"[{i+1}/{len(circuits)}] Simulating {name}...")
        
        try:
            # Handle measurements based on simulation mode
            if shots == 0:
                # Exact statevector mode: Remove measurements to prevent collapse
                # and get full probability distribution
                circuit.remove_final_measurements()
            else:
                # Sampling mode: Ensure measurements exist
                # If measurements were removed or missing, add them back
                if circuit.num_clbits == 0:
                    circuit.measure_all()
            
            # Transpile for the simulator basis
            t_qc = transpile(circuit, simulator)
            
            if shots > 0:
                # Sampling mode
                result = simulator.run(t_qc, shots=shots).result()
                counts = result.get_counts()
                # Convert to probabilities
                total = sum(counts.values())
                prob_dist = {k: v/total for k, v in counts.items()}
            else:
                # Exact statevector/probability mode
                # To get counts-like dictionary of probabilities directly:
                t_qc.save_statevector()
                result = simulator.run(t_qc).result()
                statevector = result.get_statevector(t_qc)
                prob_dist = statevector.probabilities_dict()
            
            # Store cleaned keys so sampled and ideal distributions compare
            # consistently across providers.
            clean_dist = {k.replace(' ', ''): v for k, v in prob_dist.items() if v > 1e-9}
            
            results[name] = clean_dist
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            
    # Save JSON by default. The text format is kept for older result readers.
    
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    
    if output_file.endswith('.json'):
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    else:
        with open(output_file, 'w') as f:
            for name, dist in results.items():
                f.write(f"{name}\n")
                f.write(f"{dist}\n")
                
    print(f"\n✓ Ideal results saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ideal simulation results")
    parser.add_argument('category', choices=['small', 'medium', 'all'])
    parser.add_argument('output_file', help="Path to save output (e.g., results_ideal.json)")
    parser.add_argument('--qasmbench-path', default='../QASMBench')
    parser.add_argument('--shots', type=int, default=0, 
                        help="Number of shots (0 for exact statevector probabilities)")
    parser.add_argument('--gpu', action='store_true', help="Use GPU for simulation")
    
    args = parser.parse_args()
    
    loader, circuits, names = load_qasmbench_circuits(
        qasmbench_path=args.qasmbench_path,
        category=args.category
    )
    
    run_ideal_simulation(
        circuits,
        names,
        args.output_file,
        shots=args.shots,
        use_gpu=args.gpu
    )
