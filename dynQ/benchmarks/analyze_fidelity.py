"""
Fidelity analyzer for DynQ benchmark results.

Calculates L1-norm error and fidelity between DynQ benchmark results
and ideal noiseless reference distributions.
"""

import json
import sys
import os
from typing import Dict, List, Any

def load_ideal_results(filepath: str) -> Dict[str, Dict[str, float]]:
    """Load ideal results from JSON or the legacy two-line text format."""
    ideal_results = {}
    try:
        with open(filepath, 'r') as f:
            # Check extension or try JSON load
            if filepath.strip().lower().endswith('.json'):
                return json.load(f)
            
            # Fallback to the legacy two-line text format.
            lines = f.readlines()
            name_line = True
            circ_name = ''
            for line in lines:
                line = line.strip()
                if not line: continue
                
                if name_line:
                    circ_name = line
                else:
                    try:
                        # Legacy entries store a Python dict literal.
                        ideal_results[circ_name] = eval(line)
                    except:
                        print(f"Warning: Could not parse ideal result for {circ_name}")
                name_line = not name_line
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from {filepath}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"Error: Ideal result file not found: {filepath}")
        sys.exit(1)
        
    return ideal_results

def normalize_counts(counts: Dict[str, int]) -> Dict[str, float]:
    """Convert counts to probability distribution, removing spaces from keys."""
    total_shots = sum(counts.values())
    if total_shots == 0:
        return {}
    
    # Remove spaces from keys and normalize
    prob_dist = {}
    for k, v in counts.items():
        clean_k = k.replace(' ', '')
        if clean_k not in prob_dist:
            prob_dist[clean_k] = 0.0
        prob_dist[clean_k] += v / total_shots
        
    return prob_dist

def calculate_l1_error(ideal: Dict[str, float], real: Dict[str, float]) -> float:
    """
    Calculate L1-norm error between two probability distributions.
    L1 = sum(|P_ideal(x) - P_real(x)|)
    """
    keys = set(ideal.keys()) | set(real.keys())
    l1 = 0.0
    for k in keys:
        p_ideal = ideal.get(k, 0.0)
        p_real = real.get(k, 0.0)
        l1 += abs(p_ideal - p_real)
    return l1

def calculate_fidelity(l1_error: float) -> float:

    """

    Calculate fidelity from L1 error.

    F = 1 - L1/2

    """

    return 1.0 - (l1_error / 2.0)



def reverse_bitstrings(dist: Dict[str, float]) -> Dict[str, float]:

    """Reverse the bitstring keys in the distribution."""

    return {k[::-1]: v for k, v in dist.items()}



def analyze_dynq_results(json_path: str, ideal_path: str, reverse_bits: bool = False, output_dir: str = "benchmark_results"):
    """Analyze DynQ benchmark results and save report."""
    
    # Ensure output directory exists
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    report_lines = []

    def log(msg):
        print(msg)
        report_lines.append(msg)

    log(f"Loading ideal results from: {ideal_path}")
    ideal_results = load_ideal_results(ideal_path)
    
    log(f"Loading DynQ results from: {json_path}")
    if reverse_bits:
        log("Note: Reversing bitstrings for comparison.")

    try:
        with open(json_path, 'r') as f:
            dynq_data = json.load(f)
    except FileNotFoundError:
        log(f"Error: DynQ result file not found: {json_path}")
        sys.exit(1)

    log("\n" + "="*80)
    log(f"{'Circuit Name':<25} | {'L1 Error':<10} | {'Fidelity':<10} | {'Shots':<8}")
    log("-" * 80)

    total_l1 = 0.0
    total_fidelity = 0.0
    count = 0
    
    # Process jobs
    for job in dynq_data.get('jobs', []):
        circuit_ids = job.get('circuit_ids', [])
        circuit_results = job.get('circuit_results', [])
        
        if len(circuit_ids) != len(circuit_results):
            log(f"Warning: Mismatch in job {job.get('job_id')}: {len(circuit_ids)} ids vs {len(circuit_results)} results")
            continue
            
        for name, raw_counts in zip(circuit_ids, circuit_results):
            # Handle repeated circuits (e.g. "adder_n4_0", "adder_n4_1")
            base_name = name
            if name not in ideal_results:
                # Try stripping suffix _N
                try:
                    candidate = name.rsplit('_', 1)[0]
                    if candidate in ideal_results:
                        base_name = candidate
                except:
                    pass

            if base_name not in ideal_results:
                # log(f"Warning: No ideal result for {name}, skipping.")
                continue
                
            # Normalize counts
            prob_dist = normalize_counts(raw_counts)
            
            # Reverse bits if requested
            if reverse_bits:
                prob_dist = reverse_bitstrings(prob_dist)
            
            # Calculate metrics
            l1 = calculate_l1_error(ideal_results[base_name], prob_dist)
            fid = calculate_fidelity(l1)
            shots = sum(raw_counts.values())
            
            log(f"{name:<25} | {l1:<10.4f} | {fid:<10.4f} | {shots:<8}")
            
            total_l1 += l1
            total_fidelity += fid
            count += 1

    log("-" * 80)
    if count > 0:
        avg_l1 = total_l1 / count
        avg_fid = total_fidelity / count
        log(f"{'AVERAGE':<25} | {avg_l1:<10.4f} | {avg_fid:<10.4f} | {count} circuits")
    else:
        log("No matching circuits found for analysis.")
    log("=" * 80)

    # Save report
    if output_dir:
        try:
            base_name = os.path.splitext(os.path.basename(json_path))[0]
            out_file = os.path.join(output_dir, f"{base_name}_fidelity.txt")
            with open(out_file, 'w') as f:
                f.write('\n'.join(report_lines) + '\n')
            print(f"\nReport saved to: {out_file}")
        except Exception as e:
            print(f"Error saving report: {e}")

def compare_ideal_results(ideal_file1: str, ideal_file2: str, output_file: str = None):
    """
    Compare two ideal result files to verify baseline consistency.

    Args:
        ideal_file1: Path to first ideal results file (e.g., JSON)
        ideal_file2: Path to second ideal results file (e.g., TXT)
        output_file: Optional path to save comparison report
    """
    print(f"\n{'='*80}")
    print("Comparing Ideal Result Files")
    print(f"{'='*80}")
    print(f"File 1: {ideal_file1}")
    print(f"File 2: {ideal_file2}")
    print()

    # Load both files
    print("Loading ideal results...")
    ideal1 = load_ideal_results(ideal_file1)
    ideal2 = load_ideal_results(ideal_file2)

    print(f"File 1: {len(ideal1)} circuits")
    print(f"File 2: {len(ideal2)} circuits")

    # Find common and different circuits
    keys1 = set(ideal1.keys())
    keys2 = set(ideal2.keys())
    common_keys = keys1 & keys2
    only_in_1 = keys1 - keys2
    only_in_2 = keys2 - keys1

    print(f"\nCommon circuits: {len(common_keys)}")
    print(f"Only in File 1: {len(only_in_1)}")
    print(f"Only in File 2: {len(only_in_2)}")

    if only_in_1:
        print(f"\nCircuits only in File 1: {sorted(only_in_1)}")
    if only_in_2:
        print(f"\nCircuits only in File 2: {sorted(only_in_2)}")

    # Compare common circuits
    print(f"\n{'='*80}")
    print(f"{'Circuit Name':<30} | {'L1 Difference':<15} | {'Status':<20}")
    print("-" * 80)

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("Ideal Results Comparison Report")
    report_lines.append("=" * 80)
    report_lines.append(f"File 1: {ideal_file1}")
    report_lines.append(f"File 2: {ideal_file2}")
    report_lines.append("")
    report_lines.append(f"{'Circuit Name':<30} | {'L1 Difference':<15} | {'Status':<20}")
    report_lines.append("-" * 80)

    total_diff = 0.0
    identical_count = 0

    for circuit_name in sorted(common_keys):
        dist1 = ideal1[circuit_name]
        dist2 = ideal2[circuit_name]

        # Calculate L1 difference
        l1_diff = calculate_l1_error(dist1, dist2)

        if l1_diff < 1e-10:
            status = "✓ Identical"
            identical_count += 1
        elif l1_diff < 1e-6:
            status = "≈ Nearly Identical"
        elif l1_diff < 0.01:
            status = "~ Very Similar"
        else:
            status = "✗ Different"

        line = f"{circuit_name:<30} | {l1_diff:<15.10f} | {status:<20}"
        print(line)
        report_lines.append(line)
        total_diff += l1_diff

    print("-" * 80)
    avg_diff = total_diff / len(common_keys) if common_keys else 0.0
    summary = f"{'SUMMARY':<30} | Avg: {avg_diff:<10.10f} | {identical_count}/{len(common_keys)} identical"
    print(summary)
    report_lines.append("-" * 80)
    report_lines.append(summary)
    print("=" * 80)
    report_lines.append("=" * 80)

    # Save report
    if output_file:
        try:
            with open(output_file, 'w') as f:
                f.write('\n'.join(report_lines) + '\n')
            print(f"\n✓ Comparison report saved to: {output_file}")
        except Exception as e:
            print(f"Error saving report: {e}")

    return {
        'common': len(common_keys),
        'only_in_1': len(only_in_1),
        'only_in_2': len(only_in_2),
        'identical': identical_count,
        'avg_difference': avg_diff
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze fidelity of DynQ results or compare ideal baselines")

    # Create subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Analyze command (original functionality)
    analyze_parser = subparsers.add_parser('analyze', help='Analyze DynQ benchmark fidelity')
    analyze_parser.add_argument("json_file", help="Path to DynQ benchmark results JSON")
    analyze_parser.add_argument("ideal_file", help="Path to ideal results file")
    analyze_parser.add_argument("--reverse-bits", action="store_true", help="Reverse bitstrings before comparison")
    analyze_parser.add_argument("--output-dir", default="benchmark_results", help="Directory to save results")

    # Compare command (new functionality)
    compare_parser = subparsers.add_parser('compare', help='Compare two ideal result files')
    compare_parser.add_argument("ideal_file1", help="Path to first ideal results file")
    compare_parser.add_argument("ideal_file2", help="Path to second ideal results file")
    compare_parser.add_argument("--output", help="Path to save comparison report")

    args = parser.parse_args()

    # Handle backward compatibility (no subcommand)
    if not args.command:
        # If called with 2 positional args, assume old analyze mode
        if len(sys.argv) >= 3:
            analyze_dynq_results(sys.argv[1], sys.argv[2], False, "benchmark_results")
        else:
            parser.print_help()
    elif args.command == 'analyze':
        analyze_dynq_results(args.json_file, args.ideal_file, args.reverse_bits, args.output_dir)
    elif args.command == 'compare':
        compare_ideal_results(args.ideal_file1, args.ideal_file2, args.output)
