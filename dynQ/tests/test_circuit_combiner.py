"""
Unit tests for CircuitCombiner and demultiplexing logic.

Critical regression tests for Bug Fix #2 (concatenation order).
"""

import pytest
from dynQ.compiler.circuit_combiner import CircuitCombiner


class TestDemultiplexing:
    """Test suite for demultiplexing logic."""

    def test_demultiplex_single_circuit(self):
        """Test demultiplexing with a single circuit."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        # Single circuit with 4 clbits
        combined_counts = {
            '1010': 100,
            '0101': 200,
            '1111': 50
        }
        clbit_counts = [4]

        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        assert len(result) == 1
        assert result[0] == combined_counts

    def test_demultiplex_two_circuits(self):
        """Test demultiplexing with two circuits."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        # Two circuits: 3 bits + 2 bits = 5 bits total
        # Qiskit format: [circuit1][circuit0] from left to right
        # So bitstring '10101' = circuit1='10' + circuit0='101'
        combined_counts = {
            '10101': 100,  # circuit1='10', circuit0='101'
            '11010': 50,   # circuit1='11', circuit0='010'
        }
        clbit_counts = [3, 2]  # circuit0=3 bits, circuit1=2 bits

        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        assert len(result) == 2
        # Circuit 0 (rightmost 3 bits)
        assert result[0] == {'101': 100, '010': 50}
        # Circuit 1 (leftmost 2 bits)
        assert result[1] == {'10': 100, '11': 50}

    def test_demultiplex_multiple_circuits_regression(self):
        """
        Regression test for Bug Fix #2: Concatenation Order.

        This test verifies that the demultiplexing logic correctly handles
        Qiskit's reversed bitstring format: [cregN]...[creg1][creg0]

        Based on real data from Batch 3 (Fredkin + Grover + HS4 + Ising + ISwap).
        """
        combiner = CircuitCombiner(num_physical_qubits=156)

        # Batch 3 example from real benchmark
        clbit_counts = [3, 2, 4, 10, 2]  # fredkin, grover, hs4, ising, iswap

        # Expected bitstrings for each circuit
        expected = {
            0: '101',           # fredkin_n3_10
            1: '11',            # grover_n2_11
            2: '0101',          # hs4_n4_12
            3: '1111010010',    # ising_n10_13
            4: '10'             # iswap_n2_14
        }

        # CORRECT: Reverse order concatenation (matches Qiskit format)
        # [creg4][creg3][creg2][creg1][creg0]
        correct_combined = '10' + '1111010010' + '0101' + '11' + '101'
        assert correct_combined == '101111010010010111101'

        combined_counts = {correct_combined: 1}
        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        # Verify each circuit gets correct bitstring
        assert len(result) == 5
        for i, expected_bits in expected.items():
            assert expected_bits in result[i], \
                f"Circuit {i}: expected '{expected_bits}', got {list(result[i].keys())}"
            assert result[i][expected_bits] == 1

    def test_forward_concatenation_fails(self):
        """
        Negative test: Prove that forward concatenation produces wrong results.

        This documents the OLD BUG that was fixed in Bug Fix #2.
        """
        combiner = CircuitCombiner(num_physical_qubits=156)

        clbit_counts = [3, 2, 4, 10, 2]

        # WRONG: Forward order concatenation (the old bug)
        # [creg0][creg1][creg2][creg3][creg4]
        wrong_combined = '101' + '11' + '0101' + '1111010010' + '10'
        assert wrong_combined == '101110101111101001010'

        combined_counts = {wrong_combined: 1}
        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        # Verify that demux produces WRONG bitstrings
        # (because input was wrongly concatenated)
        expected_wrong = {
            0: '010',  # Should be '101' but got '010'
            1: '01',   # Should be '11' but got '01'
            2: '1010', # Should be '0101' but got '1010'
            4: '10'    # Only last one correct by coincidence
        }

        for i, wrong_bits in expected_wrong.items():
            assert wrong_bits in result[i], \
                f"Circuit {i} should get wrong bitstring '{wrong_bits}'"

    def test_demultiplex_with_spaces(self):
        """Test that spaces in bitstrings are properly removed."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        combined_counts = {
            '10 101': 100,  # With space
            '11010': 50     # Without space
        }
        clbit_counts = [3, 2]

        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        # Both should be processed correctly
        assert len(result) == 2
        assert '101' in result[0]
        assert '010' in result[0]

    def test_demultiplex_empty_counts(self):
        """Test demultiplexing with empty counts dictionary."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        combined_counts = {}
        clbit_counts = [3, 2]

        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        assert len(result) == 2
        assert result[0] == {}
        assert result[1] == {}

    def test_demultiplex_aggregates_counts(self):
        """Test that demultiplexing correctly aggregates counts."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        # Same bitstring appears multiple times in combined results
        combined_counts = {
            '10101': 100,
            '10101': 100,  # Will overwrite, should be 100 total
            '11101': 50
        }
        clbit_counts = [3, 2]

        result = combiner.demultiplex_results(combined_counts, clbit_counts)

        # Check aggregation works correctly
        assert result[0]['101'] == 150  # 100 + 50
        assert result[1]['10'] == 100
        assert result[1]['11'] == 50


class TestConcatenationOrder:
    """
    Standalone tests for concatenation order logic.

    These tests verify the correct order for concatenating bitstrings
    from multiple classical registers to match Qiskit's format.
    """

    def test_qiskit_bitstring_format(self):
        """
        Test that verifies understanding of Qiskit's bitstring format.

        When registers are added in order [creg0, creg1, creg2],
        Qiskit produces bitstrings as [creg2][creg1][creg0].
        """
        # Simulated bitstrings from 3 registers
        bitstrings = {
            'creg0': '101',  # 3 bits
            'creg1': '11',   # 2 bits
            'creg2': '0000'  # 4 bits
        }

        # Qiskit format: REVERSE order
        correct_order = ['creg2', 'creg1', 'creg0']
        combined = ''.join([bitstrings[name] for name in correct_order])

        assert combined == '0000' + '11' + '101'
        assert combined == '000011101'
        assert len(combined) == 9  # 4 + 2 + 3

    def test_reverse_order_matches_demux_expectation(self):
        """
        Test that reverse concatenation produces bitstrings that
        demux correctly.
        """
        from dynQ.compiler.circuit_combiner import CircuitCombiner

        combiner = CircuitCombiner(num_physical_qubits=10)

        # Original bitstrings
        original = ['101', '11', '0000']  # creg0, creg1, creg2
        clbit_counts = [3, 2, 4]

        # Concatenate in reverse order (correct)
        combined = ''.join(reversed(original))
        assert combined == '000011101'

        # Demux should recover original
        result = combiner.demultiplex_results({combined: 1}, clbit_counts)

        assert list(result[0].keys())[0] == '101'   # creg0
        assert list(result[1].keys())[0] == '11'    # creg1
        assert list(result[2].keys())[0] == '0000'  # creg2


if __name__ == '__main__':
    # 可以直接运行这个文件
    pytest.main([__file__, '-v'])
