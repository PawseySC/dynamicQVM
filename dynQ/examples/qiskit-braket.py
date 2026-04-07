"""
Run circuits on Amazon Braket (example: Rigetti Ankaa-3 QPU; SV1 simulator usage commented below for reference).
Requires AWS credentials; usage incurs AWS charges.
For SSO, run first: aws sso login --profile <profile_name>
"""
import os

# Uncomment when using a named SSO profile.
# os.environ.setdefault("AWS_PROFILE", "your-aws-profile")
# AWS region for Braket (e.g. us-east-1, us-west-1) to avoid NoRegionError
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

from qiskit import QuantumCircuit
from qiskit_braket_provider import BraketProvider
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

# Build GHZ circuit
circuit = QuantumCircuit(3)
circuit.h(0)
for qubit in range(1, 3):
    circuit.cx(0, qubit)

print("Circuit:")
print(circuit.draw("text"))

# AWS Braket Provider (uses credentials from AWS_PROFILE, e.g. SSO)
provider = BraketProvider()

# ----- Rigetti Ankaa-3 QPU -----
backend = provider.get_backend("Ankaa-3")
shots = 100
task = backend.run(circuit, shots=shots)
task_arn = task.job_id()
print(f"Task submitted (Ankaa-3). ARN: {task_arn}")

retrieved = backend.retrieve_job(task_arn)
print(f"Status: {retrieved.status()}")

# Optional: poll until done, e.g.:
# while retrieved.status().name != "DONE":
#     import time; time.sleep(5); retrieved = backend.retrieve_job(task_arn)
#     print(retrieved.status())

counts = retrieved.result().get_counts()
fig = plot_histogram(counts)
fig.savefig("histogram_ankaa3.png")
print("Plot saved to histogram_ankaa3.png")
plt.show()

# ----- SV1 simulator usage (commented for reference) -----
# sv1_backend = provider.get_backend("SV1")
# shots = 100
# task = sv1_backend.run(circuit, shots=shots)
# task_arn = task.job_id()
# print(f"Task submitted. ARN: {task_arn}")
# retrieved = sv1_backend.retrieve_job(task_arn)
# print(f"Status: {retrieved.status()}")
# while retrieved.status().name != "DONE":
#     import time; time.sleep(5); retrieved = sv1_backend.retrieve_job(task_arn)
#     print(retrieved.status())
# counts = retrieved.result().get_counts()
# fig = plot_histogram(counts)
# fig.savefig("histogram_sv1.png")
# print("Plot saved to histogram_sv1.png")
# plt.show()
