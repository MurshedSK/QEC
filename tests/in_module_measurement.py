#in-module measurement, used for final answer extraction and teleportation cleanup
#measurement of X_1

#creation of bridge, measure checks, then destruct.

import numpy as np
import sys
from pathlib import Path

import stim
from scipy.sparse import save_npz, csc_matrix
from bposd.css import css_code

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import code_construction.matrix_checks as matrix_checks
import code_construction.logical_measurement_checks as logical_measurement_checks

print("Importing checks ...")

X_checks = matrix_checks.X_checks
Z_checks = matrix_checks.Z_checks

p = 0.001
ratio_single = 1
ratio_idle = 1
round_nums = 10 #number of noisy merged syndrome cycles

n = X_checks.shape[1]
num_X = X_checks.shape[0]
num_Z = Z_checks.shape[0]

reference_start = n+num_X+num_Z
edges_start = reference_start+n
num_edges = len(logical_measurement_checks.edges)
lpu_x_check_ancilla_start = edges_start+num_edges
num_lpu_x_ancilla = len(logical_measurement_checks.bridge_X_checks)
lpu_z_check_ancilla_start = lpu_x_check_ancilla_start+num_lpu_x_ancilla
num_lpu_z_ancilla = len(logical_measurement_checks.cycle_Z_checks)
num_qubits = lpu_z_check_ancilla_start+num_lpu_z_ancilla

physical_qubits = list(range(reference_start)) + list(range(edges_start,num_qubits))
adjusted_Z_indices = {i for i, qubit in logical_measurement_checks.adjusted_Z_checks}
adjusted_Z_edges = dict(logical_measurement_checks.adjusted_Z_checks)

print("Initializing logical basis ...")

code = css_code(hx=X_checks,hz=Z_checks)
L_X = np.asarray(csc_matrix(code.lx).toarray(),dtype=np.uint8)
L_Z = np.asarray(csc_matrix(code.lz).toarray(),dtype=np.uint8)
k = L_X.shape[0]

#create pauli commutivity
pairings = (L_X @ L_Z.T) % 2
augmented = np.hstack((pairings,np.eye(k,dtype=np.uint8)))
for i in range(k):
    pivots = np.flatnonzero(augmented[i:,i])
    pivot = i+int(pivots[0])
    augmented[[i,pivot]] = augmented[[pivot,i]]
    for j in range(k):
        if j != i and augmented[j,i]:
            augmented[j] ^= augmented[i]
L_Z = np.asarray((augmented[:,k:].T @ L_Z) % 2,dtype=np.uint8)

measured_X = np.zeros(n,dtype=np.uint8)
measured_X[logical_measurement_checks.data_qubits_u] = 1
logical_overlap = np.asarray((L_Z @ measured_X) % 2,dtype=np.uint8)
pivots = np.flatnonzero(logical_overlap)
logical_pivot = int(pivots[0])

memory_L_X = []
memory_L_Z = []
for i in range(k):
    if i == logical_pivot:
        continue
    memory_L_X.append(L_X[i].copy())
    logical = L_Z[i].copy()
    if logical_overlap[i]:
        logical ^= L_Z[logical_pivot]
    memory_L_Z.append(logical)
memory_L_X = np.asarray(memory_L_X,dtype=np.uint8)
memory_L_Z = np.asarray(memory_L_Z,dtype=np.uint8)
num_observables = 2*(k-1)+1

#paths from vertex 0 determine the X Pauli frame after bridge removal
vertex_paths = {0: []}
queue = [0]
for vertex in queue:
    for edge in logical_measurement_checks.edge_adjacency_matrix[vertex]:
        a,b = edge
        neighbor = b if vertex == a else a
        if neighbor in vertex_paths:
            continue
        edge_qubit = logical_measurement_checks.reverse_dictionary[edge]
        vertex_paths[neighbor] = vertex_paths[vertex]+[edge_qubit]
        queue.append(neighbor)

print("Initializing Circuit ...")

circuit = stim.Circuit()
circuit.append("R",list(range(num_qubits)))

#perfect Bell references; only the data halves take part in syndrome cycles
for qubit in range(n):
    circuit.append("H",[qubit])
    circuit.append("CX",[qubit,reference_start+qubit])

#one perfect original-code syndrome cycle establishes the initial syndrome
initial_X_records = {}
initial_Z_records = {}

#perfect initial layer = 0
circuit.append('TICK',[])
for i in range(num_X):
    circuit.append("RX",[n+i])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[0],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 1
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[1],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[2],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 2
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[1],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[0],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 3
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[0],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[1],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 4
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[2],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[2],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 5
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[0],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[1],True)
    circuit.append("CX",[qubit,ancilla])

#perfect initial layer = 6
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[2],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    circuit.append("MZ",[n+num_X+i])
    initial_Z_records[i] = circuit.num_measurements-1

#perfect initial layer = 7
circuit.append('TICK',[])
for i in range(num_X):
    circuit.append("MX",[n+i])
    initial_X_records[i] = circuit.num_measurements-1

previous_X_records = initial_X_records.copy()
previous_Z_records = initial_Z_records.copy()
previous_vertex_records = {}
previous_cycle_records = {}

print("Adding noisy merged syndrome cycles ...")

for r in range(1,round_nums+1):
    noisy = True
    error_rate = p if noisy else 0
    first_cycle_measure = True if r == 1 else False
    current_X_records = {}
    current_Z_records = {}
    current_vertex_records = {}
    current_cycle_records = {}
    #layer = 0
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        circuit.append("RX",[ancilla])
        active_qubits.add(ancilla)
        if noisy:
            circuit.append("Z_ERROR",[ancilla],p/ratio_single)
    #initialize edge qubits once, not once per syndrome cycle
    if first_cycle_measure:
        for i in range(num_edges):
            qubit = edges_start+i
            circuit.append("RZ",[qubit])
            active_qubits.add(qubit)
            if noisy:
                circuit.append("X_ERROR",[qubit],p/ratio_single)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 1
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_Z):
        ancilla = n+num_X+i
        circuit.append("RZ",[ancilla])
        active_qubits.add(ancilla)
        if noisy:
            circuit.append("X_ERROR",[ancilla],p/ratio_single)
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        qubit = logical_measurement_checks.data_qubits_u[i]
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 2
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        circuit.append("RX",[ancilla])
        active_qubits.add(ancilla)
        if noisy:
            circuit.append("Z_ERROR",[ancilla],p/ratio_single)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[0],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[logical_measurement_checks.column_1[i]]
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 3
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[1],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[2],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[logical_measurement_checks.column_2[i]]
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 4
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[1],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[0],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[logical_measurement_checks.column_3[i]]
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_lpu_z_ancilla):
        ancilla = lpu_z_check_ancilla_start+i
        circuit.append("RZ",[ancilla])
        active_qubits.add(ancilla)
        if noisy:
            circuit.append("X_ERROR",[ancilla],p/ratio_single)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 5
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[0],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[1],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_z_ancilla):
        edge = logical_measurement_checks.cycle_column_1[i]
        if edge is None:
            continue
        ancilla = lpu_z_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[edge]
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_x_ancilla):
        ancilla = lpu_x_check_ancilla_start+i
        circuit.append("MX",[ancilla],error_rate)
        current_vertex_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 6
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[2],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[2],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_z_ancilla):
        edge = logical_measurement_checks.cycle_column_2[i]
        if edge is None:
            continue
        ancilla = lpu_z_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[edge]
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 7
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[0],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        ancilla = n+num_X+i
        qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[1],True)
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(num_lpu_z_ancilla):
        edge = logical_measurement_checks.cycle_column_3[i]
        if edge is None:
            continue
        ancilla = lpu_z_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[edge]
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 8
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[2],False)
        circuit.append("CX",[ancilla,qubit])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[ancilla,qubit],p)
    for i in range(num_Z):
        if i in adjusted_Z_indices:
            continue
        ancilla = n+num_X+i
        circuit.append("MZ",[ancilla],error_rate)
        current_Z_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    for i in range(num_lpu_z_ancilla):
        edge = logical_measurement_checks.cycle_column_4[i]
        if edge is None:
            continue
        ancilla = lpu_z_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[edge]
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 9
    circuit.append('TICK',[])
    active_qubits = set()
    for i in range(num_X):
        ancilla = n+i
        circuit.append("MX",[ancilla],error_rate)
        current_X_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    for i in range(num_lpu_z_ancilla):
        edge = logical_measurement_checks.cycle_column_5[i]
        if edge is None:
            continue
        ancilla = lpu_z_check_ancilla_start+i
        qubit = logical_measurement_checks.reverse_dictionary[edge]
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(2):
        ancilla = lpu_z_check_ancilla_start+i
        circuit.append("MZ",[ancilla],error_rate)
        current_cycle_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 10
    circuit.append('TICK',[])
    active_qubits = set()
    for i, qubit in logical_measurement_checks.adjusted_Z_checks:
        ancilla = n+num_X+i
        circuit.append("CX",[qubit,ancilla])
        active_qubits.update([ancilla,qubit])
        if noisy:
            circuit.append("DEPOLARIZE2",[qubit,ancilla],p)
    for i in range(2,num_lpu_z_ancilla):
        ancilla = lpu_z_check_ancilla_start+i
        circuit.append("MZ",[ancilla],error_rate)
        current_cycle_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #layer = 11
    circuit.append('TICK',[])
    active_qubits = set()
    for i, qubit in logical_measurement_checks.adjusted_Z_checks:
        ancilla = n+num_X+i
        circuit.append("MZ",[ancilla],error_rate)
        current_Z_records[i] = circuit.num_measurements-1
        active_qubits.add(ancilla)
    if noisy:
        idle_qubits = [q for q in physical_qubits if q not in active_qubits]
        if idle_qubits:
            circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

    #Gross checks retain their identity, including checks extended by one edge
    for i in range(num_X):
        current = stim.target_rec(current_X_records[i]-circuit.num_measurements)
        previous = stim.target_rec(previous_X_records[i]-circuit.num_measurements)
        circuit.append("DETECTOR",[current,previous])
    for i in range(num_Z):
        current = stim.target_rec(current_Z_records[i]-circuit.num_measurements)
        previous = stim.target_rec(previous_Z_records[i]-circuit.num_measurements)
        circuit.append("DETECTOR",[current,previous])

    #individual vertex outcomes are random in the first cycle
    if not first_cycle_measure:
        for i in range(num_lpu_x_ancilla):
            current = stim.target_rec(current_vertex_records[i]-circuit.num_measurements)
            previous = stim.target_rec(previous_vertex_records[i]-circuit.num_measurements)
            circuit.append("DETECTOR",[current,previous])

    #cycle checks start in the +1 sector because the edges start in |0>
    for i in range(num_lpu_z_ancilla):
        targets = [stim.target_rec(current_cycle_records[i]-circuit.num_measurements)]
        if not first_cycle_measure:
            targets.append(stim.target_rec(previous_cycle_records[i]-circuit.num_measurements))
        circuit.append("DETECTOR",targets)

    previous_X_records = current_X_records.copy()
    previous_Z_records = current_Z_records.copy()
    previous_vertex_records = current_vertex_records.copy()
    previous_cycle_records = current_cycle_records.copy()

print("Removing bridge ...")

#remove the bridge by measuring in Z, ancillas reset
circuit.append('TICK',[])
active_qubits = set()
edge_records = {}
for i in range(num_edges):
    qubit = edges_start+i
    circuit.append("MZ",[qubit],p)
    edge_records[qubit] = circuit.num_measurements-1
    active_qubits.add(qubit)
for i in range(num_Z):
    ancilla = n+num_X+i
    circuit.append("RZ",[ancilla])
    active_qubits.add(ancilla)
idle_qubits = [q for q in physical_qubits if q not in active_qubits]
if idle_qubits:
    circuit.append("DEPOLARIZE1",idle_qubits,p/ratio_idle)

#edge readout must agree with the last measured cycle checks
for i in range(num_lpu_z_ancilla):
    targets = [stim.target_rec(previous_cycle_records[i]-circuit.num_measurements)]
    for qubit in logical_measurement_checks.cycle_Z_checks[i]:
        targets.append(stim.target_rec(edge_records[qubit]-circuit.num_measurements))
    circuit.append("DETECTOR",targets)

print("Adding perfect final syndromes ...")

#the bridge has been removed: measure the ORIGINAL Gross checks
final_X_records = {}
final_Z_records = {}

#perfect final layer = 0
circuit.append('TICK',[])
for i in range(num_X):
    circuit.append("RX",[n+i])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[0],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 1
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[1],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[2],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 2
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[1],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[0],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 3
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[0],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[1],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 4
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.B_polynomial[2],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.B_polynomial[2],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 5
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[0],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    ancilla = n+num_X+i
    qubit = matrix_checks.get_qubit_b(i,matrix_checks.A_polynomial[1],True)
    circuit.append("CX",[qubit,ancilla])

#perfect final layer = 6
circuit.append('TICK',[])
for i in range(num_X):
    ancilla = n+i
    qubit = matrix_checks.get_qubit_a(i,matrix_checks.A_polynomial[2],False)
    circuit.append("CX",[ancilla,qubit])
for i in range(num_Z):
    circuit.append("MZ",[n+num_X+i])
    final_Z_records[i] = circuit.num_measurements-1

#perfect final layer = 7
circuit.append('TICK',[])
for i in range(num_X):
    circuit.append("MX",[n+i])
    final_X_records[i] = circuit.num_measurements-1

#X checks are unchanged across bridge removal
for i in range(num_X):
    targets = [
        stim.target_rec(final_X_records[i]-circuit.num_measurements),
        stim.target_rec(previous_X_records[i]-circuit.num_measurements),
    ]
    circuit.append("DETECTOR",targets)

#an extended Z check loses its edge factor when the bridge is removed
for i in range(num_Z):
    targets = [
        stim.target_rec(final_Z_records[i]-circuit.num_measurements),
        stim.target_rec(previous_Z_records[i]-circuit.num_measurements),
    ]
    if i in adjusted_Z_edges:
        qubit = adjusted_Z_edges[i]
        targets.append(stim.target_rec(edge_records[qubit]-circuit.num_measurements))
    circuit.append("DETECTOR",targets)

print("Adding logical observables ...")

#track the 11 remaining logical qubits against their noiseless references
#the X frame from bridge removal is included in the Z observables as record parities
for sector, logicals in enumerate((memory_L_X,memory_L_Z)):
    for i in range(k-1):
        targets = []
        logical = logicals[i]
        for qubit in np.flatnonzero(logical):
            qubit = int(qubit)
            for q in (qubit,reference_start+qubit):
                if len(targets) > 0:
                    targets.append(stim.target_combiner())
                if sector == 0:
                    targets.append(stim.target_x(q))
                else:
                    targets.append(stim.target_z(q))
        circuit.append("MPP",targets)
        observable_targets = [stim.target_rec(-1)]
        if sector == 1:
            frame_edges = set()
            for vertex in range(num_lpu_x_ancilla):
                qubit = logical_measurement_checks.data_qubits_u[vertex]
                if logical[qubit]:
                    for edge_qubit in vertex_paths[vertex]:
                        if edge_qubit in frame_edges:
                            frame_edges.remove(edge_qubit)
                        else:
                            frame_edges.add(edge_qubit)
            for edge_qubit in sorted(frame_edges):
                observable_targets.append(stim.target_rec(edge_records[edge_qubit]-circuit.num_measurements))
        circuit.append("OBSERVABLE_INCLUDE",observable_targets,sector*(k-1)+i)

#the 23rd observable checks the reported X_1 measurement against the reference
#there is no final readout of an anticommuting logical Z_1
reference_targets = []
for qubit in np.flatnonzero(measured_X):
    if len(reference_targets) > 0:
        reference_targets.append(stim.target_combiner())
    reference_targets.append(stim.target_x(reference_start+int(qubit)))
circuit.append("MPP",reference_targets)
observable_targets = [stim.target_rec(-1)]
for i in range(num_lpu_x_ancilla):
    observable_targets.append(stim.target_rec(previous_vertex_records[i]-circuit.num_measurements))
circuit.append("OBSERVABLE_INCLUDE",observable_targets,2*(k-1))

print("Creating Tanner graph and logical matrix ...")

dem = circuit.detector_error_model(decompose_errors=False).flattened()

rows = []
cols = []
error_probs = []
logical_rows = []
logical_cols = []

for instruction in dem:
    if not isinstance(instruction,stim.DemInstruction):
        continue

    if instruction.type=="error":
        column = len(error_probs)
        error_probs.append(instruction.args_copy()[0])

        for target in instruction.targets_copy():
            if not isinstance(target,stim.DemTarget):
                continue

            if target.is_relative_detector_id():
                rows.append(target.val)
                cols.append(column)

            elif target.is_logical_observable_id():
                logical_rows.append(target.val)
                logical_cols.append(column)

spacetime_graph = csc_matrix(
    (np.ones(len(rows),dtype=np.uint8),(rows,cols)),
    shape=(dem.num_detectors,len(error_probs))
)
logical_matrix = csc_matrix(
    (np.ones(len(logical_rows),dtype=np.uint8),(logical_rows,logical_cols)),
    shape=(num_observables,len(error_probs))
)
error_probs = np.asarray(error_probs,dtype=float)

print("Tanner graph:",spacetime_graph.shape)
print("Logical matrix:",logical_matrix.shape)
print("Noisy merged cycles:",round_nums)
print("Saving ...")

save_npz("spacetime_graph.npz",spacetime_graph)
save_npz("logical_matrix.npz",logical_matrix)
np.save("error_probs.npy",error_probs)