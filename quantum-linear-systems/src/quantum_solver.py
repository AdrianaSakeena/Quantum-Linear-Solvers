#importing neccesary libraries

#import Numpy for vectors, matrices, norms, solving systems classically, matrix multiplication
import numpy as np
#import scipy to try different values of the parameter, evaluate how good each value is, make adjustments
from scipy.optimize import minimize
#importing qiskit's circuit object
from qiskit import QuantumCircuit
#Import thr statevector class
from qiskit.quantum_info import Statevector
from classical_solver import basic_system_solver

#quantum states must have total legnth 1 because their amplitudes obey the 
def normalize_vector(v):#function to create a normalized vector
    #return a normalized vector
    #converts the vector in a numpy array of real numbers
    v = np.array(v, dtype=float)
    #gives the length of the vector
    norm = np.linalg.norm(v)
    if norm == 0:#checking whether the norm is 0 because it cannot be normalized
        #raise an error if the norm is 0
        raise ValueError("the norm of the vector is 0")
        #return the normalized vector
    return v/norm 
    
#Building the trial quantum circuit
#A guess for the from od the solution
#instead of solving for x directly, the quantum state is preared
#that depends on a parameter theta and then try yo choose the best value of theta
def create_ansatz(theta):
    #creating a basic 1 qubit variational circuit
    #the circuit prepares a trial state

    #creates a quantum circuit with 1 qubit
    qc =QuantumCircuit(1)

    # a pauli y rotation gate gaet to the qubit 0
    #generates the trail solution state
    qc.ry(theta,0)
    #returns the circuit so the rest of the code can use it
    return qc

#the circuit is variational because it dependa on a tunable parameter theta
#different values of theta create different trail states
# the optimizer will try many values of theta until it finds one that
#gives the best approximation

def get_statevector_from_ansatz(theta):
    #build the ansatz circuit and return the statevector
    #builds the trial circuit, simulates it, extrats the quantum states as a vector

    #call the ansatz function to build the circuit with the parameter
    qc = create_ansatz(theta)
    #simulate the quantum circuit and return the resulting statevector
    state = Statevector.from_instruction(qc)
    #pulls data from qiskit object and turns it into a Numpy array
    return np.array(state.data, dtype=complex)

#Measures of bad the current guess is
def vqls_cost_function(theta, A,b_normalized):

    x_state = get_statevector_from_ansatz(theta[0])
    #multiplying the matrix A by the trial state x
    Ax = A@x_state
    Ax_normalized = Ax / np.linalg.norm(Ax)
    
    #computing the difference from the traget
    #if the guess were perfect the residual would be zero
    residual = Ax_normalized -b_normalized
    #computing the squared length of the residual
    return np.linalg.norm(residual)**2

def solve_with_vqls_style(A,b):
    # A should be a 2x2 matrx
    #b should have length 2
    #should be real values
    #converting A into a numpy array
    A = np.array(A,dtype=float)
    #converting b into a numpy array of numbers
    b = np.array(b,dtype=float)
    #checking if the matrix is 2x2
    if A.shape !=(2,2):
        raise ValueError("Must be a 2x2 matrix A.")
    #checking if the matrix is 2x2
    if b.shape !=(2,):
        raise ValueError("Must be a 2x2 matrix A.")
    #create a normalized vector b
    b_normalized = normalize_vector(b)

    #make an initial guess the variational parameter
    initial_theta = np.array([.1])

    #classical optimization
    #minimize the vqls function, start with initial_theta
    #pass A and b_normalized as extra arguments
    #use the COBYLA optimization method
    #COBYLA: choose a parameter, build a trial quantum state, compute the residual error, adjust parameter
    result = minimize(vqls_cost_function, initial_theta,args=(A,b_normalized),method = "COBYLA")
    #extracts the best parameter found after optimization
    optimal_theta = result.x[0]
    #creates the quantum state for the best parameter
    quantum_state =get_statevector_from_ansatz(optimal_theta)

    return{
        #the best parameter found by the optimizer
        "optimal_theta": optimal_theta,
        #the final trial state representing the approximate quantum solution
        "quantum_state": quantum_state,
        #the normalized version of the righ-hand side vector
        "normalized_b": b_normalized,
        #final residaul error after optimization
        "minimum_cost": result.fun,
        #Whether the optimizer finished successfully
        "optimizer_success": result.success,
        #A message from the optimizer explaining what happened
        "optimizer_message": result.message,
    }



def classical_reference_solution(A,b):
    x_classical = basic_system_solver(A,b)
    x_classical_normalized = normalize_vector(x_classical)

    return x_classical, x_classical_normalized

def main():
    #create A matrix
    A = np.array([[2,1],[1,3]],dtype=float)
    #create b vector
    b = np.array([1,0],dtype=float)

    print("Quantum vs Classical Linear Solver")
    print()
    print(f"A =\n{A}")
    print(f"b={b}")

    #solve linear system vqls style
    quantum_result = solve_with_vqls_style(A, b)
    #classical result
    x_classical, x_classical_normalized = classical_reference_solution(A,b)
    print("\nNormalized |b> (input state):")
    print(quantum_result["normalized_b"])

    print("\nOptimized parameter theta:")
    print(quantum_result["optimal_theta"])

    print("\nQuantum solution state |x>:")
    print(quantum_result["quantum_state"])

    print("\nClassical solution x:")
    print(x_classical)
    
    print("\nNormalized classical solution")
    print(x_classical_normalized)

    print("\nFinal cost (error):")
    print(quantum_result["minimum_cost"])

    close_match = np.allclose(np.real(quantum_result["quantum_state"]),x_classical_normalized,atol=1e-2)

    print("\nDo quantum and classical results match (approximately)")
    print(close_match)


if __name__ == "__main__":
    main()










