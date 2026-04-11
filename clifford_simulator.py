import torch as torch

def pauli_to_binary(pauli_str):
    n = len(pauli_str)
    x = torch.zeros(n, dtype=torch.uint8)
    z = torch.zeros(n, dtype=torch.uint8)
    for i in range(n):
        if pauli_str[i] == "X":
            x[i] = 1
        elif pauli_str[i] == "Z":
            z[i] = 1
        elif pauli_str[i] == "Y":
            x[i] = 1
            z[i] = 1
    binary_vector = torch.cat((x,z))
    return binary_vector

def binary_to_pauli(binary_vector):
    n = len(binary_vector)
    mid = n//2
    pauli = ""
    x = binary_vector[0:mid]
    z = binary_vector[mid:n]
    for i in range(mid):
        if x[i] == 1 and z[i] == 0:
            pauli += "X"
        elif x[i] == 0 and z[i] == 1:
            pauli += "Z"
        elif x[i] == 1 and z[i] == 1:
            pauli += "Y"
        elif x[i] == 0 and z[i] == 0:
            pauli += "I"
    return pauli

def symplectic_inner_product(v1,v2):
    n = len(v1)
    mid = n//2
    x1 = v1[0:mid]
    z1 = v1[mid:n]
    x2 = v2[0:mid]
    z2 = v2[mid:n]    
    return (torch.dot(x1,z2) + torch.dot(z1,x2)) % 2