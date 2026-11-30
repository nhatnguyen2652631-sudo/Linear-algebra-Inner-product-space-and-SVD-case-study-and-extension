import numpy as np

A = np.array([[2, 1, 0],
              [1, 2, 0]])

U, S, Vt = np.linalg.svd(A)

print("U =")
print(U)

print("Sigma matrix =")
print(S)

print("V transpose =")
print(Vt)


Sigma = np.zeros((2, 3))

np.fill_diagonal(Sigma, S)

print("Sigma =")
print(Sigma)


print("Reproduced A =")
print(U @ Sigma @ Vt)
