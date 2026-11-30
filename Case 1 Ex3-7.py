import numpy as np

A = np.array([[1, 2, 1, 0, 0],
              [0, 0, 1, 2, 1],
              [0, 1, 0, 0, 2]], dtype=float)

U, sigma, VT = np.linalg.svd(A, full_matrices=False)

U_reduced = U[:, :2]
sigma_reduced = sigma[:2]
Sigma_reduced=np.zeros((2,2))
np.fill_diagonal(Sigma_reduced, sigma_reduced)
Vt_reduced= VT[:2, :]

print("\nU_reduced")
print(U_reduced)
print("\nSigma_reduced")
print(Sigma_reduced)
print("\nVt_reduced")
print(Vt_reduced)
