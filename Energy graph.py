from matplotlib.image import imread
import numpy as np
import os

A = imread('kitten.jpg')
X = np.mean(A, -1);  
U, S, VT = np.linalg.svd(X, full_matrices=False)

total_energy = np.sum(S**2)
percentage = np.cumsum(S**2) / total_energy
q = np.argmax(percentage >= 0.90) + 1
print("Number of SV needed:", q)
