from matplotlib.image import imread
import matplotlib.pyplot as plt
import numpy as np
import os
A = imread('dog.jpg')
X = np.mean(A, -1);
m, n = X.shape
U, S, VT = np.linalg.svd(X, full_matrices=False)
q = np.arange(1, len(S) + 1)
relative_error1 = np.sqrt(np.cumsum(S[::-1]**2)[::-1] - S**2)
relative_error2 = relative_error1 / np.linalg.norm(S)
storage_ratio = q * (m + n + 1) / (m * n)
S = np.diag(S)
j = 0
for q in (1, 5, 20, 50):
    Xapprox = U[:, :q] @ S[0:q, :q] @ VT[:q, :]
    plt.figure(j+1)
    j += 1
    img = plt.imshow(256-Xapprox)
    img.set_cmap('gray')
    plt.axis('off')
    plt.show()

figure, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].semilogy(np.diag(S))
axes[0].set_xlabel('Index')
axes[0].set_ylabel('Log singular Value')

axes[1].plot(storage_ratio, relative_error2)
axes[1].set_xlabel('Storage Ratio')
axes[1].set_ylabel('Relative Error')


plt.show()
