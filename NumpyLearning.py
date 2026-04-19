import numpy as np
arr = np.array([[1,2,3],
                 [5,6,7]])
print(arr.shape)

#YAYAYYA MATRICIES
mat1 = np.array([[23,1,7],
               [4,3,14],
               [6,17,1]])
print(mat1.shape)

mat3 = np.matmul(arr,mat1)
print(mat3.shape)
mat4 = np.linalg.inv(mat1)
print(np.matmul(mat1,mat4))

inp = np.array([])
Lay1 = np.random.rand(10,1)
bias = np.random.rand(10,1)
print(Lay1)