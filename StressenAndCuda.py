import numpy as np
from numba import cuda, float32

@cuda.jit
def matmul_kernel(A, B, C):
    row, col = cuda.grid(2)
    if row < C.shape[0] and col < C.shape[1]:
        tmp = 0.0
        for k in range(A.shape[1]):
            tmp += A[row, k] * B[k, col]
        C[row, col] = tmp


def gpu_matmul(A, B, block_size=16):
    """
    Launch CUDA kernel for matrix multiplication: C = A x B
    """
    A = np.array(A, dtype=np.float32)
    B = np.array(B, dtype=np.float32)
    C = np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)

    # Allocate device memory
    d_A = cuda.to_device(A)
    d_B = cuda.to_device(B)
    d_C = cuda.to_device(C)

    # Configure grid/block size
    threadsperblock = (block_size, block_size)
    blockspergrid_x = int(np.ceil(C.shape[0] / threadsperblock[0]))
    blockspergrid_y = int(np.ceil(C.shape[1] / threadsperblock[1]))
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    # Launch kernel
    matmul_kernel[blockspergrid, threadsperblock](d_A, d_B, d_C)

    d_C.copy_to_host(C)
    return C


A = np.random.rand(512, 512).astype(np.float32)
B = np.random.rand(512, 512).astype(np.float32)

C = gpu_matmul(A, B)
print("GPU Matrix Multiply Done ✅")
print("Close to NumPy?", np.allclose(C, A @ B, atol=1e-3))
