#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// ================================================
// Vector addition kernel: C[i] = A[i] + B[i]
// Each GPU thread handles one element
// ================================================
__global__ void vectorAdd(const float *A, const float *B, float *C, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    int N = 1 << 20; // 1M elements
    size_t size = N * sizeof(float);

    printf("Vector Addition: %d elements\n", N);

    // ---- Step 1: Allocate CPU (host) memory ----
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);

    // Initialize input vectors
    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    // ---- Step 2: Allocate GPU (device) memory ----
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    // ---- Step 3: Copy data from CPU -> GPU ----
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // ---- Step 4: Launch kernel ----
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    printf("Launching kernel: %d blocks x %d threads\n", blocksPerGrid, threadsPerBlock);

    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    // ---- Step 5: Copy result from GPU -> CPU ----
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // ---- Step 6: Verify result ----
    int errors = 0;
    for (int i = 0; i < N; i++) {
        if (h_C[i] != 3.0f) {
            errors++;
        }
    }

    if (errors == 0) {
        printf("SUCCESS! All %d elements are correct (1.0 + 2.0 = 3.0)\n", N);
    } else {
        printf("FAILED: %d errors found\n", errors);
    }

    // ---- Step 7: Free memory ----
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
