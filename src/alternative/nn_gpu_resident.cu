// Parallel matrix multiplication using CUDA
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// ! Network Parameters
#define INPUT_SIZE      32      // Number of input features
#define HIDDEN_SIZE     256     // Number of neurons in the hidden layer
#define OUTPUT_SIZE     1      // Number of output neurons
#define EPOCHS          100   // Number of training epochs
#define LOG_EVERY_EPOCH 1     // Log loss every n epochs
#define LEARNING_RATE   0.002
#define BATCH_SIZE      256     // Batch size for SGD
#define THREADS_PER_BLOCK 16

// Tile size for k dimension (inner loop)
#define TILE_K 32

// ! Data Structures
typedef struct {
    int rows;
    int cols;
    float *data;
    float *d_data;  // Device pointer
} Matrix;

// ! CUDA Kernel Declarations
__global__ void mat_mult_kernel(float *A, float *B, float *C,
                                 int A_rows, int A_cols, int B_cols);
__global__ void mat_sub_kernel(float *A, float *B, float *C, int rows, int cols);
__global__ void mat_scalar_mult_kernel(float *A, float scalar, int rows, int cols);
__global__ void relu_kernel(float *m, int rows, int cols);
__global__ void relu_derivative_kernel(float *m, float *derivative, int rows, int cols);
__global__ void mse_kernel(float *Y_pred, float *Y_true, float *partial_sums,
                           int rows, int cols, int block_size);
__global__ void update_weights_kernel(float *W, float *grad, float learning_rate,
                                      int rows, int cols);
__global__ void transpose_kernel(float *A, float *A_T, int rows, int cols);
__global__ void elementwise_mult_kernel(float *A, float *B, float *C, int rows, int cols);
__global__ void copy_batch_kernel(float *X, float *Y, float *X_batch, float *Y_batch,
                                  int batch_start, int batch_size, int input_size,
                                  int output_size, int total_samples);

// ! Memory Management
Matrix* allocate_matrix(int rows, int cols, int allocate_device) {
    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    m->data = (float*)malloc(rows * cols * sizeof(float));

    if (allocate_device) {
        cudaMalloc((void**)&m->d_data, rows * cols * sizeof(float));
    } else {
        m->d_data = NULL;
    }
    return m;
}

void allocate_device_matrix(Matrix *m) {
    if (m->d_data == NULL) {
        cudaMalloc((void**)&m->d_data, m->rows * m->cols * sizeof(float));
    }
}

void free_matrix(Matrix *m) {
    free(m->data);
    if (m->d_data != NULL) {
        cudaFree(m->d_data);
    }
    free(m);
}

// ! Data Transfer Functions
void host_to_device(Matrix *m) {
    if (m->d_data != NULL) {
        cudaMemcpy(m->d_data, m->data,
                  m->rows * m->cols * sizeof(float),
                  cudaMemcpyHostToDevice);
    }
}
/*
void device_to_host(Matrix *m) {
    if (m->d_data != NULL) {
        cudaMemcpy(m->data, m->d_data,
                  m->rows * m->cols * sizeof(float),
                  cudaMemcpyDeviceToHost);
    }
}
*/

// ! Matrix Operations (Host wrappers)
void random_init(Matrix *m) {
    srand(10000);
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            m->data[i * m->cols + j] = (float)rand() / RAND_MAX;
        }
    }
    if (m->d_data != NULL) {
        host_to_device(m);
    }
}

// GPU-based matrix multiplication
void mat_mult_gpu(Matrix *A, Matrix *B, Matrix *C) {
    dim3 threadsPerBlock(THREADS_PER_BLOCK, THREADS_PER_BLOCK);
    dim3 numBlocks((B->cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
                   (A->rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    mat_mult_kernel<<<numBlocks, threadsPerBlock>>>(A->d_data, B->d_data, C->d_data,
                                                     A->rows, A->cols, B->cols);
    cudaDeviceSynchronize();
}

// GPU-based matrix subtraction
void mat_sub_gpu(Matrix *A, Matrix *B, Matrix *C) {
    int threads = 256;
    int blocks = (A->rows * A->cols + threads - 1) / threads;

    mat_sub_kernel<<<blocks, threads>>>(A->d_data, B->d_data, C->d_data,
                                         A->rows, A->cols);
    cudaDeviceSynchronize();
}

// GPU-based scalar multiplication
void mat_scalar_mult_gpu(Matrix *A, float scalar) {
    int threads = 256;
    int blocks = (A->rows * A->cols + threads - 1) / threads;

    mat_scalar_mult_kernel<<<blocks, threads>>>(A->d_data, scalar, A->rows, A->cols);
    cudaDeviceSynchronize();
}

// GPU-based ReLU activation
void relu_gpu(Matrix *m) {
    int threads = 256;
    int blocks = (m->rows * m->cols + threads - 1) / threads;

    relu_kernel<<<blocks, threads>>>(m->d_data, m->rows, m->cols);
    cudaDeviceSynchronize();
}

// GPU-based ReLU derivative
void relu_derivative_gpu(Matrix *m, Matrix *derivative) {
    int threads = 256;
    int blocks = (m->rows * m->cols + threads - 1) / threads;

    relu_derivative_kernel<<<blocks, threads>>>(m->d_data, derivative->d_data,
                                                 m->rows, m->cols);
    cudaDeviceSynchronize();
}

// GPU-based MSE calculation
float mean_squared_error_gpu(Matrix *Y_pred, Matrix *Y_true) {
    int threads = 256;
    int blocks = (Y_pred->rows * Y_pred->cols + threads - 1) / threads;

    // Allocate partial sums on device
    float *d_partial_sums;
    cudaMalloc(&d_partial_sums, blocks * sizeof(float));

    // Launch kernel
    mse_kernel<<<blocks, threads>>>(Y_pred->d_data, Y_true->d_data,
                                    d_partial_sums, Y_pred->rows,
                                    Y_pred->cols, threads);

    // Copy partial sums to host and reduce
    float *partial_sums = (float*)malloc(blocks * sizeof(float));
    cudaMemcpy(partial_sums, d_partial_sums, blocks * sizeof(float),
               cudaMemcpyDeviceToHost);

    float total = 0.0f;
    for (int i = 0; i < blocks; i++) {
        total += partial_sums[i];
    }

    free(partial_sums);
    cudaFree(d_partial_sums);

    return total / (Y_pred->rows * Y_pred->cols);
}

// GPU-based weight update
void update_weights_gpu(Matrix *W, Matrix *grad, float learning_rate) {
    int threads = 256;
    int blocks = (W->rows * W->cols + threads - 1) / threads;

    update_weights_kernel<<<blocks, threads>>>(W->d_data, grad->d_data,
                                               learning_rate, W->rows, W->cols);
    cudaDeviceSynchronize();
}

// GPU-based matrix transpose
void transpose_gpu(Matrix *A, Matrix *A_T) {
    int threads = 256;
    int blocks = (A->rows * A->cols + threads - 1) / threads;

    transpose_kernel<<<blocks, threads>>>(A->d_data, A_T->d_data,
                                          A->rows, A->cols);
    cudaDeviceSynchronize();
}

// GPU-based elementwise multiplication
void elementwise_mult_gpu(Matrix *A, Matrix *B, Matrix *C) {
    int threads = 256;
    int blocks = (A->rows * A->cols + threads - 1) / threads;

    elementwise_mult_kernel<<<blocks, threads>>>(A->d_data, B->d_data, C->d_data,
                                                 A->rows, A->cols);
    cudaDeviceSynchronize();
}

// GPU-based batch extraction
void get_batch_gpu(Matrix *X, Matrix *Y, Matrix *X_batch, Matrix *Y_batch,
                   int batch_start, int batch_size, int total_samples) {
    int threads = 256;
    int elements = batch_size * INPUT_SIZE;
    int blocks = (elements + threads - 1) / threads;

    copy_batch_kernel<<<blocks, threads>>>(X->d_data, Y->d_data,
                                           X_batch->d_data, Y_batch->d_data,
                                           batch_start, batch_size,
                                           INPUT_SIZE, OUTPUT_SIZE,
                                           total_samples);
    cudaDeviceSynchronize();
}

// ! Backpropagation on GPU
void backpropagation_gpu(Matrix *X_batch, Matrix *Y_batch, Matrix *Z1,
                        Matrix *Y_pred, Matrix *W1, Matrix *W2,
                        Matrix *Z1_T, Matrix *dZ2, Matrix *dW2,
                        Matrix *W2_T, Matrix *dZ1, Matrix *dZ1_derivative,
                        Matrix *X_batch_T, Matrix *dW1, int batch_size) {

    // Compute dZ2 = Y_pred - Y_batch
    mat_sub_gpu(Y_pred, Y_batch, dZ2);
    mat_scalar_mult_gpu(dZ2, 2.0f / batch_size);

    // Compute dW2 = Z1^T * dZ2
    transpose_gpu(Z1, Z1_T);
    mat_mult_gpu(Z1_T, dZ2, dW2);
    update_weights_gpu(W2, dW2, LEARNING_RATE);

    // Compute dZ1 = dZ2 * W2^T
    transpose_gpu(W2, W2_T);
    mat_mult_gpu(dZ2, W2_T, dZ1);

    // Apply ReLU derivative
    relu_derivative_gpu(Z1, dZ1_derivative);
    elementwise_mult_gpu(dZ1, dZ1_derivative, dZ1);

    // Compute dW1 = X_batch^T * dZ1
    transpose_gpu(X_batch, X_batch_T);
    mat_mult_gpu(X_batch_T, dZ1, dW1);
    update_weights_gpu(W1, dW1, LEARNING_RATE);
}

// ! CUDA Kernel Definitions

/**
 * Matrix multiplication kernel with tiling optimization
 * Applies tiling along the k dimension to improve data locality and cache usage
 * 
 * Tiling pattern:
 * for (k0 = 0; k0 < A_cols; k0 += TILE_K)
 *   for (k = k0; k < min(k0 + TILE_K, A_cols); k++)
 *     value += A[row][k] * B[k][col]
 */
__global__ void mat_mult_kernel(float *A, float *B, float *C,
                                 int A_rows, int A_cols, int B_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < A_rows && col < B_cols) {
        float value = 0.0f;
        
        // Tiling along k dimension (inner loop)
        // This improves cache locality by processing the k dimension in chunks
        for (int k0 = 0; k0 < A_cols; k0 += TILE_K) {
            int k_end = min(k0 + TILE_K, A_cols);
            
            // Inner loop processes one tile
            for (int k = k0; k < k_end; k++) {
                value += A[row * A_cols + k] * B[k * B_cols + col];
            }
        }
        
        C[row * B_cols + col] = value;
    }
}

__global__ void mat_sub_kernel(float *A, float *B, float *C, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        C[idx] = A[idx] - B[idx];
    }
}

__global__ void mat_scalar_mult_kernel(float *A, float scalar, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        A[idx] *= scalar;
    }
}

__global__ void relu_kernel(float *m, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        m[idx] = fmaxf(0.0f, m[idx]);
    }
}

__global__ void relu_derivative_kernel(float *m, float *derivative, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        derivative[idx] = (m[idx] > 0.0f) ? 1.0f : 0.0f;
    }
}

__global__ void mse_kernel(float *Y_pred, float *Y_true, float *partial_sums,
                           int rows, int cols, int block_size) {
    __shared__ float shared_mem[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    int total = rows * cols;

    float sum = 0.0f;
    for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
        float diff = Y_pred[i] - Y_true[i];
        sum += diff * diff;
    }

    shared_mem[tid] = sum;
    __syncthreads();

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_mem[tid] += shared_mem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[blockIdx.x] = shared_mem[0];
    }
}

__global__ void update_weights_kernel(float *W, float *grad, float learning_rate,
                                      int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        W[idx] -= learning_rate * grad[idx];
    }
}

__global__ void transpose_kernel(float *A, float *A_T, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        int i = idx / cols;
        int j = idx % cols;
        A_T[j * rows + i] = A[idx];
    }
}

__global__ void elementwise_mult_kernel(float *A, float *B, float *C,
                                         int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;

    if (idx < total) {
        C[idx] = A[idx] * B[idx];
    }
}

/**
 * Copy batch kernel - extracts a mini-batch from training data directly on GPU
 * La fonction copy_batch_kernel est un kernel CUDA qui extrait un mini-batch des données
 * d'entraînement directement sur le GPU, sans passer par le CPU.
 */
__global__ void copy_batch_kernel(float *X, float *Y, float *X_batch, float *Y_batch,
                                  int batch_start, int batch_size, int input_size,
                                  int output_size, int total_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * input_size;

    if (idx < total_elements) {
        int batch_idx = idx / input_size;
        int feature_idx = idx % input_size;
        int src_idx = (batch_start + batch_idx) * input_size + feature_idx;

        if (batch_start + batch_idx < total_samples) {
            X_batch[idx] = X[src_idx];
        }
    }

    // Copy Y values
    if (idx < batch_size * output_size) {
        int batch_idx = idx / output_size;
        int output_idx = idx % output_size;
        int src_idx = (batch_start + batch_idx) * output_size + output_idx;

        if (batch_start + batch_idx < total_samples) {
            Y_batch[idx] = Y[src_idx];
        }
    }
}

// ! Data Loading
int load_csv(const char *filename, Matrix **X, Matrix **Y, int *num_samples) {
    FILE *file = fopen(filename, "r");
    if(!file) {
        printf("Failed to open file.\n");
        return -1;
    }
    char line[1024];
    int count = 0;
    while(fgets(line, sizeof(line), file)) count++;
    *num_samples = count;
    rewind(file);

    *X = allocate_matrix(count, INPUT_SIZE, 1);  // Allocate with device memory
    *Y = allocate_matrix(count, OUTPUT_SIZE, 1);

    int i = 0;
    while(fgets(line, sizeof(line), file)) {
        char *token = strtok(line, ",");
        int j = 0;
        while(token) {
            if(j < INPUT_SIZE) {
                (*X)->data[i * INPUT_SIZE + j] = atof(token);
            } else {
                (*Y)->data[i * OUTPUT_SIZE] = atof(token);
            }
            j++;
            token = strtok(NULL, ",");
        }
        i++;
    }
    fclose(file);

    // Copy data to device
    host_to_device(*X);
    host_to_device(*Y);

    return 0;
}

// Main function
int main(int argc, char *argv[]) {
    if(argc != 2) {
        printf("Usage: %s <data.csv>\n", argv[0]);
        return -1;
    }

    double start_time, end_time;

    // Load data
    Matrix *X, *Y;
    int num_samples;
    if(load_csv(argv[1], &X, &Y, &num_samples) != 0)
        return -1;

    // Allocate weights on both host and device
    Matrix *W1 = allocate_matrix(INPUT_SIZE, HIDDEN_SIZE, 1);
    Matrix *W2 = allocate_matrix(HIDDEN_SIZE, OUTPUT_SIZE, 1);
    random_init(W1);
    random_init(W2);

    // Allocate temporary matrices on device (reused throughout training)
    Matrix *Z1 = allocate_matrix(BATCH_SIZE, HIDDEN_SIZE, 1);
    Matrix *Y_pred = allocate_matrix(BATCH_SIZE, OUTPUT_SIZE, 1);

    // Allocate matrices for backpropagation (reused)
    Matrix *Z1_T = allocate_matrix(HIDDEN_SIZE, BATCH_SIZE, 1);
    Matrix *dZ2 = allocate_matrix(BATCH_SIZE, OUTPUT_SIZE, 1);
    Matrix *dW2 = allocate_matrix(HIDDEN_SIZE, OUTPUT_SIZE, 1);
    Matrix *W2_T = allocate_matrix(OUTPUT_SIZE, HIDDEN_SIZE, 1);
    Matrix *dZ1 = allocate_matrix(BATCH_SIZE, HIDDEN_SIZE, 1);
    Matrix *dZ1_derivative = allocate_matrix(BATCH_SIZE, HIDDEN_SIZE, 1);
    Matrix *X_batch_T = allocate_matrix(INPUT_SIZE, BATCH_SIZE, 1);
    Matrix *dW1 = allocate_matrix(INPUT_SIZE, HIDDEN_SIZE, 1);

    // Allocate batch matrices on device
    Matrix *X_batch = allocate_matrix(BATCH_SIZE, INPUT_SIZE, 1);
    Matrix *Y_batch = allocate_matrix(BATCH_SIZE, OUTPUT_SIZE, 1);

    // Start measuring time
    start_time = omp_get_wtime();

    // Training loop (only kernel calls)
    for(int epoch = 0; epoch < EPOCHS; epoch++) {
        for(int batch_start = 0; batch_start < num_samples; batch_start += BATCH_SIZE) {
            int batch_end = fmin(batch_start + BATCH_SIZE, num_samples);
            int batch_size = batch_end - batch_start;

            // Extract batch on GPU
            get_batch_gpu(X, Y, X_batch, Y_batch, batch_start, batch_size, num_samples);

            // Forward pass on GPU
            mat_mult_gpu(X_batch, W1, Z1);
            relu_gpu(Z1);
            mat_mult_gpu(Z1, W2, Y_pred);

            // Compute loss
            float loss = mean_squared_error_gpu(Y_pred, Y_batch);
            if((batch_start == 0) && ((epoch % LOG_EVERY_EPOCH == 0 && epoch != 0) || epoch == 1 || epoch == EPOCHS - 1))
                printf("Epoch %d, MSE: %f\n", epoch, loss);

            // Backward pass on GPU
            backpropagation_gpu(X_batch, Y_batch, Z1, Y_pred, W1, W2,
                               Z1_T, dZ2, dW2, W2_T, dZ1, dZ1_derivative,
                               X_batch_T, dW1, batch_size);
        }
    }

    // Stop measuring time
    end_time = omp_get_wtime();

    printf("Training time: %.4f seconds\n", end_time - start_time);

    // Cleanup
    free_matrix(W1);
    free_matrix(W2);
    free_matrix(X);
    free_matrix(Y);
    free_matrix(Z1);
    free_matrix(Y_pred);
    free_matrix(Z1_T);
    free_matrix(dZ2);
    free_matrix(dW2);
    free_matrix(W2_T);
    free_matrix(dZ1);
    free_matrix(dZ1_derivative);
    free_matrix(X_batch_T);
    free_matrix(dW1);
    free_matrix(X_batch);
    free_matrix(Y_batch);

    return 0;
}
