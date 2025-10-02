#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include "common.hpp"

void conv2d_cpu(const float* img, int W, int H, const float* k, int K, float* out){
  int r = K/2;
  for (int y=0;y<H;++y){
    for (int x=0;x<W;++x){
      float acc=0.f;
      for (int j=-r;j<=r;++j){
        int yy = std::min(std::max(y+j,0), H-1);
        for (int i=-r;i<=r;++i){
          int xx = std::min(std::max(x+i,0), W-1);
          acc += img[yy*W+xx] * k[(j+r)*K + (i+r)];
        }
      }
      out[y*W+x] = acc;
    }
  }
}

double mae(const std::vector<float>& a, const std::vector<float>& b){
  double s=0.0; for(size_t i=0;i<a.size();++i) s += std::abs(a[i]-b[i]); return s/a.size();
}

__global__ void conv2d_naive(const float* __restrict__ img, int W, int H,
                             const float* __restrict__ k,   int K,
                             float* __restrict__ out){
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x>=W || y>=H) return;
  int r = K/2;
  float acc=0.f;
  for (int j=-r;j<=r;++j){
    int yy = min(max(y+j,0), H-1);
    for (int i=-r;i<=r;++i){
      int xx = min(max(x+i,0), W-1);
      acc += img[yy*W+xx] * k[(j+r)*K + (i+r)];
    }
  }
  out[y*W + x] = acc;
}

__constant__ float c_k5[25];

template<int TILE>
__global__ void conv2d_tiled_const5(const float* __restrict__ img, int W, int H,
                                    float* __restrict__ out){
  constexpr int K=5, R=K/2;
  __shared__ float tile[TILE+K-1][TILE+K-1];

  int tx=threadIdx.x, ty=threadIdx.y;
  int gx=blockIdx.x*TILE + tx - R;
  int gy=blockIdx.y*TILE + ty - R;

  int lx = min(max(gx,0), W-1);
  int ly = min(max(gy,0), H-1);
  tile[ty][tx] = img[ly*W + lx];
  __syncthreads();

  if (tx>=R && tx<TILE+R && ty>=R && ty<TILE+R){
    int ox = blockIdx.x*TILE + (tx - R);
    int oy = blockIdx.y*TILE + (ty - R);
    if (ox < W && oy < H){
      float acc=0.f;
      #pragma unroll
      for (int j=-R;j<=R;++j){
        #pragma unroll
        for (int i=-R;i<=R;++i){
          acc += tile[ty+j][tx+i] * c_k5[(j+R)*K + (i+R)];
        }
      }
      out[oy*W + ox] = acc;
    }
  }
}

float run_cpu(const std::vector<float>& img, int W, int H,
              const std::vector<float>& k, int K, std::vector<float>& out){
  auto t0 = std::chrono::high_resolution_clock::now();
  conv2d_cpu(img.data(), W,H, k.data(), K, out.data());
  auto t1 = std::chrono::high_resolution_clock::now();
  return std::chrono::duration<float,std::milli>(t1-t0).count();
}

float run_naive(const std::vector<float>& img, int W, int H,
                const std::vector<float>& k, int K, std::vector<float>& out){
  float *d_img=nullptr, *d_k=nullptr, *d_out=nullptr;
  CHECK_CUDA(cudaMalloc(&d_img, W*H*sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_k,   K*K*sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, W*H*sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_img, img.data(), W*H*sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_k,   k.data(),   K*K*sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(16,16), grid((W+15)/16, (H+15)/16);
  conv2d_naive<<<grid,block>>>(d_img,W,H,d_k,K,d_out);
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  conv2d_naive<<<grid,block>>>(d_img,W,H,d_k,K,d_out);
  cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms=0.f; cudaEventElapsedTime(&ms,e0,e1);

  CHECK_CUDA(cudaMemcpy(out.data(), d_out, W*H*sizeof(float), cudaMemcpyDeviceToHost));
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(d_img); cudaFree(d_k); cudaFree(d_out);
  return ms;
}

template<int TILE>
float run_tiled5(const std::vector<float>& img, int W, int H,
                 const std::vector<float>& k5, std::vector<float>& out){
  float *d_img=nullptr, *d_out=nullptr;
  CHECK_CUDA(cudaMalloc(&d_img, W*H*sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, W*H*sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_img, img.data(), W*H*sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpyToSymbol(c_k5, k5.data(), 25*sizeof(float)));

  dim3 block(TILE+5-1, TILE+5-1), grid((W+TILE-1)/TILE, (H+TILE-1)/TILE);
  conv2d_tiled_const5<TILE><<<grid,block>>>(d_img,W,H,d_out);
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  conv2d_tiled_const5<TILE><<<grid,block>>>(d_img,W,H,d_out);
  cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms=0.f; cudaEventElapsedTime(&ms,e0,e1);

  CHECK_CUDA(cudaMemcpy(out.data(), d_out, W*H*sizeof(float), cudaMemcpyDeviceToHost));
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  cudaFree(d_img); cudaFree(d_out);
  return ms;
}

int main(){
  float w[25] = {1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6, 4,16,24,16,4, 1,4,6,4,1};
  float s=0.f; for(float v: w) s+=v; for(int i=0;i<25;++i) w[i]/=s;
  std::vector<float> k5(w,w+25);

  const int sizes[][2] = {{1280,720}, {1920,1080}, {3840,2160}};
  printf("W,H, CPU_ms, GPU_naive_ms, GPU_tiled16_ms, Speedup_naive(vsCPU), Speedup_tiled16(vsCPU), MAE_naive, MAE_tiled\n");

  for (auto sz : sizes){
    int W=sz[0], H=sz[1], N=W*H;
    std::vector<float> img(N), out_cpu(N), out_naive(N), out_tiled(N);
    for (int i=0;i<N;++i) img[i] = float((i*1315423911u)%255)/255.f;

    float t_cpu   = run_cpu(img,W,H,k5,5,out_cpu);
    float t_naive = run_naive(img,W,H,k5,5,out_naive);
    float t_tiled = run_tiled5<16>(img,W,H,k5,out_tiled);

    double e1 = mae(out_cpu, out_naive);
    double e2 = mae(out_cpu, out_tiled);

    printf("%d,%d, %.3f, %.3f, %.3f, %.2f, %.2f, %.6f, %.6f\n",
           W,H, t_cpu, t_naive, t_tiled, t_cpu/t_naive, t_cpu/t_tiled, e1, e2);
  }
  return 0;
}
