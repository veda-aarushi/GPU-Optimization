#include <cstdio>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include "common.hpp"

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
      for(int j=-R;j<=R;++j){
        #pragma unroll
        for(int i=-R;i<=R;++i){
          acc += tile[ty+j][tx+i]*c_k5[(j+R)*K+(i+R)];
        }
      }
      out[oy*W+ox]=acc;
    }
  }
}

void fill_frame(float* dst, int W, int H, int f){
  for(int y=0;y<H;++y){
    for(int x=0;x<W;++x){
      float gx=float(x)/W, gy=float(y)/H;
      float v = 0.6f*gx + 0.4f*gy + 0.1f*std::sin((x+f*13)*0.01f) + 0.1f*std::cos((y-f*7)*0.013f);
      dst[y*W+x] = v;
    }
  }
}

int main(){
  const int W=3840, H=2160, N=W*H;
  const size_t BYTES = N*sizeof(float);
  const int FRAMES = 60;
  const int TILE = 16;

  float w[25] = {1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6, 4,16,24,16,4, 1,4,6,4,1};
  float s=0.f; for(float v: w) s+=v; for(int i=0;i<25;++i) w[i]/=s;
  CHECK_CUDA(cudaMemcpyToSymbol(c_k5, w, 25*sizeof(float)));

  // Sequential path
  {
    float *d_in=nullptr, *d_out=nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, BYTES));
    CHECK_CUDA(cudaMalloc(&d_out, BYTES));
    std::vector<float> h_in(N), h_out(N);
    dim3 block(TILE+5-1, TILE+5-1), grid((W+TILE-1)/TILE, (H+TILE-1)/TILE);
    auto t0 = std::chrono::high_resolution_clock::now();
    for(int f=0; f<FRAMES; ++f){
      fill_frame(h_in.data(), W,H,f);
      CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), BYTES, cudaMemcpyHostToDevice));
      conv2d_tiled_const5<TILE><<<grid,block>>>(d_in,W,H,d_out);
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, BYTES, cudaMemcpyDeviceToHost));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
    printf("Sequential (no overlap): %.2f ms total, %.2f fps\n", ms, FRAMES*1000.0/ms);
    cudaFree(d_in); cudaFree(d_out);
  }

  // Overlapped path
  {
    float* h_in[2];  float* h_out[2];
    float* d_in[2];  float* d_out[2];
    cudaStream_t s[2];
    for(int i=0;i<2;++i){
      CHECK_CUDA(cudaMallocHost(&h_in[i],  BYTES));
      CHECK_CUDA(cudaMallocHost(&h_out[i], BYTES));
      CHECK_CUDA(cudaMalloc(&d_in[i],  BYTES));
      CHECK_CUDA(cudaMalloc(&d_out[i], BYTES));
      CHECK_CUDA(cudaStreamCreate(&s[i]));
    }

    dim3 block(TILE+5-1, TILE+5-1), grid((W+TILE-1)/TILE, (H+TILE-1)/TILE);
    auto t0 = std::chrono::high_resolution_clock::now();
    for(int f=0; f<FRAMES; ++f){
      int b = f & 1;
      fill_frame(h_in[b], W,H,f);
      CHECK_CUDA(cudaMemcpyAsync(d_in[b], h_in[b], BYTES, cudaMemcpyHostToDevice, s[b]));
      conv2d_tiled_const5<TILE><<<grid,block,0,s[b]>>>(d_in[b],W,H,d_out[b]);
      CHECK_CUDA(cudaMemcpyAsync(h_out[b], d_out[b], BYTES, cudaMemcpyDeviceToHost, s[b]));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
    printf("Overlapped  (streams=2): %.2f ms total, %.2f fps\n", ms, FRAMES*1000.0/ms);

    for(int i=0;i<2;++i){
      cudaStreamDestroy(s[i]);
      cudaFree(d_in[i]); cudaFree(d_out[i]);
      cudaFreeHost(h_in[i]); cudaFreeHost(h_out[i]);
    }
  }
  return 0;
}
