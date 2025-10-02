# CUDA Convolution Pipeline — Tiled + Streams (Portfolio Project)

Accelerated 2D image convolution on NVIDIA GPUs using CUDA. The project shows:
1) CPU baseline;
2) naive CUDA;
3) tiled shared memory + constant memory;
4) end-to-end pipeline with pinned memory + CUDA streams.

## Results (sample)
- 1080p speedup (tiled vs CPU): ~147×; 4K: ~113×.
- Overlapped pipeline at 4K (60 frames): 11.11 FPS → 15.65 FPS (+41%).

See `benchmarks/results.csv` for the exact numbers.

## Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run
```bash
./build/conv_bench
./build/conv_pipeline
```
