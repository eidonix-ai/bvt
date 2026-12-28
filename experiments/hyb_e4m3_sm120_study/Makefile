# SPDX-License-Identifier: Apache-2.0
# Build all 4 SM120 (sm_120a) CUDA libraries with 0 B stack / 0 B spill verification.
# Override NVCC / CXX as needed, e.g.:
#   make NVCC=/usr/local/cuda-13.3/bin/nvcc CXX=/usr/bin/g++-13

NVCC ?= nvcc
CXX  ?= g++
ARCH ?= -gencode arch=compute_120a,code=sm_120a
NVCC_FLAGS := -ccbin $(CXX) -std=c++20 -O3 --shared -Xcompiler -fPIC $(ARCH) --ptxas-options=-v

LIBS := libhyb_wava_sm120.so libsm120_hyb_bench.so libhyb_wave2_d2_8k.so libsm120_tile4x32_proof.so

.PHONY: all clean

all: $(LIBS)

libhyb_wava_sm120.so: hyb_wava_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

libsm120_hyb_bench.so: sm120_hyb_bench_kernels.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

libhyb_wave2_d2_8k.so: hyb_wave2_d2_8k.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

libsm120_tile4x32_proof.so: sm120_tile4x32_proof.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f $(LIBS)
