# Makefile -- real AXPY (y = a*x + y) benchmark comparing
#   CUMP, CAMPARY, and mpc_cuda (cu_mpfr, cu_freal) at 128..16384 bits.
#
# Normally driven by ./build.sh (which also builds CUMP and unpacks CAMPARY
# from ../third_party).  All locations are relative or come from the
# environment:
#   CUDA_ARCH     sm_121 (GB10) | sm_90 (H100)
#   MPC_CUDA_DIR  mpc_cuda source tree with build/libmpc_cuda.a  (default ../mpc_cuda)
#   GMP_PREFIX    prefix of the system GMP                      (default /usr/local)
#   CUDA_DIR      CUDA toolkit                                  (default /usr/local/cuda)

CUDA_DIR  ?= /usr/local/cuda
NVCC      ?= $(CUDA_DIR)/bin/nvcc
CXX       ?= g++
CUDA_ARCH ?= sm_121
N         ?= 100000
GMP_PREFIX ?= /usr/local

TP           ?= ../third_party
CUMP_DIR     ?= $(TP)/build-$(CUDA_ARCH)/cump_sm121
CAMPARY_DIR  ?= $(TP)/src/CAMPARY/Doubles/src_gpu
MPC_CUDA_DIR ?= ../mpc_cuda
MPC_DIR       = $(MPC_CUDA_DIR)

BINS ?= axpy_cump axpy_campary axpy_mpc_mpfr axpy_mpc_freal devprops
COMMON = -O3 -DVLEN=$(N)

GMP_INC ?= -I$(GMP_PREFIX)/include
GMP_LIB ?= -L$(GMP_PREFIX)/lib -Xlinker -rpath -Xlinker $(GMP_PREFIX)/lib -lgmp
GMP_LIB_CXX ?= -L$(GMP_PREFIX)/lib -Wl,-rpath,$(GMP_PREFIX)/lib -lgmp

all: $(BINS)

# --- CAMPARY: header-only templates -----------------------------------------
axpy_campary: axpy_campary.cu bench_common.h
	$(NVCC) -arch=$(CUDA_ARCH) $(COMMON) -I$(CAMPARY_DIR) $(GMP_INC) \
	    -diag-suppress 20011,20012,20014 $< $(GMP_LIB) -o $@

# --- CUMP: nvcc emits host C++ (.cpp), then g++ compiles + links libcump.a ---
axpy_cump: axpy_cump.cu bench_common.h
	$(NVCC) -arch=$(CUDA_ARCH) -cuda $(COMMON) \
	    -I$(CUDA_DIR)/include -I$(CUMP_DIR) -I$(CUMP_DIR)/include $(GMP_INC) $< -o axpy_cump.cpp
	$(CXX) -O3 -I$(CUDA_DIR)/include -I$(CUMP_DIR) -I$(CUMP_DIR)/include $(GMP_INC) \
	    axpy_cump.cpp $(CUMP_DIR)/libcump.a -L$(CUDA_DIR)/lib64 -Wl,-rpath,$(CUDA_DIR)/lib64 \
	    $(GMP_LIB_CXX) -lcudart -o $@
	@rm -f axpy_cump.cpp

# --- mpc_cuda cu_mpfr_*: device-relocatable compile, device-link libmpc_cuda.a
MPC_DEFS = $(shell grep '^-D' $(MPC_DIR)/tools/mpfr_cuda_defs.txt | tr '\n' ' ')
MPC_INC  = -I$(MPC_DIR)/src/mpfr_cuda -I$(MPC_DIR)/include
axpy_mpc_mpfr: axpy_mpc_mpfr.cu bench_common.h $(MPC_DIR)/build/libmpc_cuda.a
	$(NVCC) -x cu -dc -arch=$(CUDA_ARCH) -O3 -fmad=false $(COMMON) $(MPC_DEFS) $(MPC_INC) $(GMP_INC) \
	    -diag-suppress 20011 $< -o axpy_mpc_mpfr.dco.o
	$(NVCC) -arch=$(CUDA_ARCH) -rdc=true -fmad=false -diag-suppress 20011 \
	    axpy_mpc_mpfr.dco.o $(MPC_DIR)/build/libmpc_cuda.a $(GMP_LIB) -o $@
	@rm -f axpy_mpc_mpfr.dco.o

# --- mpc_cuda cu_freal<PB>: header-only fixed-precision type (no lib link)
axpy_mpc_freal: axpy_mpc_freal.cu bench_common.h
	$(NVCC) -arch=$(CUDA_ARCH) -O3 -fmad=false $(COMMON) -I$(MPC_DIR)/include $(GMP_INC) \
	    -diag-suppress 20011 $< $(GMP_LIB) -o $@

devprops: devprops.cu
	$(NVCC) -arch=$(CUDA_ARCH) -O2 $< -o $@

clean:
	rm -f axpy_cump axpy_campary axpy_mpc_mpfr axpy_mpc_freal devprops axpy_cump.cpp axpy_mpc_mpfr.dco.o

.PHONY: all clean
