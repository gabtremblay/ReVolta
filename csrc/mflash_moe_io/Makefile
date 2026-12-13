CXX ?= g++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC
LDFLAGS := -shared
LDLIBS := -luring

CUDA ?= /usr/local/cuda
MFLASHKV_ROOT ?=
MFLASHKV_ARCH ?= sm_70
MFLASHKV_DEPTH ?= 256

TARGET := libmflash_moe_io.so
BRIDGE_TARGET := libmflashkv_bridge.so

.PHONY: all mflashkv clean
all: $(TARGET)

$(TARGET): mflash_moe_io.cpp mflash_moe_io.h
	$(CXX) $(CXXFLAGS) $(LDFLAGS) mflash_moe_io.cpp $(LDLIBS) -o $(TARGET)

mflashkv: $(BRIDGE_TARGET)

$(BRIDGE_TARGET): mflashkv_bridge.cc mflashkv_bridge.h
	@test -n "$(MFLASHKV_ROOT)" || (echo "Set MFLASHKV_ROOT=/path/to/MFlashKV-sm70" >&2; exit 2)
	$(CXX) $(CXXFLAGS) -DMFLASHKV_IO_DEPTH=$(MFLASHKV_DEPTH) -DMFLASHKV_CUDA_LOCAL_ONLY \
		-I$(MFLASHKV_ROOT)/include -I$(CUDA)/include \
		$(LDFLAGS) mflashkv_bridge.cc \
		$(MFLASHKV_ROOT)/build/cuda-local/$(MFLASHKV_ARCH)/d$(MFLASHKV_DEPTH)/libmflashkv_cuda.a \
		-L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -Wl,-rpath,$(CUDA)/lib64 -lcudart -lcuda \
		-o $(BRIDGE_TARGET)

clean:
	rm -f $(TARGET) $(BRIDGE_TARGET)
