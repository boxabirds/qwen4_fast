# Zero-Python native Apple Silicon (arm64) Metal 3.1 build for qwen4_fast_metal
CXX      := clang++
CXXFLAGS := -arch arm64 -O3 -std=c++17 -fobjc-arc -Wall -Wno-unused-function
LDFLAGS  := -arch arm64 -framework Metal -framework Foundation

TARGET   := qwen4_fast_metal
EMBED_H  := csrc/metal/shaders_embedded.hpp
SHADERS  := csrc/metal/ggml_iq_tables_metal.h csrc/metal/kernels_iq.metal

TEST_PC  := test_prefix_cache_host

.PHONY: all clean test-prefix-cache

all: $(TARGET)

$(EMBED_H): $(SHADERS)
	@echo "[GEN] $@"
	@{ \
	  printf '#pragma once\nstatic const char* QWEN4_METAL_SHADER_SRC = R"METAL_SRC(\n'; \
	  cat csrc/metal/kernels_iq.metal | awk '/^#include "ggml_iq_tables_metal.h"$$/{system("cat csrc/metal/ggml_iq_tables_metal.h"); next} {print}'; \
	  printf ')METAL_SRC";\n'; \
	} > $@

$(TARGET): csrc/metal/engine_metal.mm csrc/metal/nvme_store.hpp csrc/model_format_iq.hpp csrc/prefix_cache_core.hpp $(EMBED_H)
	@echo "[CXX] $@"
	$(CXX) $(CXXFLAGS) csrc/metal/engine_metal.mm $(LDFLAGS) -o $@

# Host-side test of the prefix cache bookkeeping (no weights, no GPU): fake buffers, cold read vs cached run.
$(TEST_PC): tools/test_prefix_cache_host.cpp csrc/prefix_cache_core.hpp
	@echo "[CXX] $@"
	$(CXX) -O2 -std=c++17 -Wall -Wextra tools/test_prefix_cache_host.cpp -o $@

test-prefix-cache: $(TEST_PC)
	./$(TEST_PC)

clean:
	rm -f $(TARGET) $(EMBED_H) $(TEST_PC)
