CXX         := g++
CXXFLAGS    := -O2 -std=c++17 -Wall -Wextra -Iinclude
CPUFLAGS    := -O3 -std=c++17 -march=native -msse4.2 -Wall -Wextra -Iinclude
LDFLAGS     := -lvulkan

TARGET      := gna_runner
SHADER_INT8 := shaders/mlp_int8.spv
SHADER_FP32 := shaders/mlp_fp32.spv

SUBGROUP ?= 1

all: $(SHADER_INT8) $(SHADER_FP32) $(TARGET)

$(SHADER_INT8): shaders/mlp_int8.comp
	glslangValidator -V $< -o $@

$(SHADER_FP32): shaders/mlp_fp32.comp
	glslangValidator -V --target-env vulkan1.1 -DUSE_SUBGROUP=$(SUBGROUP) $< -o $@

src/gna_vfio.o: src/gna_vfio.cpp include/gna_vfio.h include/gna_hw.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

src/vulkan_mlp.o: src/vulkan_mlp.cpp include/vulkan_mlp.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

src/cpu_mlp.o: src/cpu_mlp.cpp include/cpu_mlp.h
	$(CXX) $(CPUFLAGS) -c $< -o $@

src/main.o: src/main.cpp include/gna_vfio.h include/gna_hw.h include/cpu_mlp.h include/vulkan_mlp.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): src/gna_vfio.o src/vulkan_mlp.o src/cpu_mlp.o src/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -f src/*.o $(SHADER_INT8) $(SHADER_FP32) $(TARGET)

ship:
	rm -f src/*.o $(SHADER_INT8) $(SHADER_FP32)

.PHONY: all clean
