# qe: hybrid CPU+GPU inference engine for Qwen3.5/3.6-35B-A3B on a Ryzen 7 5800H + RTX 3070 Laptop.
NVCC    ?= nvcc
CXX     ?= g++
CC      ?= gcc
ARCH    ?= -march=native -mtune=native
CXXFLAGS ?= -O3 $(ARCH) -std=c++17 -Wall -Wno-unused-function -g
CFLAGS  ?= -O3 $(ARCH) -std=gnu11 -Wall -Wno-unused-function -Wno-unused-parameter -g
NVFLAGS ?= -O3 -std=c++17 -arch=sm_86 -lineinfo -Xcompiler -Wall,-Wno-unused-function
LDFLAGS ?= -lcudart -lpthread -lm

OBJ = build/engine.o build/gguf.o build/quants.o build/cpu_moe.o build/tok_gguf.o build/tokenizer.o build/sampler.o build/server.o build/server_glue.o
HDRS = $(wildcard src/*.h src/*.cuh)

all: qe

build/%.o: src/%.cu $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/%.o: src/%.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%.o: src/%.c $(HDRS)
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

qe: $(OBJ) build/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

# kernel tests and micro-benchmarks (need the model: MODEL=path/to/model.gguf)
test-cpu-quants: tests/test_cpu_quants.cpp build/quants.o build/gguf.o
	$(CXX) $(CXXFLAGS) $^ -o $@

bench-cpu-moe: tests/bench_cpu_moe.cpp build/quants.o build/gguf.o build/cpu_moe.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -lpthread

bench-scaling: tests/bench_scaling.cpp build/quants.o build/gguf.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -lpthread

bench-iq3: tests/bench_iq3.cpp build/quants.o build/gguf.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -lpthread

bench-gemv: tests/bench_gemv.cu build/quants.o build/gguf.o
	$(NVCC) $(NVFLAGS) $^ -o $@

MODEL ?= $(HOME)/AI_agent/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf
check: qe test-cpu-quants
	./test-cpu-quants $(MODEL)
	./qe run -m $(MODEL) -p "What is the capital of France? Answer in one sentence." -n 20 -q

clean:
	rm -rf build qe test-cpu-quants bench-cpu-moe bench-scaling bench-gemv bench-iq3

.PHONY: all clean check
