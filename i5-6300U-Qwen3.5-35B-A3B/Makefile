CC      ?= gcc
ARCH    ?= -march=native -mtune=native
CFLAGS  ?= -O3 $(ARCH) -mavx2 -mfma -mf16c -fno-math-errno -fno-trapping-math -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -g
LDFLAGS ?= -lm -lpthread

SRC  = src/quant.c src/threadpool.c src/model.c src/tokenizer.c src/sampler.c src/engine.c src/server.c
OBJ  = $(SRC:.c=.o) src/kernels_x86.o
HDRS = $(wildcard src/*.h) tools/json.h

all: ik ik-convert test-quant test-model

src/%.o: src/%.c $(HDRS)
	$(CC) $(CFLAGS) -c $< -o $@

src/%.o: src/%.S
	$(CC) -c $< -o $@

ik: $(OBJ) src/main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

ik-convert: tools/convert.c tools/json.h src/quant.o src/kernels_x86.o $(HDRS)
	$(CC) $(CFLAGS) tools/convert.c src/quant.o src/kernels_x86.o -o $@ $(LDFLAGS)

test-quant: tests/test_quant.c src/quant.o src/kernels_x86.o $(HDRS)
	$(CC) $(CFLAGS) tests/test_quant.c src/quant.o src/kernels_x86.o -o $@ $(LDFLAGS)

clean:
	rm -f src/*.o ik ik-convert test-quant test-model

.PHONY: all clean

test-model: tests/test_model.c $(OBJ) $(HDRS)
	$(CC) $(CFLAGS) tests/test_model.c $(OBJ) -o $@ $(LDFLAGS)

TINY ?= build/test
TOKS := 5,17,99,3,42,7,150,11
# 1) kernel unit tests  2) engine vs pure-Python reference (f32, all execution
# modes, MTP)  3) quantised kernels vs f32 weights with identical quantisation
# error, on a 256-dim BF16 checkpoint
check: ik-convert test-quant test-model
	./test-quant
	python3 tests/make_tiny.py $(TINY)/a 1 F32 >/dev/null
	./ik-convert $(TINY)/a $(TINY)/a/f32.ikm --preset f32 2>/dev/null
	python3 tests/ref_forward.py $(TINY)/a $(TOKS) > $(TINY)/a/ref.json
	for mode in batch decode verify; do ./test-model $(TINY)/a/f32.ikm $(TOKS) $$mode > $(TINY)/a/out.json && \
	  echo "[f32 $$mode]" && python3 tests/compare.py $(TINY)/a/ref.json $(TINY)/a/out.json 1e-3 || exit 1; done
	python3 tests/make_tiny.py $(TINY)/b 3 BF16 q,tame >/dev/null
	python3 tests/ref_forward.py $(TINY)/b $(TOKS) > $(TINY)/b/ref.json
	./ik-convert $(TINY)/b $(TINY)/b/f32.ikm --preset f32 2>/dev/null
	./test-model $(TINY)/b/f32.ikm $(TOKS) verify > $(TINY)/b/out.json && echo "[bf16 input]" && \
	  python3 tests/compare.py $(TINY)/b/ref.json $(TINY)/b/out.json 1e-3
	for p in q8 default quality fast; do ./ik-convert $(TINY)/b $(TINY)/b/q.ikm --preset $$p 2>/dev/null && \
	  ./ik-convert $(TINY)/b $(TINY)/b/rt.ikm --preset $$p --roundtrip 2>/dev/null && \
	  ./test-model $(TINY)/b/rt.ikm $(TOKS) decode > $(TINY)/b/rt.json && \
	  ./test-model $(TINY)/b/q.ikm $(TOKS) verify > $(TINY)/b/q.json && echo "[$$p kernels vs round-trip]" && \
	  python3 tests/compare.py $(TINY)/b/rt.json $(TINY)/b/q.json 0.1 || exit 1; done
	./test-model $(TINY)/a/f32.ikm $(TOKS) gen
	./test-model $(TINY)/b/q.ikm $(TOKS) gen
	$(CC) $(CFLAGS) tests/test_template.c $(OBJ) -o $(TINY)/test-template $(LDFLAGS)
	for f in tests/template_cases/*.json; do python3 tests/ref_template.py < $$f > $(TINY)/ref.txt && \
	  $(TINY)/test-template < $$f > $(TINY)/c.txt && cmp -s $(TINY)/ref.txt $(TINY)/c.txt && \
	  echo "[template] $$f identical" || { echo "[template] $$f DIFFERS"; exit 1; }; done
	@echo "ALL CHECKS PASSED"
