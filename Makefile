CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -mcpu=native -Iinclude
BUILD   := build
LIB_SRC := $(wildcard src/*.c)
LIB_OBJ := $(LIB_SRC:src/%.c=$(BUILD)/%.o)
TOOLS   := $(patsubst tools/%.c,$(BUILD)/%,$(wildcard tools/*.c))

all: $(BUILD)/libq4e.a $(TOOLS)

$(BUILD)/libq4e.a: $(LIB_OBJ)
	ar rcs $@ $^

$(BUILD)/%.o: src/%.c $(wildcard include/*.h src/*.h) | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/%: tools/%.c $(BUILD)/libq4e.a
	$(CC) $(CFLAGS) -o $@ $< $(BUILD)/libq4e.a -lpthread -lm

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all clean

# tests compare against the llama.cpp reference build in ref/llama-build
GGML_INC := ../llama.cpp/ggml/include
GGML_LIB := ref/llama-build/bin

$(BUILD)/test-%: tests/test-%.c $(BUILD)/libq4e.a
	$(CC) $(CFLAGS) -I$(GGML_INC) -I../llama.cpp/include -o $@ $< $(BUILD)/libq4e.a -L$(GGML_LIB) -lllama -lggml-base -lm -Wl,-rpath,$(abspath $(GGML_LIB))

test: $(BUILD)/test-quant $(BUILD)/test-kernels $(BUILD)/test-tokenizer
	$(BUILD)/test-quant $(MODEL)
	$(BUILD)/test-kernels $(firstword $(MODEL))
	$(BUILD)/test-tokenizer $(firstword $(MODEL)) ../llama.cpp/README.md ../llama.cpp/models/ggml-vocab-qwen35.gguf.inp 2>/dev/null | tail -1

.PHONY: test

# reference dump tool, linked against the llama.cpp build in ref/llama-build
$(BUILD)/ref-dump: ref/dump.cpp | $(BUILD)
	c++ -O2 -std=c++17 -I../llama.cpp/include -I$(GGML_INC) -o $@ $< -L$(GGML_LIB) -lllama -lggml -lggml-base -Wl,-rpath,$(abspath $(GGML_LIB))
