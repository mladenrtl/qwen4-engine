CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -mcpu=native -Iinclude
BUILD   := build
LIB_SRC := $(wildcard src/*.c)
LIB_OBJ := $(LIB_SRC:src/%.c=$(BUILD)/%.o) $(BUILD)/metal.o
TOOLS   := $(patsubst tools/%.c,$(BUILD)/%,$(wildcard tools/*.c))

# the GPU path; make METAL=0 builds without it
METAL ?= 1
ifeq ($(METAL),1)
METAL_FLAGS := -fobjc-arc
LIBS        := -framework Metal -framework Foundation
else
METAL_FLAGS := -DQ4E_NO_METAL
LIBS        :=
endif

all: $(BUILD)/libq4e.a $(TOOLS)

$(BUILD)/libq4e.a: $(LIB_OBJ)
	ar rcs $@ $^

$(BUILD)/%.o: src/%.c $(wildcard include/*.h src/*.h) | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

# metal.o is rebuilt when METAL changes: the stamp file holds the last value
$(BUILD)/metal.flags: FORCE | $(BUILD)
	@echo '$(METAL)' | cmp -s - $@ || echo '$(METAL)' > $@

$(BUILD)/metal.o: src/metal.m $(wildcard include/*.h) $(BUILD)/metal.flags | $(BUILD)
	$(CC) $(CFLAGS) $(METAL_FLAGS) -x objective-c -c -o $@ $<

FORCE:

src/metal_src.c: src/metal/kernels.metal tools/gen-metal-src.py
	python3 tools/gen-metal-src.py $< $@

$(BUILD)/%: tools/%.c $(BUILD)/libq4e.a
	$(CC) $(CFLAGS) -o $@ $< $(BUILD)/libq4e.a -lpthread -lm $(LIBS)

# GPU measuring tool (task 4.4), built by name only: make build/gpu-bench
$(BUILD)/gpu-bench: tools/gpu-bench.m $(BUILD)/libq4e.a
	$(CC) $(CFLAGS) -fobjc-arc -x objective-c -o $@ $< -x none $(BUILD)/libq4e.a -lpthread -lm -framework Metal -framework Foundation

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all clean FORCE

# tests compare against the llama.cpp reference build in ref/llama-build
GGML_INC := ../llama.cpp/ggml/include
GGML_LIB := ref/llama-build/bin

$(BUILD)/test-%: tests/test-%.c $(BUILD)/libq4e.a
	$(CC) $(CFLAGS) -I$(GGML_INC) -I../llama.cpp/include -o $@ $< $(BUILD)/libq4e.a -L$(GGML_LIB) -lllama -lggml-base -lm $(LIBS) -Wl,-rpath,$(abspath $(GGML_LIB))

test: $(BUILD)/test-quant $(BUILD)/test-kernels $(BUILD)/test-tokenizer $(BUILD)/test-chat $(BUILD)/test-metal $(BUILD)/test-cache
	$(BUILD)/test-cache
	$(BUILD)/test-quant $(MODEL)
	$(BUILD)/test-kernels $(firstword $(MODEL))
	[ "$(METAL)" = 0 ] || $(BUILD)/test-metal $(firstword $(MODEL))
	$(BUILD)/test-tokenizer $(firstword $(MODEL)) ../llama.cpp/README.md ../llama.cpp/models/ggml-vocab-qwen35.gguf.inp 2>/dev/null | tail -1
	$(BUILD)/test-chat --parser
	$(BUILD)/test-chat $(firstword $(MODEL)) --inject
	@while read k t th; do \
		tl=""; [ "$$t" = 1 ] && tl="tests/chat/$$k.tools.json"; tk=""; [ "$$th" = 1 ] && tk="--think"; \
		$(BUILD)/test-chat $(firstword $(MODEL)) tests/chat/$$k.rendered.txt tests/chat/$$k.json $$tl $$tk || exit 1; \
	done < tests/chat/cases.txt

.PHONY: test

# reference dump tool, linked against the llama.cpp build in ref/llama-build
$(BUILD)/ref-dump: ref/dump.cpp | $(BUILD)
	c++ -O2 -std=c++17 -I../llama.cpp/include -I$(GGML_INC) -o $@ $< -L$(GGML_LIB) -lllama -lggml -lggml-base -Wl,-rpath,$(abspath $(GGML_LIB))

# renders a chat through llama.cpp's template engine, to make the expected files in tests/chat
$(BUILD)/ref-render: ref/render.cpp | $(BUILD)
	c++ -O1 -std=c++17 -I../llama.cpp/common -I../llama.cpp/include -I$(GGML_INC) -I../llama.cpp/vendor -I../llama.cpp/vendor/nlohmann -o $@ $< \
		-L$(GGML_LIB) -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$(abspath $(GGML_LIB))

# saving and resuming a sequence gives the same logits; needs the model
test-snapshot: $(BUILD)/test-snapshot
	$(BUILD)/test-snapshot $(firstword $(MODEL)) ref/runs/p-long.txt

# end-to-end test of the HTTP server; starts and stops it
test-server: $(BUILD)/q4e-server
	python3 tests/test-server.py $(firstword $(MODEL))

.PHONY: test-server test-snapshot
