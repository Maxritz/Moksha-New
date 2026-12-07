# MOKSHA — direct single-command build (g++/clang++ on Linux, MinGW on Windows).
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -D_WIN32_WINNT=0x0A00
PYTHON ?= python
BENCH_BASELINE := tests/golden/bench_baseline.json
# Header dependency tracking is mandatory: struct layout changes must rebuild
# every translation unit that embeds the type (a stale mix corrupts the heap).
DEPFLAGS := -MMD -MP
INCLUDES := -Iinclude -Isrc -Itests
BUILD := build
LDLIBS := -lpthread

# Windows toolchains (native MinGW make, or a *-w64-mingw32 / clang-cl cross
# compiler) name their binaries *.exe and must link the C++ runtime statically:
# the DLL form would require libc++/libunwind/winpthread DLLs beside the
# executable, which contradicts the zero-dependency promise.
ifneq (,$(or $(findstring mingw,$(CXX)),$(findstring windows-gnu,$(CXX)),$(findstring clang-cl,$(CXX))))
  MOKSHA_WINDOWS := 1
endif
ifeq ($(OS),Windows_NT)
  MOKSHA_WINDOWS := 1
endif
ifdef MOKSHA_WINDOWS
  EXEEXT := .exe
  LDLIBS += -static -lpsapi
endif

SRCS := $(wildcard src/core/*.cpp) $(wildcard src/pal/*.cpp) $(wildcard src/gguf/*.cpp) \
        $(wildcard src/kernels/*.cpp) $(wildcard src/tokenizer/*.cpp) \
        $(wildcard src/moe/*.cpp) $(wildcard src/kv/*.cpp) $(wildcard src/vm/*.cpp) \
        src/moksha_api.cpp
OBJS := $(patsubst %.cpp,$(BUILD)/%.o,$(SRCS))
TESTS := test_gguf test_tokenizer test_dequant test_gateA test_gateB test_loop test_evict test_kvcompress test_batch test_kquant test_logits_ref test_pool_stress

.PHONY: all test clean bench-check bench-baseline
all: moksha_cli$(EXEEXT) moksha_bench$(EXEEXT) moksha_logits$(EXEEXT) $(TESTS:%=%$(EXEEXT))

$(BUILD)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) $(INCLUDES) -c $< -o $@

# zen3_box is the AVX2 translation box: compile the whole TU with -mavx2 so GCC
# emits correct 32-byte-aligned spills (per-function target() alone faults when
# a non-AVX caller only 16-aligns the Win64 stack).
$(BUILD)/src/kernels/zen3_box.o: CXXFLAGS += -mavx2 -mfma -mf16c

-include $(OBJS:.o=.d)

libmoksha.a: $(OBJS)
	ar rcs $@ $(OBJS)

moksha_cli$(EXEEXT): tools/moksha_cli.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

moksha_bench$(EXEEXT): tools/moksha_bench.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

moksha_logits$(EXEEXT): tools/moksha_logits.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_gguf$(EXEEXT): tests/test_gguf.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_tokenizer$(EXEEXT): tests/test_tokenizer.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_dequant$(EXEEXT): tests/test_dequant.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_gateA$(EXEEXT): tests/test_gateA.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_gateB$(EXEEXT): tests/test_gateB.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_loop$(EXEEXT): tests/test_loop.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_evict$(EXEEXT): tests/test_evict.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_kvcompress$(EXEEXT): tests/test_kvcompress.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test_batch$(EXEEXT): tests/test_batch.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)
test_kquant$(EXEEXT): tests/test_kquant.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)
test_pool_stress$(EXEEXT): tests/test_pool_stress.cpp libmoksha.a
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< libmoksha.a -o $@ $(LDLIBS)

test: all
	./test_gguf$(EXEEXT)
	./test_tokenizer$(EXEEXT)
	./test_dequant$(EXEEXT)
	./test_gateA$(EXEEXT)
	./test_gateB$(EXEEXT)
	./test_loop$(EXEEXT)
	./test_evict$(EXEEXT)
	./test_kvcompress$(EXEEXT)
	./test_batch$(EXEEXT)
	./test_kquant$(EXEEXT)
	./test_pool_stress$(EXEEXT)
	@./test_logits_ref$(EXEEXT) || [ $$? -eq 77 ]

# Numeric drift gate: re-runs the recorded configurations and fails when tok/s,
# arena/kv sizing or the logits fingerprint moves past tolerance.
bench-check: moksha_bench$(EXEEXT)
	$(PYTHON) tools/bench_check.py --baseline $(BENCH_BASELINE) \
		--bench ./moksha_bench$(EXEEXT) --reps 2

# Re-record the baseline from the current binary (intentional changes only).
bench-baseline: moksha_bench$(EXEEXT)
	$(PYTHON) tools/bench_check.py --baseline $(BENCH_BASELINE) \
		--bench ./moksha_bench$(EXEEXT) --update --reps 2

clean:
	rm -rf $(BUILD) libmoksha.a moksha_cli$(EXEEXT) moksha_bench$(EXEEXT) moksha_logits$(EXEEXT) \
	       $(TESTS:%=%$(EXEEXT)) *.gguf

# Note: CMake handles header dependencies natively.
