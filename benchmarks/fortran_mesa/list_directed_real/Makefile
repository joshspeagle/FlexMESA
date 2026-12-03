# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the GNU Fortran list-directed real(dp) oracle (#1022).

FC := gfortran
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
endif

FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -std=f2008

BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_list_directed_real

.PHONY: all run clean

all: $(BIN)

$(BIN): gen_list_directed_real.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $< -o $@

run: $(BIN)
	$(BIN)

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod
	rmdir $(BUILD_DIR) 2>/dev/null || true
