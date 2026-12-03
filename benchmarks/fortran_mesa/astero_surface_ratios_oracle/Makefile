# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 astero Kjeldsen and ratio-sigma oracle (#860).

FC = gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none -std=f2008

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_MODS := math utils const forum
ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_PRIVATE_MOD_DIRS := $(wildcard $(addsuffix /make,$(addprefix $(MESA_DIR)/,$(MESA_MODS))))
MESA_INCS := -I$(MESA_DIR)/include $(addprefix -I,$(MESA_PRIVATE_MOD_DIRS))
MESA_LIB_PATH = $(MESA_DIR)/lib/lib$(1).a
else
MESA_INCS := $(foreach m,$(MESA_MODS),$(if $(wildcard $(MESA_DIR)/build/$(m)),-I$(MESA_DIR)/build/$(m)/include -I$(MESA_DIR)/build/$(m)/modules))
MESA_LIB_PATH = $(firstword $(wildcard $(MESA_DIR)/build/$(1)/lib/lib$(1).a) $(MESA_DIR)/build/$(1)/lib/lib$(1).a)
endif

MESA_LIBS := $(call MESA_LIB_PATH,math) $(call MESA_LIB_PATH,utils) $(call MESA_LIB_PATH,const) $(call MESA_LIB_PATH,forum)

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)" MESASDK_MATH_SLOT="$${MESASDK_MATH_SLOT:-crmath}"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_CRMATH := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm")
SDK_CRLIBM := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrlibm")
SDK_LIBS := -Wl,-rpath,$(MESASDK_ROOT)/lib -Wl,-rpath,$(MESASDK_ROOT)/lib64 $(SDK_CRMATH) $(SDK_CRLIBM)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link 2>/dev/null) $(shell mesasdk_crlibm_link 2>/dev/null)
endif
endif

BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_astero_surface_ratios_oracle
OBJS := $(BUILD_DIR)/astero_surface_ratios_kernels.o $(BUILD_DIR)/gen_astero_surface_ratios_oracle.o

.PHONY: all run clean

all: $(BIN)

$(BUILD_DIR)/astero_surface_ratios_kernels.o: astero_surface_ratios_kernels.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/gen_astero_surface_ratios_oracle.o: gen_astero_surface_ratios_oracle.f90 $(BUILD_DIR)/astero_surface_ratios_kernels.o
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -c $< -o $@

$(BIN): $(OBJS)
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(OBJS) $(MESA_LIBS) $(SDK_LIBS) -o $@

run: $(BIN)
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" $(BIN)

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod
	rmdir $(BUILD_DIR) 2>/dev/null || true
