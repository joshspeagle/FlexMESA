# Build the DGEEV tap wrapper and the replay driver (#807).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> all
#
# replay_dgeev links the MESA SDK x86_64-linux-26.6.1 LAPACK and BLAS that
# MESA's makefile_header selects (USE_CRMATH = YES exports
# MESASDK_MATH_SLOT = crmath), exactly as libstar is linked into MESA.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .

$(OUT_DIR)/dgeev_tap_wrap.o : dgeev_tap_wrap.c
	gcc -O2 -c $< -o $@

$(OUT_DIR)/replay_dgeev : replay_dgeev.f90
	gfortran -O2 -J$(OUT_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

all : $(OUT_DIR)/dgeev_tap_wrap.o $(OUT_DIR)/replay_dgeev

.PHONY: all
