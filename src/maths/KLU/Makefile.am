## Process this file with automake to produce Makefile.in

EXTRA_DIST = SuiteSparse.org klu_cuda_dense_tail.cu

noinst_LTLIBRARIES = libKLU_real.la libKLU_complex.la libKLU.la

noinst_HEADERS = \
    amd_internal.h \
    btf_internal.h \
    klu_internal.h \
    klu_version.h \
    klu_sptrsv.h \
    klu_sptrsv.c \
    klu_dd.h \
    klu_dd_methods.h \
    klu_dense_tail_host.h \
    klu_apple_sme2.h \
    klu_cuda_dense_tail.h \
    klu_jit_x64.h \
    klu_jit_arm64_emit.h


libKLU_real_la_SOURCES = 	\
	klu.c			\
	klu_diagnostics.c	\
	klu_dump.c		\
	klu_extract.c		\
	klu_factor.c		\
	klu_free_numeric.c 	\
	klu_kernel.c		\
	klu_multiply.c		\
	klu_refactor.c		\
	klu_scale.c		\
	klu_solve.c		\
	klu_sort.c		\
	klu_tsolve.c		\
	klu_utils.c


libKLU_real_la_CPPFLAGS = @AM_CPPFLAGS@ -I$(top_srcdir)/src/include


libKLU_complex_la_SOURCES = 	\
	klu.c			\
	klu_diagnostics.c	\
	klu_dump.c		\
	klu_extract.c		\
	klu_factor.c		\
	klu_free_numeric.c 	\
	klu_kernel.c		\
	klu_multiply.c		\
	klu_refactor.c		\
	klu_scale.c		\
	klu_solve.c		\
	klu_sort.c		\
	klu_tsolve.c		\
	klu_utils.c


libKLU_complex_la_CPPFLAGS = @AM_CPPFLAGS@ -I$(top_srcdir)/src/include -DCOMPLEX


libKLU_la_SOURCES =		\
	amd_1.c			\
	amd_2.c			\
	amd_aat.c		\
	amd_control.c		\
	amd_defaults.c		\
	amd_dump.c		\
	amd_global.c		\
	amd_info.c		\
	amd_order.c		\
	amd_postorder.c		\
	amd_post_tree.c		\
	amd_preprocess.c	\
	amd_valid.c		\
	btf_maxtrans.c		\
	btf_order.c		\
	btf_strongcomp.c	\
	colamd.c		\
	colamd_global.c		\
	klu_analyze.c		\
	klu_analyze_given.c	\
	klu_defaults.c		\
	klu_free_symbolic.c	\
	klu_memory.c		\
	klu_jit_x64.c		\
	klusmp.c

libKLU_la_LIBADD =		\
	libKLU_real.la		\
	libKLU_complex.la

if OPT_CUDA
noinst_LIBRARIES = libklucuda.a
libklucuda_a_SOURCES =
libklucuda.a: klu_cuda_dense_tail.o
	$(AR) rcs $@ klu_cuda_dense_tail.o
	$(RANLIB) $@
klu_cuda_dense_tail.o: $(srcdir)/klu_cuda_dense_tail.cu $(srcdir)/klu_cuda_dense_tail.h
	$(NVCC) $(CUDA_NVCCFLAGS) -Xcompiler -fPIC -I$(top_srcdir)/src/include -I$(srcdir) -c $< -o $@
CLEANFILES = klu_cuda_dense_tail.o libklucuda.a
endif


libKLU_la_CPPFLAGS = @AM_CPPFLAGS@ -I$(top_srcdir)/src/include
AM_CFLAGS = $(STATIC)

MAINTAINERCLEANFILES = Makefile.in
