# configure.ac script for ngspice
#
# This file is part of ngspice.
#
# (Process this file with autoconf to produce a configure script.)
#
# This configure file has been updated to mostly follow the guidance in the
# GNU Autoconf manual for version 2.59


# Initialization
# ---------------

# Ensure a recent version of Autoconf is in use
# Older versions may not work with this script and this will report the
# problem to the user.
AC_PREREQ([2.70])

m4_define([ngspice_major_version], [47])
m4_define([ngspice_minor_version], [0])
m4_define([ngspice_version],
      [ngspice_major_version])

# Initialization of configure
AC_INIT([ngspice], [ngspice_version], [http://ngspice.sourceforge.net/bugrep.html])

# Revision stamp the generated ./configure script
AC_REVISION([$Revision: ngspice_version$])

# Unique file in the source directory
AC_CONFIG_SRCDIR([src/ngspice.c])

# Create a configuration header
AC_CONFIG_HEADERS([src/include/ngspice/config.h])

# Initialize automake stuff
AM_INIT_AUTOMAKE([-Wall -Werror nostdinc serial-tests])
m4_ifdef([AM_SILENT_RULES], [AM_SILENT_RULES([yes])])

ext_CFLAGS="${CFLAGS+yes}"

AC_PROG_CC
AC_PROG_CXX
AX_PROG_CC_FOR_BUILD

m4_ifdef([AM_PROG_AR], [AM_PROG_AR])

AC_SUBST([AM_CPPFLAGS], ['-I. -I$(srcdir) -I$(top_builddir)/src/include'])

AC_CONFIG_MACRO_DIR([m4])

# Enable the automatically build of shared and static libraries
LT_INIT([shared static])

# Setting the libtool versioning
###################################################################################
#                                                                                 #
#  To set the version of the library, libtool provides the -version-info          #
#  parameter, which accepts three numbers, separated by colons, that are called   #
#  respectively, current, revision and age. Both their name and their behavior,   #
#  nowadays, have to be considered fully arbitrary, as the explanation provided   #
#  in the official documentation is confusing to say the least, and can be, in    #
#  some cases, considered completely wrong.                                       #
#  https://autotools.io/libtool/version.html                                      #
#                                                                                 #
###################################################################################
#
# How to work with the libtool versioning?
#
# Follow the following steps from top to bottom. This means always start at point 1
# if you plan to make a release and change the values.
# Every new library starts with a version 'current'  (short 'c') = 0
#                                         'revision' (short 'r') = 0
#                                         'age'      (short 'a') = 0
#
# Update the libtool versioning only after the release of a public release of ngspice.
# Go through the following checklist from top to bottom and check your needs, following
# the reminded changes if you can say "Yes" for specific check.
#
# 1. Only existing code has changed, no functional changes.
#    If the library source code has changed but *no* new symbols were added at all
#    since the last update, then increment the revision (c:r:a becomes c:r+1:a).
#    This is usually happen if the existing source of a function was changed for
#    bug fixing e.g.
#
#  --> Increase the 'LT_NGSPICE_REVISION' value with *every* new software release
#      within one release cycle.
#
# 2. Interfaces were added, functions have changed or are removed.
#    If any interfaces [exported functions or data] have been added, got internal
#    changes that implies a different behavior or removed and by this the visible
#    symbols have changed since the last update, increment current, and set the
#    revision to 0 (c:r:a becomes c+1:r=0:a).
#    The new modified behavior of the library isn't backward compatible!
#
#  --> Increase the 'LT_NGSPICE_CURRENT' value whenever as an interface has been added
#      or removed. This implies also a API change! You mostly have to change the
#      'ngspice_major_version'!
#  --> Set 'LT_NGSPICE_REVISION' to 0.
#
# 3. Interfaces were added but none removed or changed.
#    If any interfaces have been added since the last public release and non of the
#    existing interfaces were removed and existing interfaces have not changed internal
#    functionality then the new library is backward compatible. Existing binaries can
#    use the new library the same way than as the existing old library without loosing
#    existing functionality or breakage.
#    Increase age by 1 (c:r:a becomes c:r:a+1).
#
#  --> Increase the 'LT_NGSPICE_AGE' value only if the changes made to the ABI are
#      backward compatible.
#
# 4. Interfaces were removed or have functional changes.
#    If any interfaces within the library have been removed since the last public
#    release or got some internal changes that let the interface act different than
#    before, then set age to 0. The library isn't backwards compatible.
#
#  --> Set 'LT_NGSPICE_AGE' to 0.

LT_NGSPICE_CURRENT=0
LT_NGSPICE_REVISION=16
LT_NGSPICE_AGE=0
LIBNGSPICE_SO_VERSION=$LT_NGSPICE_CURRENT.$LT_NGSPICE_REVISION.$LT_NGSPICE_AGE

# Announce the libtool version
AC_SUBST(LT_NGSPICE_CURRENT)
AC_SUBST(LT_NGSPICE_REVISION)
AC_SUBST(LT_NGSPICE_AGE)
AC_SUBST(LIBNGSPICE_SO_VERSION)

# Defining the API Version
LIBNGSPICE_API_VERSION=0
AC_SUBST(LIBNGSPICE_API_VERSION)

# Package Options
# ---------------

# --enable-debug: add -g and -Wall  option to the compiler
AC_ARG_ENABLE([debug],
    [AS_HELP_STRING([--enable-debug], [Add -g option for compilation (default is without -g)])])

# --disable-xspice: define XSPICE in the code. This is for xspice support
AC_ARG_ENABLE([xspice],
    [AS_HELP_STRING([--disable-xspice], [Disable XSPICE enhancements])])

# --disable-osdi: undefine OSDI in the code. This is for osdi support
AC_ARG_ENABLE([osdi],
    [AS_HELP_STRING([--disable-osdi], [Disable OSDI integration])])

# --enable-cider: define CIDER in the code. This is for CIDER support
AC_ARG_ENABLE([cider],
    [AS_HELP_STRING([--enable-cider], [Enable CIDER enhancements])])

# --enable-pss: enable PSS Analysis
AC_ARG_ENABLE([pss],
    [AS_HELP_STRING([--enable-pss], [Enable PSS Analysis, (experimental)])])

# --disable-sp: disable S Parameter Analysis
AC_ARG_ENABLE([sp],
    [AS_HELP_STRING([--disable-sp], [Disable S parameter Analysis])])

# --enable-relpath: Relative path for binary and data. Default is "no".
# ngspice shared may want relative paths for spinit etc.
AC_ARG_ENABLE([relpath],
    [AS_HELP_STRING([--enable-relpath], [Enable relative paths for spinit etc. Default=no])])

# --with-readline:  Includes GNU readline support into CLI.  Default is "yes".
AC_ARG_WITH([readline],
    [AS_HELP_STRING([--with-readline[=yes/no]], [Enable GNU readline support for CLI. Default=yes.])])

# --with-editline:  Includes BSD Editline support into CLI.  Default is "no".
AC_ARG_WITH([editline],
    [AS_HELP_STRING([--with-editline[=yes/no]], [Enable BSD editline support for CLI. Default=no.])])

# --with-tcl: define TCL_MODULE in the code. This is for tcl support
AC_ARG_WITH([tcl],
    [AS_HELP_STRING([--with-tcl=tcldir], [Compiles  the tcl module instead,  experimental, see README.tcl])])

# --with-ngshared: define SHARED_MODULE in the code. This is for ngspice as shared library (or dll)
AC_ARG_WITH([ngshared],
    [AS_HELP_STRING([--with-ngshared], [Compiles ngspice as shared library (dll)])])

# --disable-utf8: don't use utf-8 and tchar for string representation, UNICODE support disabled
AC_ARG_ENABLE([utf8],
    [AS_HELP_STRING([--disable-utf8], [Don't use utf-8 or tchar (default is UNICODE support with utf-8)])])

# --enable-shortcheck: CMC quality check only for BSIM3/4 to shorten check time
AC_ARG_ENABLE([shortcheck],
    [AS_HELP_STRING([--enable-shortcheck], [CMC QA check only for BSIM4/4])])

# --with-fftw3: Use fftw3 for Fourier transforms.  Default is "yes".
AC_ARG_WITH([fftw3],
    [AS_HELP_STRING([--with-fftw3[=yes/no]], [Use fftw3 for Fourier transforms. Default=yes.])])

# --disable-klu: Do not use the KLU linear systems solver
AC_ARG_ENABLE([klu],
    [AS_HELP_STRING([--disable-klu], [Use KLU linear systems solver. Default=yes.])])

# old options, not maintained, may even not work at all

# --enable-oldapps: define OLDAPPS
AC_ARG_ENABLE([oldapps],
    [AS_HELP_STRING([--enable-oldapps], [Enable making old, outdated apps.])])

# --enable-ansi: try to force --ansi option to the compiler
AC_ARG_ENABLE([ansi],
    [AS_HELP_STRING([--enable-ansi], [Force --ansi option for compilation])])

# --enable-gprof: add -pg option to the compiler (GCC)
AC_ARG_ENABLE([gprof],
   [AS_HELP_STRING([--enable-gprof], [Produce gprof profiling data in 'gmon.out' (GCC only).])])

# --enable-nobypass: define NOBYPASS for the code
AC_ARG_ENABLE([nobypass],
    [AS_HELP_STRING([--enable-nobypass], [Don't bypass recalculations of slowly changing variables])])

# --enable-capbypass: define CAPBYPASS for the code
AC_ARG_ENABLE([capbypass],
    [AS_HELP_STRING([--enable-capbypass], [Bypass calculation of cbd/cbs in the mosfets if the vbs/vbd voltages are unchanged])])

# --enable-nodelimiting: define NODELIMITING for the code
AC_ARG_ENABLE([nodelimiting],
    [AS_HELP_STRING([--enable-nodelimiting], [Experimental damping scheme.])])

# --enable-predictor: define PREDICTOR for the code
AC_ARG_ENABLE([predictor],
    [AS_HELP_STRING([--enable-predictor], [Enable a predictor method for convergence.])])

# --enable-newpred: define NEWPRED for the code
AC_ARG_ENABLE([newpred],
    [AS_HELP_STRING([--enable-newpred], [Enable NEWPRED whatever it is(?)])])

# --enable-sense2: define WANT_SENSE2 for the code
AC_ARG_ENABLE([sense2],
    [AS_HELP_STRING([--enable-sense2], [Use spice2 sensitivity analysis.])])

# --enable-ftedebug: enable frontend debug macros
AC_ARG_ENABLE([ftedebug],
    [AS_HELP_STRING([--enable-ftedebug], [Enable ngspice frontend debug])])

# --enable-cpdebug: enable frontend debug macros
AC_ARG_ENABLE([cpdebug],
    [AS_HELP_STRING([--enable-cpdebug], [Enable ngspice shell debug])])

# --enable-sensdebug: define SENSDEBUG for the code
AC_ARG_ENABLE([sensdebug],
    [AS_HELP_STRING([--enable-sensdebug], [Debug sensitivity code *SENSDEBUG*])])

# --enable-asdebug: define ASDEBUG for the code
AC_ARG_ENABLE([asdebug],
    [AS_HELP_STRING([--enable-asdebug], [Debug sensitivity code *ASDEBUG*])])

# --enable-stepdebug: define STEPDEBUG for the code
AC_ARG_ENABLE([stepdebug],
    [AS_HELP_STRING([--enable-stepdebug], [Unknown debug option])])

# --enable-pzdebug: define PZDEBUG for the code
AC_ARG_ENABLE([pzdebug],
    [AS_HELP_STRING([--enable-pzdebug], [Debug pole/zero code])])

# --enable-blktmsdebug: define D_DBG_BLOCKTIMES for the code
AC_ARG_ENABLE([blktmsdebug],
    [AS_HELP_STRING([--enable-blktmsdebug], [Debug distortion code *BLOCKTIMES*])])

# --enable-smltmsdebug: define D_DBG_SMALLTIMES for the code
AC_ARG_ENABLE([smltmsdebug],
    [AS_HELP_STRING([--enable-smltmsdebug], [Debug distortion code *SMALLTIMES*])])

# --enable-smoketest: a smoketest
AC_ARG_ENABLE([smoketest],
    [AS_HELP_STRING([--enable-smoketest], [Enable smoketest compile])])

# --enable-experimental: define EXPERIMENTAL_CODE for the code
AC_ARG_ENABLE([experimental],
    [AS_HELP_STRING([--enable-experimental], [Enable some experimental code])])

# --enable-expdevices: Enable the compilation of experimental devices
AC_ARG_ENABLE([expdevices],
    [AS_HELP_STRING([--enable-expdevices], [Enable experimental devices (they do not compile)])])

# --enable-ndev: define NDEV in the code. An interface for external device i.e. numerical device
AC_ARG_ENABLE([ndev],
    [AS_HELP_STRING([--enable-ndev], [Enable NDEV interface, (experimental)])])

# --enable-cmathtests: run the ancient tests in src/math/cmaths
AC_ARG_ENABLE([cmathtests],
    [AS_HELP_STRING([--enable-cmathtests], [Enable ancient tests in src/math/cmaths])])

# --enable-help: try to force --ansi option to the compiler
AC_ARG_ENABLE([help],
    [AS_HELP_STRING([--enable-help], [Force building nghelp (deprecated)])])

# readline and editline cannot both be enabled
if test "x$with_editline" = xyes; then
    if test "x$with_readline" = xyes; then
        AC_MSG_ERROR([Readline and editline cannot both be enabled])
    fi
fi

# Add KLU solver to ngspice
if test "x$enable_klu" = xyes || test "x$enable_klu" = x ; then
    AC_DEFINE(KLU, [], [Define if we want KLU linear systems solver])
    AC_MSG_RESULT([KLU solver enabled])
else
    AC_MSG_RESULT([KLU solver disabled!])
fi
AM_CONDITIONAL([KLU_WANTED], [test "x$enable_klu" = xyes ||  test "x$enable_klu" = x])


# Enable maintainer commands only if requested
AM_MAINTAINER_MODE([enable])


# Compiler checks
# ---------------

# Work on compiler options according to system:
# Set default CFLAGS - only use -Wall if we have gcc

# the above AC_PROG_CC may set CFLAGS to "-O2 -g"
if test "x$ext_CFLAGS" != xyes; then

    if test "x$enable_debug" = xyes; then
        AC_DEFINE([NGDEBUG], [1], [Compile with debug info])
        AC_MSG_WARN([Compile with debugging option -g!])
        if test "x$GCC" = xyes; then
            CFLAGS="-g -O0"
        else
            CFLAGS="-g"
        fi
    else
        AC_MSG_RESULT([Debugging option -g removed])
        if test "x$GCC" = xyes; then
            CFLAGS="-O2 -s"
        else
            CFLAGS="-O2"
        fi
    fi

    if test "x$GCC" = xyes; then
        CFLAGS="$CFLAGS -Wall -Wextra -Wmissing-prototypes -Wstrict-prototypes -Wnested-externs -Wold-style-definition -Wredundant-decls -Wconversion -Wno-unused-but-set-variable"
    fi
else
    AC_MSG_RESULT([Use external CFLAGS])
fi

# the profiling option
if test "x$enable_gprof" = xyes; then
    # Probably other compilers support -pg or something similar;
    # feel free to extend this to include them.
    if test "x$GCC" = xyes; then
        if test "x$enable_shared" = xyes ; then
            AC_MSG_ERROR([Can't have --enable-gprof without --disable-shared (we recommend also using --enable-all-static).])
        fi
        if test "x$enable_static" != xyes ; then
            AC_MSG_WARN([We recommend --enable-static with --enable-gprof.])
        fi
        AC_MSG_NOTICE([Enabling gprof profiling data (to gmon.out).])
        CFLAGS="$CFLAGS -pg"
        LDFLAGS="$LDFLAGS -pg"
    else
        AC_MSG_ERROR([We only support --enable-gprof with GCC right now.])
    fi
fi

# Checks for ANSI-C header files.

AC_CHECK_HEADERS([strings.h])

if test "x$enable_ansi" = xyes; then
    if test "x$ac_cv_prog_cc_stdc" != xyes ; then
        AC_MSG_WARN([Failed to find Ansi flag!])
    fi
fi

if test "x$enable_smoketest" = xyes; then
# CFLAGS="$CFLAGS -Werror"
    CFLAGS="$CFLAGS -pedantic -W -Wmissing-prototypes"
    CFLAGS="$CFLAGS -Wstrict-prototypes -Wtraditional"
    CFLAGS="$CFLAGS -Wconversion -Wshadow -Wpointer-arith"
    CFLAGS="$CFLAGS -Wcast-qual -Wcast-align -Wwrite-strings"
    CFLAGS="$CFLAGS -Waggregate-return -fshort-enums -fno-common"
    CFLAGS="$CFLAGS -Wnested-externs -Dinline= -g -O4"
fi


# Check system we're on , and tune accordingly
AC_CANONICAL_HOST

# Expand the prefix variable
if test "x$prefix" = xNONE ; then
#  with the MS WINDOWS executable we suggest C:/Spice/bin as *.exe-path
    if test "x$with_wingui" = xyes; then
        dprefix="C:/Spice"
        prefix=$dprefix
    else
        dprefix=$ac_default_prefix
    fi
else
    dprefix=$prefix
fi

####
### check for operating system at compile time
AM_CONDITIONAL([DLIBS_FULLY_RESOLVED], false)
case $host_os in
	*mingw* | *msys* )
		AC_DEFINE([OS_COMPILED], [1], [MINGW for MS Windows])
		AM_CONDITIONAL([DLIBS_FULLY_RESOLVED], true)
		;;
	*cygwin* )
		AC_DEFINE([OS_COMPILED], [2], [Cygwin for MS Windows])
		AM_CONDITIONAL([DLIBS_FULLY_RESOLVED], true)
		;;
	*freebsd* )
		AC_DEFINE([OS_COMPILED], [3], [FreeBSD])
		;;
	*openbsd* )
		AC_DEFINE([OS_COMPILED], [4], [OpenBSD])
		;;
	*solaris* )
		AC_DEFINE([OS_COMPILED], [5], [Solaris])
		;;
	*linux* )
		AC_DEFINE([OS_COMPILED], [6], [Linux])
		;;
	*darwin* )
		AC_DEFINE([OS_COMPILED], [7], [macOS])
		;;
	* )
		AC_DEFINE([OS_COMPILED], [0], [Other Operating System])
		;;
esac

##########################################################################
#
# ngspice as shared library (ngspice.so or ngspice.dll)
#
##########################################################################

if test "x$with_ngshared" != x  &&  test "x$with_ngshared" != xno ; then
    has_shared_module=true
    AC_DEFINE([SHARED_MODULE], [1], [shared ngspice module])
    case $host_os in
        *mingw* | *msys* )
            has_shwin=true
            has_no_help=true
            ;;
        *cygwin* )
            has_shcyg=true
            AC_CHECK_LIB([pthread], [pthread_create])
            ;;
        *)
            AC_CHECK_LIB([pthread], [pthread_create])
            ;;
    esac
    if test "x$enable_debug" = xno; then
        case $host_os in
        *solaris* )
            if test "x$GCC" = xyes; then
                CFLAGS="$CFLAGS -fvisibility=hidden"
            else
                CFLAGS="$CFLAGS -xldscope=hidden"
            fi
            ;;
        *mingw* | *msys* | *cygwin* )
            ;;
        *)
            CFLAGS="$CFLAGS -fvisibility=hidden"
            ;;
        esac
    fi

    with_x=no
    with_windows=no

    AC_SUBST([STATIC], [-shared])

    TCL_PACKAGE_PATH=""
    TCL_LIB_SPEC=""


##########################################################################
#
# tcl libraries test
#
##########################################################################

#
# The tclSpice options
#
elif test "x$with_tcl" != x  &&  test "x$with_tcl" != xno ; then
    has_tcl_module=true
    AC_DEFINE([TCL_MODULE], [1], [Tcl Module])
    case $host_os in
        *mingw* | *msys* )
            has_tclwin=true
            has_no_help=true
            AC_DEFINE([HAS_TCLWIN], [1], [Tcl Windows])
            ;;
        *cygwin* )
            has_tclcyg=true
            ;;
        *)
            ;;
    esac

    with_x=no

    AC_MSG_CHECKING([for tclConfig.sh])
    tcl_config_sh=""
    if test "x$with_tcl" != xyes ; then
        for dir in \
            $with_tcl
        do
            if test -r "$dir/tclConfig.sh" ; then
                tcl_config_sh="$dir/tclConfig.sh"
                break
            elif test -r "$dir/lib/tclConfig.sh" ; then
                tcl_config_sh="$dir/lib/tclConfig.sh"
                break
            elif test -r "$dir/unix/tclConfig.sh" ; then
                tcl_config_sh="$dir/unix/tclConfig.sh"
                break
            fi
        done
    else
        for dir in \
            $prefix \
            $exec_prefix
        do
            if test -r "$dir/tclConfig.sh" ; then
                tcl_config_sh="$dir/tclConfig.sh"
                break
            elif test -r "$dir/lib/tclConfig.sh" ; then
                tcl_config_sh="$dir/lib/tclConfig.sh"
                break
            elif test -r "$dir/unix/tclConfig.sh" ; then
                tcl_config_sh="$dir/unix/tclConfig.sh"
                break
            fi
        done


       if test "x$tcl_config_sh" = x ; then
           for dir in \
               `ls -dr /usr/local/tcltk/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/local/tcl/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/local/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/share/tcltk/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/share/tcl/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/share/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/lib/tcl/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               `ls -dr /usr/lib/tcl[[7-9]].[[0-9]]* 2>/dev/null` \
               /usr/local/tcl \
               /usr/local \
               /usr \
               /mingw
          do
              if test -r "$dir/tclConfig.sh" ; then
                  echo "Automatic research of tclConfig.sh Found one, accepting it and stopping research."
                  tcl_config_sh="$dir/tclConfig.sh"
                  break
              elif test -r "$dir/lib/tclConfig.sh" ; then
                  echo "Automatic research of tclConfig.sh Found one, accepting it and stopping research."
                  tcl_config_sh="$dir/lib/tclConfig.sh"
                  break
              fi
          done
       fi
    fi

    AC_MSG_RESULT([${tcl_config_sh}])

    if test "x$tcl_config_sh" = x ; then
        echo "can't find Tcl configuration script \"tclConfig.sh\""
        find /usr/ -name 'tclConfig.sh' -exec echo "Should you add --with-tcl={} to ./configure arguments?" \; | sed -re "s/\/tclConfig.sh/ /"
        exit 1
    fi

 .  $tcl_config_sh

    CFLAGS="$CFLAGS $TCL_INCLUDE_SPEC"
    CPPFLAGS="$CPPFLAGS $TCL_INCLUDE_SPEC"

    AC_CHECK_HEADERS([tcl.h blt.h], [], [AC_MSG_ERROR([Couldn't find Tcl/BLT headers])])

    if test ! -x "$TCL_EXEC_PREFIX/bin/tclsh$TCL_VERSION" ; then
        AC_MSG_ERROR([Couldn't find $TCL_EXEC_PREFIX/bin/tclsh$TCL_VERSION])
    fi

    AC_MSG_CHECKING([for TCL module BLT])

    rm -f conftest.tcl
    cat > conftest.tcl << EOF
package require BLT;
exit;
EOF

    if ($TCL_EXEC_PREFIX/bin/tclsh$TCL_VERSION conftest.tcl; exit) 2>/dev/null
    then
        AC_MSG_RESULT([Found])
    else
        AC_MSG_ERROR([Couldn't find BLT])
    fi
    rm -f conftest.tcl

    AC_SEARCH_LIBS([Blt_GetVector], [BLT BLT24 BLT25],,
        [AC_MSG_ERROR([Couldnt find BLT library.])])

    AC_CHECK_LIB([pthread], [pthread_create])

    if test -n "$libdir" ; then
        AC_SUBST([libdir])
        echo "libraries in $libdir"
    fi

    if test -z "$libdir" ; then
        for TCL_PACKAGE_PATH_ELEMENT in $TCL_PACKAGE_PATH ; do
            if test -a "$TCL_PACKAGE_PATH_ELEMENT" ; then
                libdir=$TCL_PACKAGE_PATH_ELEMENT
                AC_SUBST([libdir])
                echo "library in $libdir"
                break
            fi
        done
    fi

    AC_SUBST([STATIC], [-shared])

else
    TCL_PACKAGE_PATH=""
    TCL_LIB_SPEC=""
    AC_SUBST([STATIC], [-static])
fi


AM_CONDITIONAL([SHARED_MODULE], [test "x$has_shared_module" = xtrue])
AM_CONDITIONAL([SHWIN], [test "x$has_shwin" = xtrue])
AM_CONDITIONAL([SHCYG], [test "x$has_shcyg" = xtrue])
AM_CONDITIONAL([TCL_MODULE], [test "x$has_tcl_module" = xtrue])
AM_CONDITIONAL([TCLWIN], [test "x$has_tclwin" = xtrue])
AM_CONDITIONAL([TCLCYG], [test "x$has_tclcyg" = xtrue])

AC_SUBST([TCL_PACKAGE_PATH])
AC_SUBST([TCL_LIB_SPEC])
##################################################################
#
#
#End of tcl libraries test
#
#################################################################

# Checks for programs
AM_PROG_CC_C_O

# --with-windows : the user wants to use generate the MS WINDOWS GUI executable
# old command version, deprecated, use --with-wingui
AC_ARG_WITH([windows],
    [AS_HELP_STRING([--with-windows], [MS WINDOWS GUI executable, deprecated])],
    [if test "x$with_windows" = xyes; then
        AC_DEFINE([HAS_WINGUI], [1], [define to specify MS Windows executable with simple GUI])
    fi],
    [with_windows=no])

# --with-wingui : the user wants to use generate the MS WINDOWS GUI executable
AC_MSG_CHECKING([whether windows code with gui is enabled])
AC_ARG_WITH([wingui],
    [AS_HELP_STRING([--with-wingui], [MS WINDOWS GUI executable])],
    [if test "x$with_wingui" = xyes; then
        AC_DEFINE([HAS_WINGUI], [1], [define to specify MS Windows executable with simple GUI])
    fi],
    [if test "x$with_windows" = xyes; then
        with_wingui=yes
    else
        with_wingui=no
    fi])
AC_MSG_RESULT([$with_wingui])
AM_CONDITIONAL([WINGUI], [test "x$with_wingui" = xyes])

case $host_os in
    *mingw* | *msys* )
        has_win32=yes
        if test "x$with_wingui" = xyes; then
            has_winconsole=no
        else
            if test "x$with_ngshared" = xyes; then
                has_winconsole=no
            else
                has_winconsole=yes
            fi
        fi
        ;;
    *cygwin* )
        has_cyg=yes
        ;;
    *)
        has_win32=no
        has_cyg=no
        ;;
esac
AM_CONDITIONAL([WINCONSOLE], [test "x$has_winconsole" = xyes])

if test "x$has_winconsole" = xyes; then
    AC_CHECK_PROGS([WINRES], [windres windres.exe], [no])
    if test "x$WINRES" = xno; then
        AC_MSG_WARN([If you want adding the icon you should install windres])
    fi
fi

if test "x$with_wingui" = xyes; then
    AC_CHECK_PROGS([WINRES], [windres windres.exe], [no])
    if test "x$WINRES" = xno; then
        AC_MSG_WARN([If you want adding the icon you should install windres])
    fi
fi

AM_CONDITIONAL([WINRESOURCE], [test "x$WINRES" = xwindres])

case $with_wingui in
    yes )
        AC_DEFINE([X_DISPLAY_MISSING])
        AC_MSG_RESULT([No X display!])
        has_no_x=true
        if test "x$enable_help" = xyes; then
            has_no_help=false
        else
            has_no_help=true
        fi
        CFLAGS="$CFLAGS -mwindows"
        ;;
    * )

# Check for /proc (virtual process information file system)
AC_CHECK_HEADERS([/proc/meminfo])

# Checks for X11 header files and libraries - X11 support can be disabled
# by passing the '--without-x' option to configure:

# Try to locate the X-Windows include files and libraries
#   will set no_x="yes" or no_x=""
AC_PATH_X

# will set X_CFLAGS, X_LIBS, and might define X_DISPLAY_MISSING
AC_PATH_XTRA

# Checks for typedefs, structures, and compiler characteristics.
AC_HEADER_STDBOOL
AC_TYPE_SIZE_T

# Checks for library functions.
AC_FUNC_CLOSEDIR_VOID
AC_FUNC_SELECT_ARGTYPES
AC_FUNC_VPRINTF

#  Check if the user wants to use the appropriate rpath commands to compile in
#  the shared library path for the X libraries.  This is off by default since
#  that is how it has been historically.  Using --enable-rpath will turn this on

_use_rpath=no
AC_MSG_CHECKING([if hard-coding of the X11 runtime library path is desired])
AC_ARG_ENABLE([rpath],
    [AS_HELP_STRING([--enable-rpath], [Enable hard-coding the X11 runtime library path])],
    [   if test "x$enable_rpath" = xno ; then
            AC_MSG_RESULT([no])
            _use_rpath=no
        else
            AC_MSG_RESULT([yes])
            _use_rpath=yes
        fi
    ],
    [   AC_MSG_RESULT([no])
        _use_rpath=no
    ]
)


if test "x$_use_rpath" = xyes ; then
    # Try to figure out if we need -Rpath for finding X11 libs
    # at runtime.  Why autoconf doesn't already do this, I don't
    # know...
    xlib_path=""
    for p in $X_LDFLAGS ; do
        case $p in
            -L*)
                xlib_path="$xlib_path $p"
                ;;
        esac
    done

    _save_LIBS=$LIBS
    LIBS="$LIBS $X_LDFLAGS"
    rpath=""
    for fl in "-Wl,-rpath " "-Wl,--rpath " "-rpath " "--rpath " "-Wl,-R" "-R" "-R " ; do
        xlib_rpath=`echo $xlib_path | sed "s/-L/$fl/g"`
        LIBS="$_save_LIBS $X_LIBS $xlib_rpath"
        AC_MSG_CHECKING([if the compiler accepts ${fl}path for runtime libraries])
        AC_LINK_IFELSE([AC_LANG_PROGRAM()],
            [AC_MSG_RESULT([yes])
            rpath=$fl],
            [AC_MSG_RESULT([no])])
        test -n "$rpath" && break
    done
    if test -n "$rpath"; then
        X_LDFLAGS="$X_LDFLAGS $xlib_rpath"
    fi
    LIBS=$_save_LIBS
fi

# Checks for X libraries - if X11 wasn't found then don't make following
# tests and compile without X11 support - otherwise, check if the following
# libraries are present (error if they are not)
# XShmAttach is a struct in CYGWIN, not a function
# Library order is
#            -lXaw -lXmu -lXt -lXext -lX11 (-lXft -lfontconfig -lXrender -lfreetype)
# Xft is optional, allows text rotation in plots

if test "x$no_x" != xyes ; then
    X_CFLAGS="$X_CFLAGS -I/usr/include/freetype2"
    AC_CHECK_LIB([Xaw], [main], [X_LIBS="$X_LIBS -lXaw"],
        [AC_MSG_ERROR([Couldn't find Xaw library])], [$X_LIBS $X_EXTRA_LIBS])
    AC_CHECK_LIB([Xmu], [main], [X_LIBS="$X_LIBS -lXmu"],
        [AC_MSG_ERROR([Couldn't find Xmu library])], [$X_LIBS $X_EXTRA_LIBS])
    X_LIBS="$X_LIBS -lXt"
    AC_CHECK_LIB([Xext], [XShmAttach], [X_LIBS="$X_LIBS -lXext"],
        [AC_MSG_ERROR([Couldn't find Xext library])], [$X_LIBS $X_EXTRA_LIBS])
    X_LIBS="$X_LIBS -lX11"
	AC_CHECK_LIB([Xft], [main],
        [AC_DEFINE([HAVE_LIBXFT], [1], [Have xft routines in libxft])]
        X_LIBS="$X_LIBS -lXft -lfontconfig -lXrender -lfreetype"
        has_xft=yes,
        [has_xft=no], [$X_LIBS $X_EXTRA_LIBS])

    if test "x$has_xft" = xyes ; then
        AC_CHECK_LIB([fontconfig], [main], [],
            [AC_MSG_ERROR([Couldn't find fontconfig library])], [$X_LIBS $X_EXTRA_LIBS])
#        AC_CHECK_LIB([Xrender], [main], [],
#            [AC_MSG_ERROR([Couldn't find Xrender library])], [$X_LIBS $X_EXTRA_LIBS])
        AC_CHECK_LIB([freetype], [main], [],
            [AC_MSG_ERROR([Couldn't find freetype library])], [$X_LIBS $X_EXTRA_LIBS])
    fi

    has_no_x=false
else
    AC_DEFINE([X_DISPLAY_MISSING])
    AC_MSG_RESULT([No X display!])
    has_no_x=true
fi

if test "x$enable_help" = xyes  &&  test "x$no_x" != xyes ; then
    has_no_help=false
else
    has_no_help=true
fi ;;

esac
# end of case --with-windows

AM_CONDITIONAL([NO_X], [test "x$has_no_x" = xtrue])
AM_CONDITIONAL([NO_HELP], [test "x$has_no_help" = xtrue])

# Additional libs of hicum group
AC_CHECK_LIB(stdc++, main, XTRALIBS="$XTRALIBS -lstdc++",,)
AC_SUBST(XTRALIBS, $XTRALIBS)

LIBS="$LIBS $XTRALIBS"

# enabling making of the old and outdated applications
# ngsconvert ngproc2mod ngmultidec ngmakeidx nghelp
if test "x$enable_oldapps" = xyes ; then
    AC_MSG_RESULT([ngnutmeg ngsconvert ngproc2mod ngmultidec ngmakeidx nghelp are made.])
else
    AC_MSG_RESULT([ngnutmeg ngsconvert ngproc2mod ngmultidec ngmakeidx nghelp are not made.])
    AC_MSG_RESULT([No internal help available.])
    AC_DEFINE([NOINTHELP], [1], [Internal (old) help not available])
fi
AM_CONDITIONAL([OLDAPPS], [test "x$enable_oldapps" = xyes])


# Check for a few typdefs:
AC_TYPE_PID_T

# sighandler_t is the type of the signal handler on GNU variants,
# sig_t is the type of a signal handler on 4.4BSD's,
# other systems use __sighandler_t.
AC_CHECK_TYPES([sighandler_t, sig_t, __sighandler_t], [], [],
    [#include <sys/types.h>
     #include <signal.h>])

# Check for a few libraries and headers:
AC_HEADER_DIRENT
AC_CHECK_HEADERS([unistd.h ctype.h pwd.h fcntl.h sys/ioctl.h stropts.h])
AC_HEADER_SYS_WAIT
AC_HEADER_STAT

AC_CHECK_HEADERS([arpa/inet.h netdb.h netinet/in.h stddef.h sys/file.h sys/param.h sys/socket.h sys/time.h sys/timeb.h sys/io.h])


# Check time and resources headers and functions:
AC_STRUCT_TM
AC_STRUCT_TIMEZONE
AC_CHECK_FUNCS([time localtime])

AC_CHECK_FUNCS([queryperformancecounter clock_gettime gettimeofday ftime])
# Do not use times or getrusage function for CPU time measurement under OpenMP
if test "x$enable_openmp" = xno; then
    AC_CHECK_FUNCS([times getrusage])
fi
AC_CHECK_FUNCS([utimes])
AC_CHECK_FUNCS([getrlimit ulimit], [break])

AC_CHECK_FUNCS([endpwent gethostbyname memset select socket strdup strerror strncasecmp strstr strtol])

# Look for termios first (posix)
AC_CHECK_HEADERS([termios.h termio.h sgtty.h], [break])
AC_CHECK_FUNCS([isatty tcgetattr tcsetattr])

# Check for a few functions:
AC_FUNC_FORK([])
AC_CHECK_FUNCS([access qsort dup2 popen tsearch tdestroy])
AC_CHECK_FUNCS([strchr index], [break])
AC_CHECK_FUNCS([strrchr rindex], [break])
AC_CHECK_FUNCS([getcwd getwd], [break])


AC_MSG_RESULT([Checking mathematical features of the system:])
# Look for math library:
AC_CHECK_LIB([m], [sqrt])
AC_CHECK_HEADERS([float.h limits.h values.h ieeefp.h])
if test "x$with_fftw3" != xno; then
    AC_CHECK_HEADERS([fftw3.h])
    AC_CHECK_LIB([fftw3], [fftw_plan_dft_1d],
        [AC_DEFINE([HAVE_LIBFFTW3], [], [Have fft routines in libfftw3])
         LIBS="$LIBS -lfftw3"])
fi

AC_CHECK_HEADERS([sndfile.h])
AC_CHECK_LIB([sndfile], [sf_command],
        [AC_DEFINE([HAVE_LIBSNDFILE], [], [Have libsndfile])
         LIBS="$LIBS -lsndfile"])

AC_CHECK_HEADERS([samplerate.h])
AC_CHECK_LIB([samplerate], [src_process],
        [AC_DEFINE([HAVE_LIBSAMPLERATE], [], [Have libsamplerate])
         LIBS="$LIBS -lsamplerate"])


# Check for a few mathematical functions:
AC_CHECK_FUNCS([erfc logb scalb scalbn asinh acosh atanh finite])
# According POSIX we should look for macros first
AC_CHECK_DECLS([isinf], [], [], [[#include <math.h>]])
AC_CHECK_DECLS([isnan], [], [], [[#include <math.h>]])
# But may be we have still functions
if test "x$ac_cv_have_decl_isinf" != xyes; then
    AC_CHECK_FUNC([isinf])
fi
if test "x$ac_cv_have_decl_isnan" != xyes; then
    AC_CHECK_FUNC([isnan])
fi

# If user enables garbage collection, look for garbage collector
if test "x$TCL_PACKAGE_PATH" = x; then
    if test "x$enable_gc" = xyes; then
        AC_MSG_RESULT([Checking for the presence of the Garbage Collector:])
        AC_CHECK_LIB([gc], [GC_malloc],
            [AC_DEFINE([HAVE_LIBGC], [], [Define if we want garbage collection enabled])
             LIBS="$LIBS -lgc"])
    fi
fi
# check, if we have sigsetjmp and siglongjmp.
# A trivial AC_CHECK_FUNCS(sigsetjmp) won't do because sigsetjmp() might be a
# macro declared in <setjmp.h>. (joze)
AC_MSG_CHECKING([for sigsetjmp])
AC_LINK_IFELSE(
     [AC_LANG_PROGRAM([[#include <setjmp.h>]],
                      [[jmp_buf env; sigsetjmp(env, 1);]])],
     [AC_MSG_RESULT([yes])
        AC_DEFINE([HAVE_SIGSETJMP], [], [Define if we have sigsetjmp().])],
     [AC_MSG_RESULT([no])])

# Check for the snprintf function:
AC_CHECK_FUNCS([snprintf])

# Check for the dirname function:
AC_CHECK_FUNCS([dirname], [],
    [AC_CHECK_LIB([gen], [dirname],
        [AC_DEFINE([HAVE_DIRNAME], [1], [Have dirname in libgen])
         LIBS="$LIBS -lgen"])])

AC_CHECK_HEADERS([getopt.h])
AC_CHECK_FUNC([getopt_long], [getopt_long=true])
if test "x$getopt_long" = xtrue; then
    AC_DEFINE([HAVE_GETOPT_LONG], [1], [Have fcn getopt_long()])
fi

AM_CONDITIONAL([RELPATH], [test "x$enable_relpath" = xyes])
if test "x$enable_relpath" = xyes; then
    AC_DEFINE_UNQUOTED([NGSPICEBINDIR], ["`echo ../bin`"], [Define the directory for executables])
    AC_DEFINE_UNQUOTED([NGSPICEDATADIR], ["`echo ../share/ngspice`"], [Define the directory for architecture independent data files])
    AC_DEFINE_UNQUOTED([NGSPICELIBDIR], ["`echo ../lib/ngspice`"], [Define the directory for architecture-dependent libraries])
    AC_DEFINE([HAS_RELPATH], [1], [rel. path of libraries and scripts])
else
AC_DEFINE_UNQUOTED([NGSPICEBINDIR], ["`echo $dprefix/bin`"], [Define the directory for executables])
AC_DEFINE_UNQUOTED([NGSPICEDATADIR], ["`echo $dprefix/share/ngspice`"], [Define the directory for architecture independent data files])
AC_DEFINE_UNQUOTED([NGSPICELIBDIR], ["`echo $dprefix/lib/ngspice`"], [Define the directory for architecture-dependent libraries])
fi

# Create timestamp, may be overruled by setting env var SOURCE_DATE_EPOCH
case $host_os in
    *freebsd* )
        DATE_FMT="%Y-%m-%d"
        SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(date +%s)}"
        BUILD_DATE=$(date -u -d "@$SOURCE_DATE_EPOCH" "+$DATE_FMT" 2>/dev/null || date -u -r "$SOURCE_DATE_EPOCH" "+$DATE_FMT" 2>/dev/null || date -u "+$DATE_FMT")
        ;;
    *openbsd* )
        DATE_FMT="%Y-%m-%d"
        SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(date +%s)}"
        BUILD_DATE=$(date -u -d "@$SOURCE_DATE_EPOCH" "+$DATE_FMT" 2>/dev/null || date -u -r "$SOURCE_DATE_EPOCH" "+$DATE_FMT" 2>/dev/null || date -u "+$DATE_FMT")
        ;;
    * )
        BUILD_DATE="$(date --utc --date="@${SOURCE_DATE_EPOCH:-$(date +%s)}")"
        ;;
esac

AC_DEFINE_UNQUOTED([NGSPICEBUILDDATE], ["$BUILD_DATE"], [Define the build date])

if test "x$with_wingui" = xyes; then
    AC_MSG_RESULT([WINDOWS GUI code enabled])
    AC_CHECK_FUNCS([memmove])
fi

# Recapitulate settings:
AC_MSG_RESULT([Settings which were chosen:])

if test "x$enable_nobypass" = xyes; then
    AC_DEFINE([NOBYPASS], [], [Define if we want NOBYPASS])
    AC_MSG_RESULT([NOBYPASS option enabled])
fi
if test "x$enable_capbypass" = xyes; then
    AC_DEFINE([CAPBYPASS], [], [Define if we want to bypass cbd/cbs calculation for non varying vbs/vbd])
    AC_MSG_RESULT([CAPBYPASS option enabled])
fi
if test "x$enable_nodelimiting" = xyes; then
    AC_DEFINE([NODELIMITING], [], [Experimental code never implemented to damp Newton iterations])
    AC_MSG_RESULT([NODELIMITING option enabled])
fi
if test "x$enable_predictor" = xyes; then
    AC_DEFINE([PREDICTOR], [], [Define if we want predictor algorithm])
    AC_MSG_RESULT([PREDICTOR algorithm enabled])
fi
if test "x$enable_newpred" = xyes; then
    AC_DEFINE([NEWPRED], [], [Define if you want to discover :)])
    AC_MSG_RESULT([NEWPRED enabled])
fi
if test "x$enable_experimental" = xyes; then
    AC_DEFINE([EXPERIMENTAL_CODE], [], [Define if we want some experimental code])
    AC_MSG_RESULT([EXPERIMENTAL_CODE enabled])
fi
if test "x$enable_cpdebug" = xyes; then
    AC_DEFINE([CPDEBUG], [], [Define if you want to debug ngspice shell])
    AC_MSG_RESULT([WARNING: Shell debug is enabled])
fi
if test "x$enable_ftedebug" = xyes; then
    AC_DEFINE([FTEDEBUG], [], [Define if you want to debug frontend])
    AC_MSG_RESULT([WARNING: Frontend debug is enabled])
fi
if test "x$enable_sensdebug" = xyes; then
    AC_DEFINE([SENSDEBUG], [], [Define if we want debug sensitivity analysis])
    AC_MSG_RESULT([WARNING: Sensitivity code debug *SENSDEBUG* is enabled])
fi
if test "x$enable_asdebug" = xyes; then
    AC_DEFINE([ASDEBUG], [], [Define if we want debug sensitivity analysis])
    AC_MSG_RESULT([WARNING: Sensitivity code debug *ASDEBUG* is enabled])
fi
if test "x$enable_stepdebug" = xyes; then
    AC_DEFINE([STEPDEBUG], [], [Define if we want stepdebug])
    AC_MSG_RESULT([WARNING: STEPDEBUG debug is enabled])
fi
if test "x$enable_pzdebug" = xyes; then
    AC_DEFINE([PZDEBUG], [], [Define if you want to debug pole-zero analysis])
    AC_MSG_RESULT([WARNING: Pole/Zero analysis debug is enabled])
fi
if test "x$enable_pss" = xyes; then
    AC_DEFINE([WITH_PSS], [], [Define if you want PSS analysis])
    AC_MSG_RESULT([WARNING: PSS analysis enabled])
fi
if test "x$enable_blktmsdebug" = xyes; then
    AC_DEFINE([D_DBG_BLOCKTIMES], [], [Define if we want debug distortion analysis (BLOCKTIMES)])
    AC_MSG_RESULT([WARNING: Distortion analysis debug *D_DBG_BLOCKTIMES* is enabled])
fi
if test "x$enable_smltmsdebug" = xyes; then
    AC_DEFINE([D_DBG_SMALLTIMES], [], [Define if we want debug distortion analysis (SMALLTIMES)])
    AC_MSG_RESULT([WARNING: Distortion analysis debug *D_DBG_SMALLTIMES* is enabled])
fi
if test "x$enable_utf8" = xno; then
    AC_DEFINE([EXT_ASC], [], [Define if you want to disable UNICODE support])
    AC_MSG_RESULT([WARNING: UNICOPDE support is disabled, extended ascii is enabled instead])
fi

AC_PROG_YACC
AC_PATH_PROG([BISON], [bison])
AX_PROG_BISON_VERSION([2.7], [],
    [AC_DEFINE([OLD_BISON], [], [Bison is older than 2.7]),
     AC_MSG_WARN([Bison is older than 2.7])])
AC_PROG_LEX(noyywrap)

AM_CONDITIONAL([CMATHTESTS], [test "x$enable_cmathtests" = xyes])

#################  XSPICE ##################################################
# Add new code models to the build by pointing to them here.

if test "x$enable_xspice" = xno; then
    AC_MSG_RESULT([XSPICE features disabled])
    XSPICEINIT="*"
    if test "x$enable_osdi" = xyes || test "x$enable_osdi" = x ; then\
        case $host_os in
            *mingw* | *msys* | *cygwin* | *solaris* )
                XSPICEDLLIBS=""
                ;;
            * )
                XSPICEDLLIBS="-ldl"
                ;;
        esac
    fi
else
    VIS_CFLAGS=""
    AC_MSG_RESULT([XSPICE features included])
    AC_DEFINE([XSPICE], [1], [The XSPICE enhancements])
    case $host_os in
        *mingw* | *msys* )
            AC_DEFINE([IPC_DEBUG_VIA_STDIO], [1], [Client-Server only via stdio.])
            XSPICEDLLIBS=""
            ;;
        *cygwin* )
            AC_DEFINE([IPC_UNIX_SOCKETS], [1], [Client-Server via socket.])
            XSPICEDLLIBS=""
            ;;
        *freebsd* )
            AC_DEFINE([IPC_UNIX_SOCKETS], [1], [Client-Server via socket.])
            XSPICEDLLIBS="-ldl"
            ;;
        *openbsd* )
            AC_DEFINE([IPC_UNIX_SOCKETS], [1], [Client-Server via socket.])
            XSPICEDLLIBS="-ldl"
            ;;
        *solaris* )
            AC_DEFINE([IPC_UNIX_SOCKETS], [1], [Client-Server via socket.])
            XSPICEDLLIBS=""
            if test "x$with_ngshared" != xyes ; then
                if test "x$enable_debug" = xno; then
                    if test "x$GCC" = xyes; then
                        VIS_CFLAGS="-fvisibility=hidden"
                    else
                        VIS_CFLAGS="-xldscope=hidden"
                    fi
                fi
            fi
            ;;
        * )
            AC_DEFINE([IPC_UNIX_SOCKETS], [1], [Client-Server via socket.])
            XSPICEDLLIBS="-ldl"
            if test "x$with_ngshared" != xyes ; then
                if test "x$enable_debug" = xno; then
                    VIS_CFLAGS="-fvisibility=hidden"
                fi
            fi
            ;;
    esac
    XSPICEINIT=""
    AC_CHECK_FUNCS([modf])
    AC_CHECK_HEADERS([libintl.h malloc.h])
    AC_SUBST([VIS_CFLAGS])
fi

AC_SUBST([XSPICEINIT])
AC_SUBST([XSPICEDLLIBS])

AM_CONDITIONAL([XSPICE_WANTED], [test "x$enable_xspice" = xyes || test "x$enable_xspice" = x])

AM_CONDITIONAL([SHORT_CHECK_WANTED], [test "x$enable_shortcheck" = xyes])


if test "x$enable_osdi" = xno; then
    AC_MSG_RESULT([OSDI interface disabled])
else
    AC_DEFUN([AX_CHECK_COMPILE_FLAG],
    [AC_PREREQ([2.70])dnl for _AC_LANG_PREFIX and AS_VAR_IF
    AS_VAR_PUSHDEF([CACHEVAR],[ax_cv_check_[]_AC_LANG_ABBREV[]flags_$4_$1])dnl
    AC_CACHE_CHECK([whether _AC_LANG compiler accepts $1], CACHEVAR, [
      ax_check_save_flags=$[]_AC_LANG_PREFIX[]FLAGS
      _AC_LANG_PREFIX[]FLAGS="$[]_AC_LANG_PREFIX[]FLAGS $4 $1"
      AC_COMPILE_IFELSE([m4_default([$5],[AC_LANG_PROGRAM()])],
        [AS_VAR_SET(CACHEVAR,[yes])],
        [AS_VAR_SET(CACHEVAR,[no])])
      _AC_LANG_PREFIX[]FLAGS=$ax_check_save_flags])
    AS_VAR_IF(CACHEVAR,yes,
      [m4_default([$2], :)],
      [m4_default([$3], :)])
    AS_VAR_POPDEF([CACHEVAR])dnl
    ])dnl AX_CHECK_COMPILE_FLAGS

    AX_CHECK_COMPILE_FLAG([-std=gnu11], [
      CFLAGS="$CFLAGS -std=gnu11"
      LDLAGS="$LDLAGS -std=gnu11"
    ], [
      echo "C compiler cannot compile C11 code"
      exit -1
    ])
    AC_MSG_RESULT([OSDI features included])
    AC_DEFINE([OSDI], [1], [The OSDI enhancements])
fi

AM_CONDITIONAL([OSDI_WANTED], [test "x$enable_osdi" != xno])

# Add CIDER enhancements to ngspice.
if test "x$enable_cider" = xyes; then
    AC_MSG_RESULT([CIDER features enabled])
    AC_DEFINE([CIDER], [1], [The CIDER enhancements])
fi

# Add S parameter analysis to ngspice.
if test "x$enable_sp" = xno; then
    AC_MSG_RESULT([S parameter analysis disabled])
    has_sp=false
else
    AC_MSG_RESULT([S parameter analysis enabled])
    AC_DEFINE([RFSPICE], [1], [S parameter analysis])
    has_sp=true
fi

AM_CONDITIONAL([SP_WANTED], [test "x$has_sp" = xtrue])


AM_CONDITIONAL([CIDER_WANTED], [test "x$enable_cider" = xyes])
AM_CONDITIONAL([NUMDEV_WANTED], [test "x$enable_cider" = xyes])
AM_CONDITIONAL([PSS_WANTED], [test "x$enable_pss" = xyes])
AM_CONDITIONAL([SENSE2_WANTED], [test "x$enable_sense2" = xyes])


# NDEV option
if test "x$enable_ndev" = xyes; then
    AC_MSG_RESULT([NDEV features enabled])
    AC_DEFINE([NDEV], [], [The NDEV interface])
fi
AM_CONDITIONAL([NDEV_WANTED], [test "x$enable_ndev" = xyes])

if test "x$enable_expdevices" = xyes; then
    AC_DEFINE([EXP_DEV], [], [Define if we want to enable experimental devices])
    AC_MSG_RESULT([WARNING: Experimental devices enabled])
fi

#  ----  Option to include GNU readline support in ngspice CLI  ----
#  ----  Default: enabled.                                     ----
#  ----  Hope to see in the future readline replacement.        ----

if test "x$with_wingui" = xyes || test "x$with_ngshared" = xyes; then
    AC_MSG_RESULT([GNU readline disabled.])
    AC_MSG_RESULT([BSD editline disabled.])
else
    if test "x$with_readline" = xno ; then
        AC_MSG_RESULT([GNU readline disabled.])
    else
        if test "x$with_readline" = x || test "x$with_readline" = xyes ; then
            if test "x$with_tcl" = x  ||  test "x$with_tcl" = xno ; then
                AC_MSG_RESULT([Checking for readline:])
                AC_CHECK_HEADERS([readline/readline.h readline/history.h],
                    [AC_DEFINE([HAVE_GNUREADLINE], [], [Define if we have GNU readline])],
                    [AC_MSG_ERROR([Couldn't find GNU readline headers.])])
                AC_SEARCH_LIBS([tputs], [tinfo termcap ncurses],
                    [AC_DEFINE([HAVE_TERMCAP], [], [Define if we have ncurses/terminfo or termcap])],
                    [AC_MSG_ERROR([Found neither ncurses/terminfo or termcap])])
                AC_CHECK_LIB([readline], [readline],
                    [LIBS="$LIBS -lreadline"],
                    [AC_MSG_ERROR([Couldn't find readline libraries.])])
            fi
        else
    # Especially defined for macOS (Big Sur), with readline installed from Brew
            for dir in \
                $with_readline
                do
                    if test "x$with_tcl" = x  ||  test "x$with_tcl" = xno ; then
		       if test -f $dir/include/readline/readline.h && test -f $dir/include/readline/history.h ; then

                            AC_DEFINE([HAVE_GNUREADLINE], [], [Define if we have GNU readline])
			    AC_SEARCH_LIBS([tputs], [tinfo termcap ncurses],
			        [AC_DEFINE([HAVE_TERMCAP], [], [Define if we have ncurses/terminfo or termcap])],
				[AC_MSG_ERROR([Found neither ncurses/terminfo or termcap])])
			    AC_CHECK_LIB([readline], [readline],
				[LIBS="$LIBS -lreadline"],
				[AC_MSG_ERROR([Couldn't find readline libraries.])])
			fi
                    fi
                done
        fi
    fi

    #  ----  Option to include BSD editline support in ngspice CLI  ----
    #  ----  Default: disabled.                                     ----

    if test "x$with_editline" != xyes; then
        AC_MSG_RESULT([BSD editline disabled.])
    else
        AC_MSG_RESULT([Checking for editline:])
        AC_CHECK_HEADERS([editline/readline.h],
            [AC_DEFINE([HAVE_BSDEDITLINE], [1], [Define to enable BSD editline])],
            [AC_MSG_ERROR([Couldn't find BSD editline headers.])])
        AC_SEARCH_LIBS([tputs], [tinfo termcap ncurses],
            [AC_DEFINE([HAVE_TERMCAP], [], [Define if we have ncurses/terminfo or termcap])],
            [AC_MSG_ERROR([Found neither ncurses/terminfo or termcap])])
        AC_CHECK_LIB([edit], [readline],
            [LIBS="$LIBS -ledit"],
            [AC_MSG_ERROR([Couldn't find editline libraries.])],
            [-lncurses])
    fi
fi

# Use AC_CHECK_HEADERS so the HAVE_*_H symbol gets defined
AC_CHECK_HEADERS([ncurses/termcap.h termcap.h term.h])
AC_CHECK_HEADERS([sys/sysctl.h])

# Add OpenMP to ngspice.
: ${enable_openmp:=yes}
m4_ifdef([AC_OPENMP], [AC_OPENMP])

if test "x$enable_openmp" = xyes || test "x$enable_openmp" = x ; then
    AC_DEFINE([USE_OMP], [1], [OpenMP parallel processing])
    CFLAGS="$CFLAGS $OPENMP_CFLAGS"
    AC_MSG_RESULT([OpenMP feature enabled])
else
    AC_MSG_RESULT([OpenMP feature disabled])
fi

# =========================================================================
# 3-Layer Orthogonal Build Configuration (opt/universal)
#   Layer 1: Core Microarchitecture (ARCH_*) & Accelerators (ACCEL_*)
#   Layer 2: Platform Topology Descriptor (PLAT_*) + optional libhwloc
#   Layer 3: 24 Platform-Agnostic Feature Flags (NGSPICE_OPT_*)
# =========================================================================

ng_have_klu=no
if test "x$enable_klu" = xyes || test "x$enable_klu" = x ; then
    ng_have_klu=yes
fi
ng_have_omp=no
if test "x$enable_openmp" = xyes || test "x$enable_openmp" = x ; then
    ng_have_omp=yes
fi
ng_have_xspice=no
if test "x$enable_xspice" != xno ; then
    ng_have_xspice=yes
fi

ng_is_darwin=no
ng_is_linux=no
ng_is_win32=no
ng_is_posix=yes
case "$host_os" in
    darwin*)
        ng_is_darwin=yes
        ;;
    linux*)
        ng_is_linux=yes
        ;;
    mingw*|cygwin*|msys*)
        ng_is_win32=yes
        ng_is_posix=no
        ;;
esac

# Resolve real compiler target CPU (under MSYS2 on Windows ARM64, msys-2.0.dll
# runs under Prism x86_64 emulation so uname -m / host_cpu reports x86_64 even
# when CC targets aarch64-w64-windows-gnu).
ng_target_cpu="$host_cpu"
ng_cc_machine=`$CC -dumpmachine 2>/dev/null || true`
case "$ng_cc_machine" in
    aarch64-*|arm64-*) ng_target_cpu="aarch64" ;;
    x86_64-*|amd64-*)  ng_target_cpu="x86_64" ;;
esac

# Optional libhwloc topology library (--with-hwloc=auto|yes|no, default: auto)
AC_ARG_WITH([hwloc],
    [AS_HELP_STRING([--with-hwloc=auto|yes|no],
        [Use libhwloc for runtime ACPI/NUMA/cpukinds topology discovery (default: auto)])],
    [with_hwloc="$withval"],
    [with_hwloc="auto"])
ng_have_hwloc=no
HWLOC_LIBS=""
if test "x$with_hwloc" != xno ; then
    AC_CHECK_HEADER([hwloc.h], [ng_hwloc_hdr=yes], [ng_hwloc_hdr=no])
    if test "x$ng_hwloc_hdr" = xyes ; then
        AC_CHECK_LIB([hwloc], [hwloc_topology_init],
            [ng_have_hwloc=yes
             HWLOC_LIBS="-lhwloc"
             AC_DEFINE([HAVE_LIBHWLOC], [1], [Define to 1 if libhwloc is available])],
            [ng_have_hwloc=no])
    fi
    if test "x$with_hwloc" = xyes && test "x$ng_have_hwloc" != xyes ; then
        AC_MSG_ERROR([--with-hwloc=yes requested but hwloc.h / -lhwloc not found])
    fi
fi
AC_SUBST([HWLOC_LIBS])

# --- Legacy Backward-Compatible Aliases (mapped cleanly onto Layers 1-3) ---
AC_ARG_ENABLE([opt-zen4],
    [AS_HELP_STRING([--enable-opt-zen4],
        [Legacy alias for --with-arch=zen4 --enable-opt-simd (yes|no|auto, default: auto)])],
    [],
    [enable_opt_zen4=auto])
AC_ARG_ENABLE([opt-apple],
    [AS_HELP_STRING([--enable-opt-apple],
        [Legacy alias for ARM64/Apple NEON SIMD (yes|no|auto, default: auto)])],
    [],
    [enable_opt_apple=auto])
AC_ARG_ENABLE([opt-apple-sme2],
    [AS_HELP_STRING([--enable-opt-apple-sme2],
        [Legacy alias for --enable-accel-sme2 (yes|no|auto, default: auto)])],
    [],
    [enable_opt_apple_sme2=auto])
AC_ARG_ENABLE([opt-apple-m5],
    [AS_HELP_STRING([--enable-opt-apple-m5],
        [Legacy alias for --with-platform=apple-m5 (yes|no|auto, default: auto)])],
    [],
    [enable_opt_apple_m5=auto])
AC_ARG_ENABLE([opt-apple-m6],
    [AS_HELP_STRING([--enable-opt-apple-m6],
        [Legacy alias for --with-platform=apple-m6 (yes|no|auto, default: auto)])],
    [],
    [enable_opt_apple_m6=auto])
AC_ARG_ENABLE([opt-cuda],
    [AS_HELP_STRING([--enable-opt-cuda],
        [Legacy alias for --enable-accel-cuda (default: no)])],
    [],
    [enable_opt_cuda=auto])

# --- Layer 2: Platform Topology Selection (--with-platform=...) ---
AC_ARG_WITH([platform],
    [AS_HELP_STRING([--with-platform=PLAT],
        [Target platform topology: auto|generic|epyc-9b45|epyc-9684x|ryzen-9955hx|ryzen-7940hx|xeon-broadwell|n1x|apple-m1|apple-m6|grace (default: auto)])],
    [ng_platform="$withval"],
    [ng_platform="auto"])

# Honor legacy --enable-opt-apple-m6 / m5 when --with-platform was not explicit
if test "x$ng_platform" = xauto ; then
    if test "x$enable_opt_apple_m6" = xyes ; then
        ng_platform="apple-m6"
    elif test "x$enable_opt_apple_m5" = xyes ; then
        ng_platform="apple-m5"
    fi
fi

# Auto-detect host platform when --with-platform=auto
if test "x$ng_platform" = xauto ; then
    ng_platform="generic"
    if test "x$cross_compiling" != xyes ; then
        if test "x$ng_is_linux" = xyes ; then
            case "$host_cpu" in
                aarch64*|arm64*)
                    ng_midr_x925=no
                    ng_midr_a725=no
                    ng_midr_v2=no
                    if test -r /proc/cpuinfo ; then
                        if grep -qi '0xd85' /proc/cpuinfo 2>/dev/null ; then ng_midr_x925=yes ; fi
                        if grep -qi '0xd87' /proc/cpuinfo 2>/dev/null ; then ng_midr_a725=yes ; fi
                        if grep -qi '0xd4f' /proc/cpuinfo 2>/dev/null ; then ng_midr_v2=yes ; fi
                    fi
                    if test "x$ng_midr_x925" = xyes && test "x$ng_midr_a725" = xyes ; then
                        ng_platform="n1x"
                    elif test "x$ng_midr_v2" = xyes ; then
                        ng_ncpu=`nproc 2>/dev/null || echo 1`
                        if test "$ng_ncpu" -ge 32 2>/dev/null ; then
                            ng_platform="grace"
                        fi
                    fi
                    ;;
                x86_64*|amd64*)
                    if test -r /proc/cpuinfo ; then
                        ng_ncpu=`nproc 2>/dev/null || echo 1`
                        ng_vendor=`grep -m1 '^vendor_id' /proc/cpuinfo 2>/dev/null | sed 's/.*: *//'`
                        ng_family=`grep -m1 '^cpu family' /proc/cpuinfo 2>/dev/null | sed 's/.*: *//'`
                        ng_model=`awk '/^model/ && !/^model name/ {sub(/^.*: */, ""); print; exit}' /proc/cpuinfo 2>/dev/null`
                        if test "x$ng_vendor" = xAuthenticAMD ; then
                            if test "x$ng_family" = x26 ; then
                                if test "$ng_ncpu" -ge 64 2>/dev/null ; then
                                    ng_platform="epyc-9b45"
                                elif test "$ng_ncpu" -ge 16 2>/dev/null ; then
                                    ng_platform="ryzen-9955hx"
                                fi
                            elif test "x$ng_family" = x25 ; then
                                if test "$ng_ncpu" -ge 64 2>/dev/null ; then
                                    ng_platform="epyc-9684x"
                                elif test "$ng_ncpu" -ge 16 2>/dev/null ; then
                                    ng_platform="ryzen-7940hx"
                                fi
                            fi
                        elif test "x$ng_vendor" = xGenuineIntel && test "x$ng_family" = x6 && test "x$ng_model" = x79 ; then
                            ng_platform="xeon-broadwell"
                        fi
                    fi
                    ;;
            esac
        elif test "x$ng_is_darwin" = xyes ; then
            case "$ng_target_cpu" in
                aarch64*|arm64*)
                    ng_nperf=`sysctl -n hw.nperflevels 2>/dev/null || echo 2`
                    ng_sme2_hw=`sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null || echo 0`
                    if test "x$ng_nperf" = x3 ; then
                        ng_platform="apple-m6"
                    elif test "x$ng_sme2_hw" = x1 ; then
                        ng_platform="apple-m5"
                    else
                        ng_platform="apple-m1"
                    fi
                    ;;
            esac
        elif test "x$ng_is_win32" = xyes ; then
            ng_win_cpuname=`MSYS2_ARG_CONV_EXCL='*' reg.exe query 'HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0' /v ProcessorNameString 2>/dev/null | tr '\r' ' '`
            case "$ng_target_cpu" in
                aarch64*|arm64*)
                    if echo "$ng_win_cpuname" | grep -qi 'N1X' 2>/dev/null ; then
                        ng_platform="n1x"
                    else
                        ng_win_id0=`MSYS2_ARG_CONV_EXCL='*' reg.exe query 'HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0' /v Identifier 2>/dev/null`
                        ng_win_id5=`MSYS2_ARG_CONV_EXCL='*' reg.exe query 'HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\5' /v Identifier 2>/dev/null`
                        if echo "$ng_win_id0 $ng_win_id5" | grep -qi 'Model D87' 2>/dev/null && echo "$ng_win_id0 $ng_win_id5" | grep -qi 'Model D85' 2>/dev/null ; then
                            ng_platform="n1x"
                        fi
                    fi
                    ;;
                x86_64*|amd64*)
                    if echo "$ng_win_cpuname" | grep -qi 'EPYC 9B45' 2>/dev/null ; then
                        ng_platform="epyc-9b45"
                    elif echo "$ng_win_cpuname" | grep -qi 'EPYC 9684X' 2>/dev/null ; then
                        ng_platform="epyc-9684x"
                    elif echo "$ng_win_cpuname" | grep -qi '9955HX' 2>/dev/null ; then
                        ng_platform="ryzen-9955hx"
                    elif echo "$ng_win_cpuname" | grep -qi '7940HX' 2>/dev/null ; then
                        ng_platform="ryzen-7940hx"
                    elif echo "$ng_win_cpuname" | grep -qi 'E5-1650 v4' 2>/dev/null ; then
                        ng_platform="xeon-broadwell"
                    fi
                    ;;
            esac
        fi
    fi
fi

# Map platform token to numeric PLAT_* ID (matches opt_config.h)
ng_platform_id=0
ng_platform_macro="PLAT_GENERIC"
case "$ng_platform" in
    generic)
        ng_platform_id=0 ; ng_platform_macro="PLAT_GENERIC" ;;
    epyc-9b45)
        ng_platform_id=1 ; ng_platform_macro="PLAT_EPYC_9B45" ;;
    epyc-9684x)
        ng_platform_id=2 ; ng_platform_macro="PLAT_EPYC_9684X" ;;
    ryzen-9955hx)
        ng_platform_id=3 ; ng_platform_macro="PLAT_RYZEN_9955HX" ;;
    ryzen-7940hx)
        ng_platform_id=4 ; ng_platform_macro="PLAT_RYZEN_7940HX" ;;
    xeon-broadwell)
        ng_platform_id=5 ; ng_platform_macro="PLAT_XEON_E5_1650V4" ;;
    n1x)
        ng_platform_id=6 ; ng_platform_macro="PLAT_N1X" ;;
    apple-m1)
        ng_platform_id=7 ; ng_platform_macro="PLAT_APPLE_M1" ;;
    apple-m6|apple-m5|apple-m4)
        ng_platform_id=8 ; ng_platform_macro="PLAT_APPLE_M6" ;;
    grace)
        ng_platform_id=9 ; ng_platform_macro="PLAT_GRACE_72C" ;;
    *)
        AC_MSG_ERROR([Unknown --with-platform value '$ng_platform' (expected: auto|generic|epyc-9b45|epyc-9684x|ryzen-9955hx|ryzen-7940hx|xeon-broadwell|n1x|apple-m1|apple-m6|grace)]) ;;
esac
AC_DEFINE_UNQUOTED([CONFIG_DEFAULT_PLATFORM], [$ng_platform_id],
    [Default compile-time Layer 2 platform topology ID])

# --- Layer 1: Core Microarchitecture Selection (--with-arch=...) ---
AC_ARG_WITH([arch],
    [AS_HELP_STRING([--with-arch=ARCH],
        [Target core microarch(s), comma-separated: auto|portable|x86-avx2|x86-avx512|zen4|zen5|arm64-neon|arm64-sve2|cortex-a725|cortex-x925|apple-icestorm|apple-firestorm|apple-efficiency|apple-performance|apple-super (default: auto)])],
    [ng_arch_spec="$withval"],
    [ng_arch_spec="auto"])

# Legacy --enable-opt-zen4=yes / --enable-opt-apple=yes CFLAGS & arch hooks
if test "x$enable_opt_zen4" = xyes ; then
    case "$CFLAGS" in
        *-march=*) ;;
        *) CFLAGS="$CFLAGS -march=znver4 -mtune=znver4" ;;
    esac
    if test "x$ng_arch_spec" = xauto ; then
        ng_arch_spec="zen4"
    fi
fi
if test "x$enable_opt_apple" = xyes ; then
    case "$CFLAGS" in
        *-mcpu=*|*-march=*) ;;
        *) CFLAGS="$CFLAGS -mcpu=native" ;;
    esac
fi

# Derive Layer 1 core set from Layer 2 platform or host probe when --with-arch=auto
if test "x$ng_arch_spec" = xauto ; then
    case "$ng_platform" in
        epyc-9b45|ryzen-9955hx)
            ng_arch_spec="zen5" ;;
        epyc-9684x|ryzen-7940hx)
            ng_arch_spec="zen4" ;;
        xeon-broadwell)
            ng_arch_spec="x86-avx2" ;;
        n1x)
            ng_arch_spec="cortex-x925,cortex-a725" ;;
        apple-m1)
            ng_arch_spec="apple-firestorm,apple-icestorm" ;;
        apple-m6)
            ng_arch_spec="apple-super,apple-performance,apple-efficiency" ;;
        apple-m5|apple-m4)
            ng_arch_spec="apple-super,apple-efficiency" ;;
        grace)
            ng_arch_spec="arm64-sve2" ;;
        *)
            case "$ng_target_cpu" in
                x86_64*|amd64*)
                    ng_arch_spec="x86-avx2"
                    if test "x$ng_is_linux" = xyes && test "x$cross_compiling" != xyes && test -r /proc/cpuinfo ; then
                        ng_vendor=`grep -m1 '^vendor_id' /proc/cpuinfo 2>/dev/null | sed 's/.*: *//'`
                        ng_family=`grep -m1 '^cpu family' /proc/cpuinfo 2>/dev/null | sed 's/.*: *//'`
                        if test "x$ng_vendor" = xAuthenticAMD && test "x$ng_family" = x26 ; then
                            ng_arch_spec="zen5"
                        elif test "x$ng_vendor" = xAuthenticAMD && test "x$ng_family" = x25 ; then
                            ng_arch_spec="zen4"
                        elif grep -q 'avx512f' /proc/cpuinfo 2>/dev/null ; then
                            ng_arch_spec="x86-avx512"
                        elif grep -q 'avx2' /proc/cpuinfo 2>/dev/null ; then
                            ng_arch_spec="x86-avx2"
                        else
                            ng_arch_spec="portable"
                        fi
                    elif test "x$ng_is_win32" = xyes ; then
                        ng_cc_defs=`$CC $CFLAGS -dM -E -x c /dev/null 2>/dev/null || true`
                        if echo "$ng_cc_defs" | grep -q '__AVX512F__' ; then
                            ng_arch_spec="x86-avx512"
                        else
                            ng_arch_spec="x86-avx2"
                        fi
                    fi
                    ;;
                aarch64*|arm64*)
                    if test "x$ng_is_darwin" = xyes ; then
                        ng_arch_spec="apple-firestorm,apple-icestorm"
                    elif test "x$ng_is_linux" = xyes && test "x$cross_compiling" != xyes && test -r /proc/cpuinfo ; then
                        if grep -qi '0xd85' /proc/cpuinfo 2>/dev/null ; then
                            ng_arch_spec="cortex-x925"
                        elif grep -qi '0xd87' /proc/cpuinfo 2>/dev/null ; then
                            ng_arch_spec="cortex-a725"
                        elif grep -qi 'sve' /proc/cpuinfo 2>/dev/null ; then
                            ng_arch_spec="arm64-sve2"
                        else
                            ng_arch_spec="arm64-neon"
                        fi
                    elif test "x$ng_is_win32" = xyes ; then
                        ng_cc_defs=`$CC $CFLAGS -dM -E -x c /dev/null 2>/dev/null || true`
                        if echo "$ng_cc_defs" | grep -q '__ARM_FEATURE_SVE' ; then
                            ng_arch_spec="arm64-sve2"
                        else
                            ng_arch_spec="arm64-neon"
                        fi
                    else
                        ng_arch_spec="arm64-neon"
                    fi
                    ;;
                *)
                    ng_arch_spec="portable"
                    ;;
            esac
            ;;
    esac
fi

ng_arch_portable=0
ng_arch_x86_avx2=0
ng_arch_x86_avx512=0
ng_arch_zen4=0
ng_arch_zen5=0
ng_arch_arm64_neon=0
ng_arch_arm64_sve2=0
ng_arch_cortex_a725=0
ng_arch_cortex_x925=0
ng_arch_apple_icestorm=0
ng_arch_apple_firestorm=0
ng_arch_apple_efficiency=0
ng_arch_apple_performance=0
ng_arch_apple_super=0
ng_arch_list=""

ng_arch_tokens=`echo "$ng_arch_spec" | tr ',' ' '`
for ng_tok in $ng_arch_tokens ; do
    case "$ng_tok" in
        portable)          ng_arch_portable=1          ; ng_arch_list="$ng_arch_list ARCH_PORTABLE" ;;
        x86-avx2)          ng_arch_x86_avx2=1          ; ng_arch_list="$ng_arch_list ARCH_X86_AVX2" ;;
        x86-avx512)        ng_arch_x86_avx512=1        ; ng_arch_list="$ng_arch_list ARCH_X86_AVX512" ;;
        zen4)              ng_arch_zen4=1              ; ng_arch_list="$ng_arch_list ARCH_ZEN4" ;;
        zen5)              ng_arch_zen5=1              ; ng_arch_list="$ng_arch_list ARCH_ZEN5" ;;
        arm64-neon)        ng_arch_arm64_neon=1        ; ng_arch_list="$ng_arch_list ARCH_ARM64_NEON" ;;
        arm64-sve2)        ng_arch_arm64_sve2=1        ; ng_arch_list="$ng_arch_list ARCH_ARM64_SVE2" ;;
        cortex-a725)       ng_arch_cortex_a725=1       ; ng_arch_list="$ng_arch_list ARCH_CORTEX_A725" ;;
        cortex-x925)       ng_arch_cortex_x925=1       ; ng_arch_list="$ng_arch_list ARCH_CORTEX_X925" ;;
        apple-icestorm)    ng_arch_apple_icestorm=1    ; ng_arch_list="$ng_arch_list ARCH_APPLE_ICESTORM" ;;
        apple-firestorm)   ng_arch_apple_firestorm=1   ; ng_arch_list="$ng_arch_list ARCH_APPLE_FIRESTORM" ;;
        apple-efficiency)  ng_arch_apple_efficiency=1  ; ng_arch_list="$ng_arch_list ARCH_APPLE_EFFICIENCY" ;;
        apple-performance) ng_arch_apple_performance=1 ; ng_arch_list="$ng_arch_list ARCH_APPLE_PERFORMANCE" ;;
        apple-super)       ng_arch_apple_super=1       ; ng_arch_list="$ng_arch_list ARCH_APPLE_SUPER" ;;
        *)
            AC_MSG_ERROR([Unknown --with-arch token '$ng_tok']) ;;
    esac
done

AC_DEFINE_UNQUOTED([CONFIG_ARCH_PORTABLE], [$ng_arch_portable], [Layer 1: Portable scalar core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_X86_AVX2], [$ng_arch_x86_avx2], [Layer 1: Generic x86-64 AVX2/FMA3 core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_X86_AVX512], [$ng_arch_x86_avx512], [Layer 1: Generic x86-64 AVX-512 core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_ZEN4], [$ng_arch_zen4], [Layer 1: AMD Zen 4 (Persephone) core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_ZEN5], [$ng_arch_zen5], [Layer 1: AMD Zen 5 (Nirvana) core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_ARM64_NEON], [$ng_arch_arm64_neon], [Layer 1: Baseline ARM64 NEON core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_ARM64_SVE2], [$ng_arch_arm64_sve2], [Layer 1: Server ARMv9 SVE2 (4x128b) core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_CORTEX_A725], [$ng_arch_cortex_a725], [Layer 1: Arm Cortex-A725 (Chaberton) core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_CORTEX_X925], [$ng_arch_cortex_x925], [Layer 1: Arm Cortex-X925 (Blackhawk) core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_APPLE_ICESTORM], [$ng_arch_apple_icestorm], [Layer 1: Apple Icestorm/Blizzard/Sawtooth E-core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_APPLE_FIRESTORM], [$ng_arch_apple_firestorm], [Layer 1: Apple Firestorm/Avalanche/Everest P-core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_APPLE_EFFICIENCY], [$ng_arch_apple_efficiency], [Layer 1: Apple ARMv9.2 Efficiency core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_APPLE_PERFORMANCE], [$ng_arch_apple_performance], [Layer 1: Apple ARMv9.2 Performance core])
AC_DEFINE_UNQUOTED([CONFIG_ARCH_APPLE_SUPER], [$ng_arch_apple_super], [Layer 1: Apple ARMv9.2 Super core])

# --- Layer 1: Orthogonal Accelerator ISAs (--enable-accel-{sme2,metal4,cuda}) ---
AC_ARG_ENABLE([accel-sme2],
    [AS_HELP_STRING([--enable-accel-sme2],
        [Enable Apple Silicon ARMv9.2+ SME2 FMOPA accelerator (yes|no|auto, default: auto on Apple Super/Perf)])],
    [],
    [enable_accel_sme2=auto])
if test "x$enable_accel_sme2" = xauto && test "x$enable_opt_apple_sme2" != xauto ; then
    enable_accel_sme2="$enable_opt_apple_sme2"
fi
ng_accel_sme2=0
if test "x$enable_accel_sme2" = xyes ; then
    ng_accel_sme2=1
elif test "x$enable_accel_sme2" = xauto ; then
    if test "x$ng_is_darwin" = xyes && (test "$ng_arch_apple_super" = 1 || test "$ng_arch_apple_performance" = 1) ; then
        ng_accel_sme2=1
    fi
fi
AC_DEFINE_UNQUOTED([CONFIG_ACCEL_APPLE_SME2], [$ng_accel_sme2], [Layer 1 Accel: Apple Silicon SME2 FMOPA])

AC_ARG_ENABLE([accel-metal4],
    [AS_HELP_STRING([--enable-accel-metal4],
        [Enable Apple Silicon Metal 4 Neural-Accelerator Ozaki-II FP64 GPU offload (yes|no|auto, default: auto on macOS ARM64, no on Linux)])],
    [],
    [enable_accel_metal4=auto])
ng_accel_metal4=0
if test "x$enable_accel_metal4" = xyes ; then
    ng_accel_metal4=1
elif test "x$enable_accel_metal4" = xauto ; then
    if test "x$ng_is_darwin" = xyes && (test "$ng_arch_apple_super" = 1 || test "$ng_arch_apple_performance" = 1) ; then
        ng_accel_metal4=1
    fi
fi
AC_DEFINE_UNQUOTED([CONFIG_ACCEL_APPLE_METAL4], [$ng_accel_metal4], [Layer 1 Accel: Apple Silicon Metal 4 GPU])

AC_ARG_ENABLE([accel-cuda],
    [AS_HELP_STRING([--enable-accel-cuda],
        [Enable NVIDIA CUDA GPGPU dense-tail KLU accelerator (default: no)])],
    [],
    [enable_accel_cuda=no])
if test "x$enable_accel_cuda" = xno && test "x$enable_opt_cuda" = xyes ; then
    enable_accel_cuda=yes
fi
AC_ARG_WITH([cuda],
    [AS_HELP_STRING([--with-cuda=DIR],
        [Path to NVIDIA CUDA toolkit root (default: /usr/local/cuda)])],
    [cuda_root="$withval"],
    [cuda_root="/usr/local/cuda"])
AC_ARG_WITH([cuda-arch],
    [AS_HELP_STRING([--with-cuda-arch=ARCH],
        [NVCC GPU architecture target, e.g. sm_120 or native (default: native)])],
    [cuda_arch="$withval"],
    [cuda_arch="native"])

ng_accel_cuda=0
NVCC=""
CUDA_NVCCFLAGS=""
CUDA_LIBS=""
if test "x$enable_accel_cuda" = xyes ; then
    if test "x$ng_have_klu" != xyes || test "x$ng_have_omp" != xyes ; then
        AC_MSG_ERROR([--enable-accel-cuda requires --enable-klu and --enable-openmp])
    fi
    if test -x "$cuda_root/bin/nvcc" ; then
        NVCC="$cuda_root/bin/nvcc"
    else
        AC_PATH_PROG([NVCC], [nvcc], [])
    fi
    if test "x$NVCC" = x ; then
        AC_MSG_ERROR([--enable-accel-cuda requested but nvcc not found (checked $cuda_root/bin/nvcc and PATH)])
    fi
    CUDA_LIBDIR="$cuda_root/lib64"
    if test ! -d "$CUDA_LIBDIR" && test -d "$cuda_root/lib" ; then
        CUDA_LIBDIR="$cuda_root/lib"
    fi
    CUDA_NVCCFLAGS="-O3 -arch=$cuda_arch -std=c++17"
    CUDA_LIBS="-L$CUDA_LIBDIR -Wl,-rpath,$CUDA_LIBDIR -lcublas -lcudart -lstdc++"
    ng_accel_cuda=1
fi
AC_DEFINE_UNQUOTED([CONFIG_ACCEL_CUDA_SM], [$ng_accel_cuda], [Layer 1 Accel: NVIDIA CUDA SM])
AM_CONDITIONAL([OPT_CUDA], [test "$ng_accel_cuda" = 1])
AC_SUBST([NVCC])
AC_SUBST([CUDA_NVCCFLAGS])
AC_SUBST([CUDA_LIBS])

# --- Layer 3: 24 Platform-Agnostic Feature Flags (NGSPICE_OPT_*) ---
# 1. Master portable optimization baseline
AC_ARG_ENABLE([opt-general],
    [AS_HELP_STRING([--disable-opt-general],
        [Disable portable C99/OpenMP algorithmic & data-structure optimizations (default: enabled)])],
    [],
    [enable_opt_general=yes])
ng_opt_general=1
if test "x$enable_opt_general" = xno ; then ng_opt_general=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_GENERAL], [$ng_opt_general], [Layer 3: Master portable optimizations])

# 2. Master SIMD toggle (0 => 100% scalar on EVERY ARCH_* / PLAT_*)
AC_ARG_ENABLE([opt-simd],
    [AS_HELP_STRING([--disable-opt-simd],
        [Disable all SIMD kernels across BSIM4, AC, KLU, DD, NI (default: enabled)])],
    [],
    [enable_opt_simd=auto])
ng_opt_simd=1
if test "x$enable_opt_simd" = xno ; then
    ng_opt_simd=0
elif test "x$enable_opt_simd" = xauto ; then
    case "$ng_target_cpu" in
        x86_64*|amd64*) if test "x$enable_opt_zen4" = xno ; then ng_opt_simd=0 ; fi ;;
        aarch64*|arm64*) if test "x$enable_opt_apple" = xno ; then ng_opt_simd=0 ; fi ;;
    esac
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_SIMD], [$ng_opt_simd], [Layer 3: Master SIMD toggle])

# 3. Experimental fast mixed-signal mode (.option exp_fast)
AC_ARG_ENABLE([opt-exp-fast],
    [AS_HELP_STRING([--disable-opt-exp-fast],
        [Disable experimental fast mixed-signal mode (.option exp_fast) (default: tracks opt-general)])],
    [],
    [enable_opt_exp_fast=auto])
ng_opt_exp_fast=$ng_opt_general
if test "x$enable_opt_exp_fast" = xyes ; then ng_opt_exp_fast=1
elif test "x$enable_opt_exp_fast" = xno ; then ng_opt_exp_fast=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_EXP_FAST], [$ng_opt_exp_fast], [Layer 3: Experimental fast mixed-signal mode])

# 4. BSIM4 2D Bicubic Hermite Digital LUT surrogate
AC_ARG_ENABLE([opt-bsim4-lut],
    [AS_HELP_STRING([--disable-opt-bsim4-lut],
        [Disable BSIM4 2D digital LUT surrogate (default: tracks opt-exp-fast)])],
    [],
    [enable_opt_bsim4_lut=auto])
ng_opt_bsim4_lut=$ng_opt_exp_fast
if test "x$enable_opt_bsim4_lut" = xyes ; then ng_opt_bsim4_lut=1
elif test "x$enable_opt_bsim4_lut" = xno ; then ng_opt_bsim4_lut=0 ; fi
if test "$ng_opt_exp_fast" = 0 ; then ng_opt_bsim4_lut=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_BSIM4_LUT], [$ng_opt_bsim4_lut], [Layer 3: BSIM4 digital LUT surrogate])

# 5. BSIM4 FP32 RHS-only evaluator
AC_ARG_ENABLE([opt-bsim4-fp32],
    [AS_HELP_STRING([--disable-opt-bsim4-fp32],
        [Disable BSIM4 FP32 RHS-only evaluator (default: tracks opt-exp-fast)])],
    [],
    [enable_opt_bsim4_fp32=auto])
ng_opt_bsim4_fp32=$ng_opt_exp_fast
if test "x$enable_opt_bsim4_fp32" = xyes ; then ng_opt_bsim4_fp32=1
elif test "x$enable_opt_bsim4_fp32" = xno ; then ng_opt_bsim4_fp32=0 ; fi
if test "$ng_opt_exp_fast" = 0 ; then ng_opt_bsim4_fp32=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_BSIM4_FP32], [$ng_opt_bsim4_fp32], [Layer 3: BSIM4 FP32 RHS-only evaluator])

# 6. BSIM4 multi-rate latent freeze & Step0 delta-stamp
AC_ARG_ENABLE([opt-bsim4-mrlatent],
    [AS_HELP_STRING([--disable-opt-bsim4-mrlatent],
        [Disable BSIM4 multi-rate latent freeze & Step0 delta-stamp (default: tracks opt-general)])],
    [],
    [enable_opt_bsim4_mrlatent=auto])
ng_opt_bsim4_mrlatent=$ng_opt_general
if test "x$enable_opt_bsim4_mrlatent" = xyes ; then ng_opt_bsim4_mrlatent=1
elif test "x$enable_opt_bsim4_mrlatent" = xno ; then ng_opt_bsim4_mrlatent=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_BSIM4_MRLATENT], [$ng_opt_bsim4_mrlatent], [Layer 3: BSIM4 multi-rate latent & Step0])

# 7. BSIM4 OpenMP gather stamping mode
AC_ARG_ENABLE([opt-bsim4-omp-gather],
    [AS_HELP_STRING([--disable-opt-bsim4-omp-gather],
        [Disable BSIM4 OpenMP gather stamping mode (default: tracks opt-general)])],
    [],
    [enable_opt_bsim4_omp_gather=auto])
ng_opt_bsim4_omp_gather=$ng_opt_general
if test "x$enable_opt_bsim4_omp_gather" = xyes ; then ng_opt_bsim4_omp_gather=1
elif test "x$enable_opt_bsim4_omp_gather" = xno ; then ng_opt_bsim4_omp_gather=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_BSIM4_OMP_GATHER], [$ng_opt_bsim4_omp_gather], [Layer 3: BSIM4 OpenMP gather stamping])

# 8. Fast passive/behavioral devices & unified CKTload
AC_ARG_ENABLE([opt-fast-devices],
    [AS_HELP_STRING([--disable-opt-fast-devices],
        [Disable pre-baked RES/flat CAP/fast ASRC/unified CKTload (default: tracks opt-general)])],
    [],
    [enable_opt_fast_devices=auto])
ng_opt_fast_devices=$ng_opt_general
if test "x$enable_opt_fast_devices" = xyes ; then ng_opt_fast_devices=1
elif test "x$enable_opt_fast_devices" = xno ; then ng_opt_fast_devices=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_FAST_DEVICES], [$ng_opt_fast_devices], [Layer 3: Fast passive/behavioral devices & CKTload])

# 9. Batched multi-frequency AC solver (requires KLU)
AC_ARG_ENABLE([opt-ac-batch],
    [AS_HELP_STRING([--disable-opt-ac-batch],
        [Disable batched multi-frequency AC solver (default: tracks opt-general when KLU enabled)])],
    [],
    [enable_opt_ac_batch=auto])
ng_opt_ac_batch=0
if test "x$ng_have_klu" = xyes ; then
    ng_opt_ac_batch=$ng_opt_general
    if test "x$enable_opt_ac_batch" = xyes ; then ng_opt_ac_batch=1
    elif test "x$enable_opt_ac_batch" = xno ; then ng_opt_ac_batch=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_AC_BATCH], [$ng_opt_ac_batch], [Layer 3: Batched multi-frequency AC solver])

# 10. Fast transient engine
AC_ARG_ENABLE([opt-fast-tran],
    [AS_HELP_STRING([--disable-opt-fast-tran],
        [Disable fast transient engine (LTI-BDF2, TA-Pred, Chord, ckpt) (default: tracks opt-general)])],
    [],
    [enable_opt_fast_tran=auto])
ng_opt_fast_tran=$ng_opt_general
if test "x$enable_opt_fast_tran" = xyes ; then ng_opt_fast_tran=1
elif test "x$enable_opt_fast_tran" = xno ; then ng_opt_fast_tran=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_FAST_TRAN], [$ng_opt_fast_tran], [Layer 3: Fast transient engine])

# 11. Flat contiguous-CSC Sparse 1.3 solver
AC_ARG_ENABLE([opt-sparse-flat],
    [AS_HELP_STRING([--disable-opt-sparse-flat],
        [Disable flat contiguous-CSC Sparse 1.3 fast-path (default: tracks opt-general)])],
    [],
    [enable_opt_sparse_flat=auto])
ng_opt_sparse_flat=$ng_opt_general
if test "x$enable_opt_sparse_flat" = xyes ; then ng_opt_sparse_flat=1
elif test "x$enable_opt_sparse_flat" = xno ; then ng_opt_sparse_flat=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_SPARSE_FLAT], [$ng_opt_sparse_flat], [Layer 3: Flat contiguous-CSC Sparse 1.3])

# 12. Parallel KLU refactor, Wave 3/3B, klu_sptrsv, 64-band IR/Chord
AC_ARG_ENABLE([opt-klu-par],
    [AS_HELP_STRING([--disable-opt-klu-par],
        [Disable parallel KLU refactor, SpTRSV, and 64-band IR/Chord (default: tracks opt-general when KLU & OpenMP enabled)])],
    [],
    [enable_opt_klu_par=auto])
ng_opt_klu_par=0
if test "x$ng_have_klu" = xyes && test "x$ng_have_omp" = xyes ; then
    ng_opt_klu_par=$ng_opt_general
    if test "x$enable_opt_klu_par" = xyes ; then ng_opt_klu_par=1
    elif test "x$enable_opt_klu_par" = xno ; then ng_opt_klu_par=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_KLU_PAR], [$ng_opt_klu_par], [Layer 3: Parallel KLU refactor, SpTRSV, IR/Chord])

# 13. Two-tier KLU runtime JIT & Flat-LU
AC_ARG_ENABLE([opt-klu-jit],
    [AS_HELP_STRING([--disable-opt-klu-jit],
        [Disable two-tier KLU runtime JIT & Flat-CSC/CSR solver (default: auto when KLU enabled)])],
    [],
    [enable_opt_klu_jit=auto])
ng_opt_klu_jit=0
if test "x$ng_have_klu" = xyes ; then
    ng_opt_klu_jit=$ng_opt_general
    if test "x$enable_opt_klu_jit" = xyes ; then ng_opt_klu_jit=1
    elif test "x$enable_opt_klu_jit" = xno ; then ng_opt_klu_jit=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_KLU_JIT], [$ng_opt_klu_jit], [Layer 3: Two-tier KLU runtime JIT & Flat-LU])

# 14. N-Way Schur Domain Decomposition & Hub-CCC V8/V9 GMRES
AC_ARG_ENABLE([opt-klu-dd],
    [AS_HELP_STRING([--disable-opt-klu-dd],
        [Disable N-Way Schur Domain Decomposition & Hub-CCC GMRES (default: tracks opt-general when KLU & OpenMP enabled)])],
    [],
    [enable_opt_klu_dd=auto])
ng_opt_klu_dd=0
if test "x$ng_have_klu" = xyes && test "x$ng_have_omp" = xyes ; then
    ng_opt_klu_dd=$ng_opt_general
    if test "x$enable_opt_klu_dd" = xyes ; then ng_opt_klu_dd=1
    elif test "x$enable_opt_klu_dd" = xno ; then ng_opt_klu_dd=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_KLU_DD], [$ng_opt_klu_dd], [Layer 3: KLU Domain Decomposition & Hub-CCC GMRES])

# 15. Dense-tail trailing Schur host orchestrator & KLUDenseTailOps
AC_ARG_ENABLE([opt-klu-dense-tail],
    [AS_HELP_STRING([--disable-opt-klu-dense-tail],
        [Disable dense-tail trailing Schur host orchestrator (default: tracks opt-klu-par)])],
    [],
    [enable_opt_klu_dense_tail=auto])
ng_opt_klu_dense_tail=0
if test "x$ng_have_klu" = xyes ; then
    ng_opt_klu_dense_tail=$ng_opt_klu_par
    if test "x$enable_opt_klu_dense_tail" = xyes ; then ng_opt_klu_dense_tail=1
    elif test "x$enable_opt_klu_dense_tail" = xno ; then ng_opt_klu_dense_tail=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_KLU_DENSE_TAIL], [$ng_opt_klu_dense_tail], [Layer 3: KLU dense-tail Schur host orchestrator])

# 16. GPU backend dispatch inside KLUDenseTailOps
AC_ARG_ENABLE([opt-klu-gpu-offload],
    [AS_HELP_STRING([--enable-opt-klu-gpu-offload],
        [Enable GPU backend dispatch inside KLU dense-tail (default: auto when accel-cuda or accel-metal4 enabled)])],
    [],
    [enable_opt_klu_gpu_offload=auto])
ng_opt_klu_gpu_offload=0
if test "$ng_opt_klu_dense_tail" = 1 ; then
    if test "x$enable_opt_klu_gpu_offload" = xyes ; then
        ng_opt_klu_gpu_offload=1
    elif test "x$enable_opt_klu_gpu_offload" = xauto ; then
        if test "$ng_accel_cuda" = 1 || test "$ng_accel_metal4" = 1 ; then
            ng_opt_klu_gpu_offload=1
        fi
    fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_KLU_GPU_OFFLOAD], [$ng_opt_klu_gpu_offload], [Layer 3: KLU dense-tail GPU offload dispatch])

# 17. PVT-VM compiled-circuit stash, probe-only output, warm DCOP
AC_ARG_ENABLE([opt-pvt-vm],
    [AS_HELP_STRING([--disable-opt-pvt-vm],
        [Disable PVT-VM compiled-circuit stash, probe-only output & warm DCOP (default: tracks opt-general)])],
    [],
    [enable_opt_pvt_vm=auto])
ng_opt_pvt_vm=$ng_opt_general
if test "x$enable_opt_pvt_vm" = xyes ; then ng_opt_pvt_vm=1
elif test "x$enable_opt_pvt_vm" = xno ; then ng_opt_pvt_vm=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_PVT_VM], [$ng_opt_pvt_vm], [Layer 3: PVT-VM circuit stash & warm DCOP])

# 18. Fork-parallel PVT foreach
AC_ARG_ENABLE([opt-par-foreach],
    [AS_HELP_STRING([--disable-opt-par-foreach],
        [Disable fork-parallel PVT foreach engine (default: auto on POSIX with OpenMP)])],
    [],
    [enable_opt_par_foreach=auto])
ng_opt_par_foreach=0
if test "x$ng_is_posix" = xyes && test "x$ng_have_omp" = xyes ; then
    ng_opt_par_foreach=$ng_opt_general
    if test "x$enable_opt_par_foreach" = xyes ; then ng_opt_par_foreach=1
    elif test "x$enable_opt_par_foreach" = xno ; then ng_opt_par_foreach=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_PAR_FOREACH], [$ng_opt_par_foreach], [Layer 3: Fork-parallel PVT foreach engine])

# 19. Fork-Parareal time-parallel transient
AC_ARG_ENABLE([opt-parareal],
    [AS_HELP_STRING([--disable-opt-parareal],
        [Disable Fork-Parareal time-parallel transient engine (default: auto on POSIX with OpenMP)])],
    [],
    [enable_opt_parareal=auto])
ng_opt_parareal=0
if test "x$ng_is_posix" = xyes && test "x$ng_have_omp" = xyes ; then
    ng_opt_parareal=$ng_opt_general
    if test "x$enable_opt_parareal" = xyes ; then ng_opt_parareal=1
    elif test "x$enable_opt_parareal" = xno ; then ng_opt_parareal=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_PARAREAL], [$ng_opt_parareal], [Layer 3: Fork-Parareal time-parallel transient])

# 20. Pre-execution RC/SPEF netlist contraction (mna_compiler)
AC_ARG_ENABLE([opt-mna-compiler],
    [AS_HELP_STRING([--disable-opt-mna-compiler],
        [Disable pre-execution RC/SPEF netlist contraction (default: tracks opt-exp-fast)])],
    [],
    [enable_opt_mna_compiler=auto])
ng_opt_mna_compiler=$ng_opt_exp_fast
if test "x$enable_opt_mna_compiler" = xyes ; then ng_opt_mna_compiler=1
elif test "x$enable_opt_mna_compiler" = xno ; then ng_opt_mna_compiler=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_MNA_COMPILER], [$ng_opt_mna_compiler], [Layer 3: MNA RC/SPEF netlist compiler])

# 21. Liberty std-cell-to-XSPICE digital partitioner (requires XSPICE)
AC_ARG_ENABLE([opt-msd-liberty],
    [AS_HELP_STRING([--disable-opt-msd-liberty],
        [Disable Liberty mixed-signal digital partitioner (default: tracks opt-exp-fast when XSPICE enabled)])],
    [],
    [enable_opt_msd_liberty=auto])
ng_opt_msd_liberty=0
if test "x$ng_have_xspice" = xyes ; then
    ng_opt_msd_liberty=$ng_opt_exp_fast
    if test "x$enable_opt_msd_liberty" = xyes ; then ng_opt_msd_liberty=1
    elif test "x$enable_opt_msd_liberty" = xno ; then ng_opt_msd_liberty=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_MSD_LIBERTY], [$ng_opt_msd_liberty], [Layer 3: Liberty mixed-signal digital partitioner])

# 22. Runtime topology discovery, affinity heal, CCD/NUMA rebind, macOS QoS, spin-wait
AC_ARG_ENABLE([opt-topology-affinity],
    [AS_HELP_STRING([--disable-opt-topology-affinity],
        [Disable runtime topology discovery, affinity heal, QoS & adaptive spin-wait (default: tracks opt-general)])],
    [],
    [enable_opt_topology_affinity=auto])
ng_opt_topology_affinity=$ng_opt_general
if test "x$enable_opt_topology_affinity" = xyes ; then ng_opt_topology_affinity=1
elif test "x$enable_opt_topology_affinity" = xno ; then ng_opt_topology_affinity=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_TOPOLOGY_AFFINITY], [$ng_opt_topology_affinity], [Layer 3: Topology discovery, affinity & QoS])

# 23. Native Spectre (.scs) parser & OSDI compatibility
AC_ARG_ENABLE([opt-spectre],
    [AS_HELP_STRING([--disable-opt-spectre],
        [Disable native Spectre (.scs) parser & OSDI compatibility (default: enabled)])],
    [],
    [enable_opt_spectre=yes])
ng_opt_spectre=1
if test "x$enable_opt_spectre" = xno ; then ng_opt_spectre=0 ; fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_SPECTRE], [$ng_opt_spectre], [Layer 3: Native Spectre (.scs) translator])

# 24. Explicit PDK precompiler (--precompile / .uselib binary cache)
AC_ARG_ENABLE([opt-nglib-cache],
    [AS_HELP_STRING([--disable-opt-nglib-cache],
        [Disable --precompile / .uselib binary PDK cache (default: auto on non-Win32)])],
    [],
    [enable_opt_nglib_cache=auto])
ng_opt_nglib_cache=0
if test "x$ng_is_win32" != xyes ; then
    ng_opt_nglib_cache=$ng_opt_general
    if test "x$enable_opt_nglib_cache" = xyes ; then ng_opt_nglib_cache=1
    elif test "x$enable_opt_nglib_cache" = xno ; then ng_opt_nglib_cache=0 ; fi
fi
AC_DEFINE_UNQUOTED([CONFIG_OPT_NGLIB_CACHE], [$ng_opt_nglib_cache], [Layer 3: Explicit PDK precompiler (.uselib cache)])

# Output Files
# ------------

AC_CONFIG_FILES([Makefile
                 man/Makefile
                 man/man1/Makefile
                 ngspice.pc
                 src/Makefile
                 src/spicelib/Makefile
                 src/spicelib/analysis/Makefile
                 src/spicelib/devices/Makefile
                 src/spicelib/devices/asrc/Makefile
                 src/spicelib/devices/bjt/Makefile
                 src/spicelib/devices/bsim1/Makefile
                 src/spicelib/devices/bsim2/Makefile
                 src/spicelib/devices/bsim3/Makefile
                 src/spicelib/devices/bsim3v0/Makefile
                 src/spicelib/devices/bsim3v1/Makefile
                 src/spicelib/devices/bsim3v32/Makefile
                 src/spicelib/devices/bsim4/Makefile
                 src/spicelib/devices/bsim4v5/Makefile
                 src/spicelib/devices/bsim4v6/Makefile
                 src/spicelib/devices/bsim4v7/Makefile
                 src/spicelib/devices/bsim3soi_pd/Makefile
                 src/spicelib/devices/bsim3soi_fd/Makefile
                 src/spicelib/devices/bsim3soi_dd/Makefile
                 src/spicelib/devices/bsimsoi/Makefile
                 src/spicelib/devices/cap/Makefile
                 src/spicelib/devices/cccs/Makefile
                 src/spicelib/devices/ccvs/Makefile
                 src/spicelib/devices/csw/Makefile
                 src/spicelib/devices/cpl/Makefile
                 src/spicelib/devices/dio/Makefile
                 src/spicelib/devices/ind/Makefile
                 src/spicelib/devices/isrc/Makefile
                 src/spicelib/devices/hfet1/Makefile
                 src/spicelib/devices/hfet2/Makefile
                 src/spicelib/devices/hicum2/Makefile
                 src/spicelib/devices/hisim2/Makefile
                 src/spicelib/devices/hisimhv1/Makefile
                 src/spicelib/devices/hisimhv2/Makefile
                 src/spicelib/devices/jfet/Makefile
                 src/spicelib/devices/jfet2/Makefile
                 src/spicelib/devices/ltra/Makefile
                 src/spicelib/devices/mes/Makefile
                 src/spicelib/devices/mesa/Makefile
                 src/spicelib/devices/mos1/Makefile
                 src/spicelib/devices/mos2/Makefile
                 src/spicelib/devices/mos3/Makefile
                 src/spicelib/devices/mos6/Makefile
                 src/spicelib/devices/mos9/Makefile
                 src/spicelib/devices/ndev/Makefile
                 src/spicelib/devices/res/Makefile
                 src/spicelib/devices/soi3/Makefile
                 src/spicelib/devices/sw/Makefile
                 src/spicelib/devices/tra/Makefile
                 src/spicelib/devices/txl/Makefile
                 src/spicelib/devices/urc/Makefile
                 src/spicelib/devices/vbic/Makefile
                 src/spicelib/devices/vccs/Makefile
                 src/spicelib/devices/vcvs/Makefile
                 src/spicelib/devices/vdmos/Makefile
                 src/spicelib/devices/vsrc/Makefile
                 src/spicelib/devices/nbjt/Makefile
                 src/spicelib/devices/nbjt2/Makefile
                 src/spicelib/devices/numd/Makefile
                 src/spicelib/devices/numd2/Makefile
                 src/spicelib/devices/numos/Makefile
                 src/spicelib/parser/Makefile
                 src/ciderlib/Makefile
                 src/ciderlib/input/Makefile
                 src/ciderlib/support/Makefile
                 src/ciderlib/oned/Makefile
                 src/ciderlib/twod/Makefile
                 src/frontend/Makefile
                 src/frontend/numparam/Makefile
                 src/frontend/help/Makefile
                 src/frontend/parser/Makefile
                 src/frontend/plotting/Makefile
                 src/frontend/trannoise/Makefile
                 src/frontend/wdisp/Makefile
                 src/include/ngspice/Makefile
                 src/include/cppduals/duals/Makefile
                 src/maths/Makefile
                 src/maths/cmaths/Makefile
                 src/maths/fft/Makefile
                 src/maths/misc/Makefile
                 src/maths/ni/Makefile
                 src/maths/deriv/Makefile
                 src/maths/poly/Makefile
                 src/maths/sparse/Makefile
                 src/maths/dense/Makefile
                 src/maths/KLU/Makefile
                 src/misc/Makefile
                 src/xspice/Makefile
                 src/xspice/cm/Makefile
                 src/xspice/cmpp/Makefile
                 src/xspice/icm/makedefs
                 src/xspice/icm/GNUmakefile
                 src/xspice/mif/Makefile
                 src/xspice/evt/Makefile
                 src/xspice/enh/Makefile
                 src/xspice/idn/Makefile
                 src/xspice/verilog/Makefile
                 src/xspice/vhdl/Makefile
                 src/osdi/Makefile
                 tests/Makefile
                 tests/bsim1/Makefile
                 tests/bsim2/Makefile
                 tests/bsim3/Makefile
                 tests/bsim3soidd/Makefile
                 tests/bsim3soifd/Makefile
                 tests/bsim3soipd/Makefile
                 tests/bsim4/Makefile
                 tests/bsimsoi/Makefile
                 tests/filters/Makefile
                 tests/general/Makefile
                 tests/hfet/Makefile
                 tests/hicum2/Makefile
                 tests/hisim/Makefile
                 tests/hisimhv1/Makefile
                 tests/hisimhv2/Makefile
                 tests/jfet/Makefile
                 tests/mes/Makefile
                 tests/mesa/Makefile
                 tests/mos6/Makefile
                 tests/polezero/Makefile
                 tests/regression/Makefile
                 tests/regression/subckt-processing/Makefile
                 tests/regression/lib-processing/Makefile
                 tests/regression/parser/Makefile
                 tests/regression/func/Makefile
                 tests/regression/model/Makefile
                 tests/regression/misc/Makefile
                 tests/regression/sens/Makefile
                 tests/regression/temper/Makefile
                 tests/regression/pipe/Makefile
                 tests/regression/pz/Makefile
                 tests/sensitivity/Makefile
                 tests/transient/Makefile
                 tests/transmission/Makefile
                 tests/xspice/Makefile
                 tests/xspice/digital/Makefile
                 tests/xspice/digital/spinit
                 tests/resistance/Makefile
                 tests/vbic/Makefile])

AM_CONDITIONAL([CROSS_COMPILING], [test "x$cross_compiling" = xyes])

if test "x$cross_compiling" = xyes; then
   AC_CONFIG_COMMANDS([mkdir], [$MKDIR_P src/xspice/cmpp/build])
   AC_SUBST([CMPP], ['$(top_builddir)/src/xspice/cmpp/build/cmpp$(BUILD_EXEEXT)'])
else
   AC_SUBST([CMPP], ['$(top_builddir)/src/xspice/cmpp/cmpp$(EXEEXT)'])
fi

# See https://github.com/kimwalisch/primesieve/issues/16
# Silence warning: ar: 'u' modifier ignored since 'D' is the default
AC_SUBST(AR_FLAGS, [cr])


AC_OUTPUT

cat <<EOF

=========================================================================
  ngspice opt/universal 3-Layer Build Configuration Summary
=========================================================================
  Host / Subsystems     : $host (target_cpu=$ng_target_cpu KLU=$ng_have_klu OpenMP=$ng_have_omp XSPICE=$ng_have_xspice)
  Layer 2 Platform      : $ng_platform ($ng_platform_macro, libhwloc=$ng_have_hwloc)
  Layer 1 Core ARCH_*   :$ng_arch_list
  Layer 1 Accelerators  : SME2=$ng_accel_sme2 Metal4=$ng_accel_metal4 CUDA=$ng_accel_cuda
  Layer 3 NGSPICE_OPT_* :
    general=$ng_opt_general  simd=$ng_opt_simd  exp_fast=$ng_opt_exp_fast  spectre=$ng_opt_spectre  nglib_cache=$ng_opt_nglib_cache
    bsim4_lut=$ng_opt_bsim4_lut  bsim4_fp32=$ng_opt_bsim4_fp32  bsim4_mrlatent=$ng_opt_bsim4_mrlatent  bsim4_omp_gather=$ng_opt_bsim4_omp_gather
    fast_devices=$ng_opt_fast_devices  ac_batch=$ng_opt_ac_batch  fast_tran=$ng_opt_fast_tran  sparse_flat=$ng_opt_sparse_flat
    klu_par=$ng_opt_klu_par  klu_jit=$ng_opt_klu_jit  klu_dd=$ng_opt_klu_dd  klu_dense_tail=$ng_opt_klu_dense_tail  klu_gpu_offload=$ng_opt_klu_gpu_offload
    pvt_vm=$ng_opt_pvt_vm  par_foreach=$ng_opt_par_foreach  parareal=$ng_opt_parareal  mna_compiler=$ng_opt_mna_compiler  msd_liberty=$ng_opt_msd_liberty
    topology_affinity=$ng_opt_topology_affinity
=========================================================================
EOF
