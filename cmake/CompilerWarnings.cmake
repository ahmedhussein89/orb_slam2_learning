# The project's warning set, as one INTERFACE target: orb_slam2::warnings.
#
# Link it PRIVATE so the flags apply to your own sources and do not reach consumers:
#   target_link_libraries(my_target PRIVATE orb_slam2::warnings)
#
# Compilers: MSVC (cl), clang-cl, Clang (Linux) and GCC. clang-cl also reports MSVC, so the Clang check comes first.
# Set ORB_WARNINGS_AS_ERROR=ON to turn every warning into an error.
#
# Flag lists originally from
# https://github.com/lefticus/cppbestpractices/blob/master/02-Use_the_Tools_Available.md

set(ORB_MSVC_WARNINGS
    /W4 # Baseline reasonable warnings
    /w14242 # 'identifier': conversion from 'type1' to 'type2', possible loss of data
    /w14254 # 'operator': conversion from 'type1:field_bits' to 'type2:field_bits', possible loss of data
    /w14263 # 'function': member function does not override any base class virtual member function
    /w14265 # 'classname': class has virtual functions, but destructor is not virtual instances of this class may not be
            # destructed correctly
    /w14287 # 'operator': unsigned/negative constant mismatch
    /we4289 # nonstandard extension used: 'variable': loop control variable declared in the for-loop is used outside the
            # for-loop scope
    /w14296 # 'operator': expression is always 'boolean_value'
    /w14311 # 'variable': pointer truncation from 'type1' to 'type2'
    /w14545 # expression before comma evaluates to a function which is missing an argument list
    /w14546 # function call before comma missing argument list
    /w14547 # 'operator': operator before comma has no effect; expected operator with side-effect
    /w14549 # 'operator': operator before comma has no effect; did you intend 'operator'?
    /w14555 # expression has no effect; expected expression with side- effect
    /w14619 # pragma warning: there is no warning number 'number'
    /w14640 # Enable warning on thread un-safe static member initialization
    /w14826 # Conversion from 'type1' to 'type2' is sign-extended. This may cause unexpected runtime behavior.
    /w14905 # wide string literal cast to 'LPSTR'
    /w14906 # string literal cast to 'LPWSTR'
    /w14928 # illegal copy-initialization; more than one user-defined conversion has been implicitly applied
    /permissive- # standards conformance mode for MSVC compiler.
    /Zc:preprocessor # to use __VA_OPT__ in macros
)

# Shared by GCC and Clang. -Wall and -Wextra are added per compiler: clang-cl reads -Wall as /Wall (-Weverything).
set(ORB_COMMON_WARNINGS
    -Wpedantic # warn if non-standard C++ is used
    -Wshadow # warn the user if a variable declaration shadows one from a parent context
    -Wnon-virtual-dtor # warn if a class with virtual functions has a non-virtual destructor (hard-to-track memory errors)
    -Wold-style-cast # warn for c-style casts
    -Wcast-align # warn for potential performance problem casts
    -Wunused # warn on anything being unused
    -Wno-overloaded-virtual
    -Wconversion # warn on type conversions that may lose data
    -Wsign-conversion # warn on sign conversions
    -Wnull-dereference # warn if a null dereference is detected
    -Wdouble-promotion # warn if float is implicit promoted to double
    -Wformat=2 # warn on security issues around functions that format output (ie printf)
    -Wimplicit-fallthrough # warn on statements that fallthrough without an explicit annotation
)

# Clang-only additions. Only flags that every supported Clang (18+) knows: an unknown -W flag fails -Werror.
set(ORB_CLANG_SPECIFIC_WARNINGS
    -Wcall-to-pure-virtual-from-ctor-dtor
    -Wcalled-once-parameter
    -Wcast-function-type
    -Wcast-qual
    -Wint-to-pointer-cast
    -Wunreachable-code
    -Wuninitialized
    -Wthread-safety
    -Wswitch)

set(ORB_CLANG_WARNINGS
    -Wall
    -Wextra
    ${ORB_COMMON_WARNINGS}
    ${ORB_CLANG_SPECIFIC_WARNINGS}
    -fcolor-diagnostics)

# clang-cl: /W4 is its MSVC-style level 4 (close to -Wall -Wextra); -Wall there would enable -Weverything.
set(ORB_CLANG_CL_WARNINGS
    /W4
    ${ORB_COMMON_WARNINGS}
    ${ORB_CLANG_SPECIFIC_WARNINGS}
    -fcolor-diagnostics)

set(ORB_GCC_WARNINGS
    -Wall
    -Wextra
    ${ORB_COMMON_WARNINGS}
    -Wmisleading-indentation # warn if indentation implies blocks where blocks do not exist
    -Wduplicated-cond # warn if if / else chain has duplicated conditions
    -Wduplicated-branches # warn if if / else branches have duplicated code
    -Wlogical-op # warn about logical operations being used where bitwise were probably wanted
    -Wuseless-cast # warn if you perform a cast to the same type
    -Wundef
    -Wformat-truncation
    -fdiagnostics-color=always)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(MSVC)  # clang-cl also reports MSVC; it takes the MSVC-style driver flags
    set(ORB_WARNINGS ${ORB_CLANG_CL_WARNINGS})
  else()
    set(ORB_WARNINGS ${ORB_CLANG_WARNINGS})
  endif()
  set(_orb_werror -Werror)
elseif(MSVC)
  set(ORB_WARNINGS ${ORB_MSVC_WARNINGS})
  set(_orb_werror /WX)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(ORB_WARNINGS ${ORB_GCC_WARNINGS})
  set(_orb_werror -Werror)
else()
  message(AUTHOR_WARNING "No compiler warnings set for CXX compiler: '${CMAKE_CXX_COMPILER_ID}'")
  set(ORB_WARNINGS "")
  set(_orb_werror "")
endif()

option(ORB_WARNINGS_AS_ERROR "Treat compiler warnings as errors" OFF)
if(ORB_WARNINGS_AS_ERROR)
  list(APPEND ORB_WARNINGS ${_orb_werror})
endif()

add_library(orb_slam2_warnings INTERFACE)
add_library(orb_slam2::warnings ALIAS orb_slam2_warnings)

if(ORB_WARNINGS)
  target_compile_options(orb_slam2_warnings INTERFACE ${ORB_WARNINGS})
endif()
