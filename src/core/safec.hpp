#pragma once

// Safe C++ checker escape hatch. ORB_UNSAFE lifts the checker's rules for one class, function or member whose body
// the checker cannot follow (std::mutex fields, condition variables, address-of in slot maps). The checker defines
// __SAFE_CXX__ and its own `__unsafe`; every other compiler (gcc, clang, MSVC) sees an empty macro.
// Put it right after `class`/`struct` or at the start of a declaration: `ORB_UNSAFE void f();`, `class ORB_UNSAFE C`.
#ifdef __SAFE_CXX__
#define ORB_UNSAFE __unsafe
#else
#define ORB_UNSAFE
#endif

// Marks the object a function's result borrows from (after the parameter list, as `T* get(Id id) ORB_LIFETIMEBOUND`).
// Clang's lifetimebound attribute; other compilers see nothing.
#if defined(__clang__) && defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::lifetimebound)
#define ORB_LIFETIMEBOUND [[clang::lifetimebound]]
#endif
#endif
#ifndef ORB_LIFETIMEBOUND
#define ORB_LIFETIMEBOUND
#endif
