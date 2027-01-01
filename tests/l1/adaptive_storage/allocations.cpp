// The operator new of the programs built from this folder: it fails where g_fail_at of storage_rig.hpp says. Each program needs this file, else the tests of failed allocations count none.
#include <cstdlib>
#include <cstring>
#include <new>
#ifdef __linux__
#include <dlfcn.h>
#include <execinfo.h>
#endif

#include "storage_rig.hpp"

#ifdef __linux__
/* On Linux this operator new also serves the shared libraries of the process, the OpenCL runtime too. A failure in there is not ours to repair (PoCL would keep the lock of its compiler for good). So only calls from the program itself count, and an allocation that such a library asks for, also through a function that it shares with the program, does not fail; the next one does. */
extern "C" char __executable_start, etext;
static bool in_program(const void* p) { return p >= &__executable_start && p < &etext; }
static bool below_a_library() {
    void* at[128];
    const int n = backtrace(at, 128);
    for (int i = 0; i < n; ++i) {
        Dl_info lib{};
        if (!in_program(at[i]) && dladdr(at[i], &lib) != 0 && std::strstr(lib.dli_fname, "libc.") == nullptr && std::strstr(lib.dli_fname, "libstdc++") == nullptr) return true;
    }
    return false;
}
#define COUNTS in_program(__builtin_return_address(0))
#else
static bool below_a_library() { return false; }
#define COUNTS true
#endif

void* operator new(std::size_t n) {
    if (COUNTS && ++adaptive_rig::g_allocations >= adaptive_rig::g_fail_at && adaptive_rig::g_fail_at != 0 && !below_a_library()) {
        adaptive_rig::g_fail_at = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n > 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
