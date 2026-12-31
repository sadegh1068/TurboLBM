// The operator new of the programs built from this folder: it fails where g_fail_at of storage_rig.hpp says. Each program needs this file, else the tests of failed allocations count none.
#include <cstdlib>
#include <new>

#include "storage_rig.hpp"

void* operator new(std::size_t n) {
    if (++adaptive_rig::g_allocations == adaptive_rig::g_fail_at) {
        adaptive_rig::g_fail_at = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n > 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
