#ifndef BB_RUNTIME_LUA_NATIVE_H
#define BB_RUNTIME_LUA_NATIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Installs the native HKS 5.1 vm_execute replacement (0x2ba84a0, 33052 B).
 * Enabled by default; set BB_LUA_NATIVE=0 to leave execution to the guest. */
void runtime_lua_native_load(uint64_t image_base);
void runtime_lua_native_report(void);

#ifdef __cplusplus
}
#endif

#endif /* BB_RUNTIME_LUA_NATIVE_H */
