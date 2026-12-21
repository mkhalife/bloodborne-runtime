#!/usr/bin/env bash
# iOS proof of concept (branch ios-poc): the runtime (loader, system libraries, bbcpu, LibAtrac9)
# for arm64 iPhones as out/ios/libbbios.a; BB_IOS_GPU=0 adds ios/bbgpu_stub.c in place of the GPU
# library (milestone P1, --cpu-only). bb-probe's main becomes bb_probe_main, called by ios/app_main.c.
# Needs scripts/ios/build-deps.sh first.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
cc=(xcrun -sdk iphoneos clang -target arm64-apple-ios18.0)
deps=deps/ios-arm64
obj=out/ios/core
rm -rf out/ios/core && mkdir -p out/ios/core
python3 tools/gen_mod_layout.py scripts/mod_layout.json -o out/ios/core/mod_layout.inc
compile() { # compile SOURCE FLAGS...: one object in $obj
    local source=$1; shift
    "${cc[@]}" "$@" -c "$source" -o "$obj/$(basename "$source").o"
}
stub=(); [[ ${BB_IOS_GPU:-1} == 0 ]] && stub=(ios/bbgpu_stub.c)
for source in src/probe.c src/runtime*.c src/platform.c src/vulkan_smoke.c "${stub[@]}"; do
    compile "$source" -std=c11 -march=armv8.4-a -O2 -g -Wall -Wextra -Werror -Wno-unknown-warning-option \
        -Wno-unused-but-set-global -pthread -Dmain=bb_probe_main -I"$deps/include" -I. -Isrc -Iout/ios/core -Ibbcpu/src -Irecomp/src
done
for source in bbcpu/src/cpu/*.c bbcpu/src/cpu/hostcall.S; do
    compile "$source" -std=gnu11 -march=armv8.4-a -O2 -g -Wall -Wextra -Werror -Wno-unused-parameter -I"$deps/include"
done
rm -rf out/ios/libatrac9 && mkdir -p out/ios/libatrac9
cp -R third_party/LibAtrac9/C out/ios/libatrac9/C
patch -p1 -s -d out/ios/libatrac9 < patches/libatrac9-duo.patch
for source in out/ios/libatrac9/C/src/*.c; do compile "$source" -std=c99 -O2 -g -w; done
rm -f out/ios/libbbios.a
libtool -static -o out/ios/libbbios.a "$obj"/*.o "$deps/lib/libZydis.a" "$deps/lib/libZycore.a" 2>/dev/null
echo out/ios/libbbios.a
