#!/usr/bin/env bash
# iOS proof of concept (branch ios-poc): the recompiled library for iPhones, from the C that
# recomp/tools/recomp/recomp.sh generated from the player's own eboot.bin (recomp/out/recomp/gen).
# Same flags as the macOS library; -Wl,-x strips local symbols on iOS release builds (keep an
# unstripped macOS copy for symbolication). The result, out/ios/librecomp.dylib (or BB_RECOMP_OUT),
# stays on this Mac and in the player's own app build. It is never committed.
# Optional env vars: BB_RECOMP_GEN, BB_IOS_DEPS, BB_RECOMP_OUT, BB_RECOMP_PGO=off|use,
# BB_RECOMP_PGO_DATA (profile .profdata), BB_RECOMP_ORDER_FILE (Mach-O order file).
set -euo pipefail
resolve_path() {
    python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}
pgo_mode=${BB_RECOMP_PGO:-}
pgo_data=${BB_RECOMP_PGO_DATA:-}
order_file=${BB_RECOMP_ORDER_FILE:-}
out_lib=${BB_RECOMP_OUT:-}
if [[ -z $pgo_mode && -n $pgo_data ]]; then pgo_mode=use; fi
case "$pgo_mode" in
    ''|0|off|none) pgo_mode=''; pgo_data='' ;;
    use) ;;
    generate) echo "iOS recomp.sh: BB_RECOMP_PGO=generate is not supported on iOS (collect on macOS)" >&2; exit 1 ;;
    *) echo "iOS recomp.sh: invalid BB_RECOMP_PGO=$pgo_mode (expected use, off, or unset)" >&2; exit 1 ;;
esac
if [[ $pgo_mode == use ]]; then
    [[ -n $pgo_data ]] || { echo "BB_RECOMP_PGO=use requires BB_RECOMP_PGO_DATA=<profdata>" >&2; exit 1; }
    pgo_data=$(resolve_path "$pgo_data")
    [[ -f $pgo_data ]] || { echo "BB_RECOMP_PGO_DATA not found: $pgo_data" >&2; exit 1; }
fi
if [[ -n $order_file ]]; then
    order_file=$(resolve_path "$order_file")
    [[ -f $order_file ]] || { echo "BB_RECOMP_ORDER_FILE not found: $order_file" >&2; exit 1; }
fi
if [[ -n $out_lib ]]; then out_lib=$(resolve_path "$out_lib"); fi
cd "$(dirname "$0")/../.."
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
gen=${BB_RECOMP_GEN:-recomp/out/recomp/gen} # BB_RECOMP_GEN: another generated tree
ios_deps=${BB_IOS_DEPS:-deps/ios-arm64}
ios_cpu="${BB_IOS_CPU:-apple-a15}"
cpu_cflags=()
if [[ $ios_cpu != none ]]; then
    cpu_cflags+=(-mcpu="$ios_cpu")
fi
out=out/ios/recomp
pgo_cflags=()
pgo_ldflags=()
if [[ -n $pgo_data ]]; then
    out=out/ios/recomp-pgo
    pgo_cflags+=(-fprofile-use="$pgo_data")
fi
if [[ -n $order_file ]]; then
    pgo_ldflags+=(-Xlinker -order_file -Xlinker "$order_file")
fi
[[ -n $(find "$gen" -maxdepth 1 -name 'recomp*.c' -print -quit) ]] ||
    { echo "No generated C in $gen: run recomp/tools/recomp/recomp.sh first" >&2; exit 1; }
mkdir -p "$out/$gen" # objects at $out/<source path>.o
if [[ -n $pgo_data ]]; then
    pgo_sha=$(shasum -a 256 "$pgo_data" | awk '{print $1}')
    stamp="use|sha=$pgo_sha|deps=$ios_deps|cpu=$ios_cpu"
    if [[ ! -f $out/.pgo_stamp || $(cat "$out/.pgo_stamp") != "$stamp" ]]; then
        rm -f "$out/$gen"/recomp*.c.o
        printf '%s\n' "$stamp" > "$out/.pgo_stamp"
    fi
fi
clang=(xcrun -sdk iphoneos clang -target arm64-apple-ios18.0)
# Only files newer than their object are compiled again. Floating point as on x86: no fused
# multiply-add.
changed=()
for f in "$gen"/recomp*.c; do
    o=$out/$f.o
    [[ -e $o && $o -nt $f && $o -nt bbcpu/src/recomp/rc.h && $o -nt bbcpu/src/cpu/cpu.h ]] || changed+=("$f")
done
echo "${#changed[@]} files to compile"
if (( ${#changed[@]} > 0 )); then
    printf '%s\n' "${changed[@]}" | xargs -P "$(sysctl -n hw.ncpu)" -I{} "${clang[@]}" -march=armv8.4-a "${cpu_cflags[@]+"${cpu_cflags[@]}"}" -O2 -std=gnu11 \
        -w -ffp-contract=off -fno-strict-aliasing -fno-stack-protector -fvisibility=hidden "${pgo_cflags[@]+"${pgo_cflags[@]}"}" \
        -I"$ios_deps/include" -Ibbcpu/src -c {} -o "$out/{}.o" || true
    for f in "${changed[@]}"; do [[ -e $out/$f.o && $out/$f.o -nt $f ]] || { echo "failed: $f"; exit 1; }; done
fi
out_lib=${out_lib:-out/ios/librecomp.dylib}
mkdir -p "$(dirname "$out_lib")"
"${clang[@]}" -dynamiclib -Wl,-x "${pgo_ldflags[@]+"${pgo_ldflags[@]}"}" -install_name @rpath/librecomp.dylib "$out"/"$gen"/recomp*.o -o "$out_lib"
echo "$out_lib"
