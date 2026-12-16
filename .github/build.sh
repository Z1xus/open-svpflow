#!/usr/bin/env bash
set -euo pipefail

target="${1:?target is required}"
output="${2:-dist}"
zig_version=0.16.0
zig_package=70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00
zigbuild_version=v0.23.4
zigbuild_package=6b69963040818ca1ef573d8135a95aa902e17cf7f873c32c6426642dadfe7f59
xwin_version=v0.23.1
xwin_package=c492c6dfb7e5ac0eee586b796e0fc950ba13077e7f0bbb046f445d71790d5360
libsystem_version=0.15.2
libsystem_package=4f96f1402e1950b1764ac6accd0d2b9c1ca197b7783caae5e838fd0a4b474028

root="$(pwd -P)"
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
work="$root/target/ci"
if command -v cygpath > /dev/null 2>&1; then
  root="$(cygpath -m "$root")"
  cargo_home="$(cygpath -m "$cargo_home")"
  work="$(cygpath -m "$work")"
fi
mkdir -p "$work"
sha() { sha256sum "$@" 2> /dev/null || shasum -a 256 "$@"; }
check() {
  if [[ "$(sha "$1" | cut -d' ' -f1)" != "$2" ]]; then
    echo "$1 does not have the pinned hash" >&2
    exit 1
  fi
}
unpack() {
  curl -fsSL "$1" -o "$work/download"
  check "$work/download" "$2"
  tar -xf "$work/download" -C "$work"
  rm "$work/download"
}

flags=("--remap-path-prefix=$root=/src" "--remap-path-prefix=$cargo_home=/cargo")
if rustc -vV | grep -q 'nightly'; then
  flags+=(-Z threads=0)
fi
if [[ "$target" == x86_64-* ]]; then
  flags+=(-C target-cpu=x86-64-v3)
fi
if [[ "$target" == *-windows-msvc ]]; then
  flags+=(-C target-feature=+crt-static)
fi

build=(cargo build)
cargo_target="$target"
if [[ "$(uname -s)" == Linux ]]; then
  case "$target" in
    x86_64-unknown-linux-gnu | aarch64-unknown-linux-gnu)
      if ! command -v zig > /dev/null 2>&1; then
        zig_dir="$work/zig-x86_64-linux-$zig_version"
        [[ -x "$zig_dir/zig" ]] || unpack "https://ziglang.org/download/$zig_version/zig-x86_64-linux-$zig_version.tar.xz" "$zig_package"
        export PATH="$zig_dir:$PATH"
      fi
      if ! command -v cargo-zigbuild > /dev/null 2>&1; then
        zigbuild="$work/cargo-zigbuild-x86_64-unknown-linux-gnu"
        [[ -d "$zigbuild" ]] || unpack "https://github.com/rust-cross/cargo-zigbuild/releases/download/$zigbuild_version/cargo-zigbuild-x86_64-unknown-linux-gnu.tar.xz" "$zigbuild_package"
        export PATH="$zigbuild:$PATH"
      fi
      build=(cargo zigbuild)
      cargo_target="$target.2.34"
      ;;
    x86_64-pc-windows-msvc)
      if ! command -v cargo-xwin > /dev/null 2>&1; then
        xwin="$work/cargo-xwin"
        if [[ ! -x "$xwin/cargo-xwin" ]]; then
          mkdir -p "$xwin"
          curl -fsSL "https://github.com/rust-cross/cargo-xwin/releases/download/$xwin_version/cargo-xwin-$xwin_version.x86_64-unknown-linux-musl.tar.gz" -o "$work/download"
          check "$work/download" "$xwin_package"
          tar -xzf "$work/download" -C "$xwin"
          rm "$work/download"
        fi
        export PATH="$xwin:$PATH"
      fi
      export XWIN_CACHE_DIR="${XWIN_CACHE_DIR:-$work/xwin}"
      ;;
    aarch64-apple-darwin | x86_64-apple-darwin)
      syslib="$work/macos-syslib"
      if [[ ! -f "$syslib/libSystem.tbd" ]]; then
        mkdir -p "$syslib"
        curl -fsSL "https://raw.githubusercontent.com/ziglang/zig/$libsystem_version/lib/libc/darwin/libSystem.tbd" -o "$syslib/libSystem.tbd"
        check "$syslib/libSystem.tbd" "$libsystem_package"
        ln -sf libSystem.tbd "$syslib/libc.tbd"
        ln -sf libSystem.tbd "$syslib/libm.tbd"
      fi
      flags+=(
        -C linker=clang
        -C "link-arg=--target=$target"
        -C link-arg=-fuse-ld=lld
        -C "link-arg=-L$syslib"
        -C 'link-arg=-Wl,-platform_version,macos,11.0,11.0'
      )
      ;;
  esac
elif [[ "$target" == x86_64-pc-windows-msvc ]]; then
  msvc_bin="$(cygpath -u "${VCToolsInstallDir:?Windows build tools are not initialized}")/bin/Hostx64/x64"
  test -f "$msvc_bin/link.exe"
  export PATH="$msvc_bin:$PATH"
  CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$(cygpath -m "$msvc_bin/link.exe")"
  export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER
fi

if [[ "$target" == x86_64-pc-windows-msvc && "$(uname -s)" == Linux ]]; then
  rustup target add "$target"
  eval "$(cargo xwin env --target "$target")"
  export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="$CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS ${flags[*]}"
  unset CARGO_ENCODED_RUSTFLAGS
else
  printf -v CARGO_ENCODED_RUSTFLAGS '%s\x1f' "${flags[@]}"
  export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS%$'\x1f'}"
fi
unset RUSTFLAGS
export CARGO_INCREMENTAL=0
SOURCE_DATE_EPOCH="$(git -c safe.directory="$root" show -s --format=%ct HEAD)"
export SOURCE_DATE_EPOCH
export MACOSX_DEPLOYMENT_TARGET=11.0
export TZ=UTC
export LC_ALL=C

if [[ "$(rustc -vV | awk '/^host:/ {print $2}')" != "$target" ]]; then
  rustup target add "$target"
fi
packages=(-p svpflow1 -p svpflow2 -p svpflow-capi)
"${build[@]}" --release --locked --target "$cargo_target" "${packages[@]}"

case "$target" in
  *-windows-msvc) prefix='' ext=dll ;;
  *-apple-darwin) prefix=lib ext=dylib ;;
  *-linux-gnu) prefix=lib ext=so ;;
  *) exit 1 ;;
esac
mkdir -p "$output"
cp target/"$target"/release/"$prefix"{open_svpflow,svpflow1_vs,svpflow2_vs}."$ext" "$output/"
cp LICENSE crates/svpflow-capi/include/open_svpflow.h "$output/"
cargo tree --locked --target "$target" -e normal,build --prefix none --format '{p}' "${packages[@]}" \
  | awk 'NF == 2 { print $1 "-" substr($2, 2) }' | sort -u | while read -r crate; do
    for file in "$cargo_home"/registry/src/*/"$crate"/LICENSE* "$cargo_home"/registry/src/*/"$crate"/license*; do
      [[ -f "$file" ]] || continue
      printf '%s\n\n' "$crate"
      cat "$file"
      printf '\n\n'
    done
  done > "$output/CRATES.txt"
{
  echo "Commit: $(git -c safe.directory="$root" rev-parse HEAD)"
  echo "Target: $target"
  rustc -Vv
} > "$output/BUILD.txt"
