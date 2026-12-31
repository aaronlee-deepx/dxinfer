#!/usr/bin/env bash
# get-sdk.sh VERSION : installs DEEPX's runtime package (dx_rt) from its public repository to /usr/local.
# For build machines without an NPU: headers and library only, no driver or firmware.
#
# The package contains the ONNX Runtime library that dx_rt was linked with, but not its headers. clip_events uses
# ONNX Runtime too, and a Linux program can only load one copy: so the headers of exactly that version are added.
set -euo pipefail
version="${1:?usage: get-sdk.sh VERSION, for example 3.5.0}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "not a version: $version" >&2; exit 2; }
deb="libdxrt-bin_${version}_amd64.deb"
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
curl -fL --retry 3 -o "$dir/$deb" "https://raw.githubusercontent.com/DEEPX-AI/dx_rt/v${version}/release/${version}/${deb}"
dpkg-deb -x "$dir/$deb" "$dir/root"   # unpack only: the package's install scripts set up a service
ort="$(find "$dir/root/usr/local/lib" -name 'libonnxruntime.so.*.*.*' -printf '%f\n' | sed 's/^libonnxruntime\.so\.//' | head -1)"
if [ -z "$ort" ]; then   # not part of this package: take library and headers of the version used on Windows
    ort=1.20.1
fi
curl -fL --retry 3 "https://github.com/microsoft/onnxruntime/releases/download/v${ort}/onnxruntime-linux-x64-${ort}.tgz" | tar xz -C "$dir"
mkdir -p "$dir/root/usr/local/include/onnxruntime"
cp "$dir/onnxruntime-linux-x64-${ort}/include/"*.h "$dir/root/usr/local/include/onnxruntime/"
cp -an "$dir/onnxruntime-linux-x64-${ort}/lib/"libonnxruntime.so* "$dir/root/usr/local/lib/"
echo "dx_rt $version, ONNX Runtime $ort"
sudo cp -a "$dir/root/usr/local/." /usr/local/
sudo ldconfig
