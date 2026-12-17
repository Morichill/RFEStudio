#!/usr/bin/env bash
# Linux x86_64 with user namespaces. Only run with a trusted rootfs.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
tar --no-same-owner -xzf platform/amd64/OpticsRuntime.tar.gz -C "$root"
cp -a app docs examples "$root/"
export HOME=/home/optics LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPTICS_HOME=/tmp/rfe-tests
unshare -Ur chroot "$root" /usr/bin/python3 -u -c 'import sys; sys.path.insert(0,"/app");import server; r=server.api("selftest",{});print(r["log"]);print("SUCCESS",r["ok"],r["count"]);sys.exit(0 if r["ok"] else 1)'
