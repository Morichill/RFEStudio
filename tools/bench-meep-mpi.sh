#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update -qq
packages=(libfftw3-dev libgsl-dev liblapack-dev gfortran swig autoconf automake libtool autoconf-archive)
hdf5=(--without-hdf5)
if [ "${1:-}" = --checkpoint ]; then
  packages+=(libhdf5-dev zstd)
  hdf5=()
fi
sudo apt-get install -y --no-install-recommends "${packages[@]}"
python3 -m venv "$RUNNER_TEMP/rfe-venv"
source "$RUNNER_TEMP/rfe-venv/bin/activate"
python -m pip install 'numpy>=2,<3' scipy matplotlib h5py mpi4py mpich
export RFE_MEEP_SRC="$RUNNER_TEMP/meep-source"
mkdir "$RFE_MEEP_SRC"
python - <<'PY'
import hashlib, json, os, tarfile, urllib.request
from pathlib import Path
lock = json.loads(Path('tools/native-lock.json').read_text())
release = ('https://github.com/NanoComp/meep/releases/download/v1.36.0/meep-1.36.0.tar.gz',
           '03543a1c042fcb961d93441e1fc7be890348102cf27b8eccf3485ed55614204b')
target = Path(os.environ['RFE_MEEP_SRC'])
for url, digest in (release, lock['libctl.tar.gz'], lock['meep.tar.gz']):
    archive = target / url.rsplit('/', 1)[-1]
    urllib.request.urlretrieve(url, archive)
    with archive.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest
    with tarfile.open(archive) as source:
        source.extractall(target, filter='data')
PY
prefix="$RUNNER_TEMP/rfe-native"
cd "$RFE_MEEP_SRC/libctl-4.7.1"
CFLAGS="-O2 -fPIC" ./configure --prefix="$prefix" --without-guile
make -j4
make install
cd "$RFE_MEEP_SRC/meep-1.36.0"
cp "$RFE_MEEP_SRC/pymeep-1.36.0/python/"{numpy,vec,mpb}.i python/
if [ "${1:-}" = --checkpoint ]; then
  python - <<'PY'
from pathlib import Path
path = Path('src/fields_dump.cpp')
code = path.read_text()
old = 'false /* single_precision */'
assert code.count(old) == 1
path.write_text(code.replace(old, 'sizeof(realnum) == sizeof(float)'))
PY
fi
python - <<'PY'
from pathlib import Path
source = Path('python/meep.i')
wrapper = source.read_text()
assert '%module meep' in wrapper
source.write_text(wrapper.replace('%module meep', '%module meep\n%ignore meep::fields::populate_maxwell_dielectric;', 1))
PY
native_arch=-march=x86-64-v3
if [ "$(uname -m)" = aarch64 ]; then native_arch=-mcpu=native; fi
CC=mpicc CXX=mpicxx CXXFLAGS="-O3 $native_arch -ffp-contract=off" \
  CPPFLAGS="-I$prefix/include" LDFLAGS="-L$prefix/lib" LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}" \
  PYTHON="$(command -v python)" ./configure --prefix="$prefix" --with-libctl="$prefix/share/libctl" \
  --enable-maintainer-mode --enable-single --with-mpi --without-scheme "${hdf5[@]}"
make -j4
make install
wrapper="$(find "$prefix" -path '*/meep/_meep*.so' -print -quit)"
test -f "$wrapper"
echo "PYTHONPATH=$(dirname "$(dirname "$wrapper")")" >> "$GITHUB_ENV"
echo "LD_LIBRARY_PATH=$prefix/lib:${LD_LIBRARY_PATH:-}" >> "$GITHUB_ENV"
echo "$RUNNER_TEMP/rfe-venv/bin" >> "$GITHUB_PATH"
