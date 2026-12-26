"""Build serial PyMeep for Windows using LLVM-MinGW."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out/deps"
DEPS = ROOT / "out/native-build"
LLVM = DEPS / "llvm-mingw-20261215-ucrt-x86_64/bin"
MEEP = DEPS / "pymeep-1.36.0"
CTL = DEPS / "libctl-4.7.1"
SWIG = DEPS / "swig/swig/data"
CONFIG = """#define MEEP_SINGLE 0
#define HAVE_SYS_TIME_H 1
#define HAVE_GETTIMEOFDAY 1
#define HAVE_JN 1
#define jn _jn
#define yn _yn
#define restrict __restrict
#define F77_FUNC(name, NAME) name ## _
#define HAVE_LIBCTL_QUIET 1
#define HAVE_CTL_PRINTF_CALLBACK 1
#define HAVE_MAKE_MESH_WITH_CENTER 1
#define PACKAGE_VERSION "1.36.0"
#define VERSION "1.36.0"
"""


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(arches, offline):
    CACHE.mkdir(parents=True, exist_ok=True)
    DEPS.mkdir(exist_ok=True)
    lock = json.loads(Path(__file__).with_name("native-lock.json").read_text())
    for name, (url, digest) in lock.items():
        arch = name[:5]
        if arch in ("amd64", "arm64") and arch not in arches:
            continue
        path = CACHE / name
        if not path.exists() and not offline:
            temp = path.with_suffix(".part")
            run("curl.exe", "--retry", "3", "-fsSL", url, "-o", temp)
            temp.replace(path)
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or invalid dependency: {path}")
        if name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                archive.extractall(DEPS, filter="data")
        elif name == "mt19937ar.c":
            shutil.copyfile(path, DEPS/name)
        elif name == "llvm.zip":
            with zipfile.ZipFile(path) as archive:
                archive.extractall(DEPS)
        elif name.endswith(".whl"):
            with zipfile.ZipFile(path) as archive:
                archive.extractall(DEPS/"swig" if name == "swig.whl" else DEPS/arch/"pkgs")
        elif name.endswith(".nuget"):
            with zipfile.ZipFile(path) as archive:
                archive.extractall(DEPS/arch, [p for p in archive.namelist()
                                              if p.startswith(("tools/include/", "tools/libs/"))])


def build_directory(arch, single, mpi=False):
    name = "build-single" if single else "build"
    return DEPS / arch / (name+"-mpi" if mpi else name)


def compile_meep(arch, single=False, jobs=6, msmpi=None):
    target = {"amd64": "x86_64", "arm64": "aarch64"}[arch]
    dep = DEPS / arch
    obj = build_directory(arch, single, msmpi is not None)
    obj.mkdir(exist_ok=True)
    src, py = MEEP / "src", MEEP / "python"
    inc = [obj, src, src/"support", py, CTL/"src", CTL/"utils", dep/"tools/include",
           dep/"pkgs/numpy/_core/include"]
    includes = ["-I" + str(p) for p in inc]
    precision = f"#define MEEP_SINGLE {int(single)}"
    config = CONFIG.replace("#define MEEP_SINGLE 0", precision)
    libraries = [dep/"tools/libs/python313.lib"]
    if msmpi is not None:
        config += "#define HAVE_MPI 1\n"
        includes.append("-I"+str(msmpi))
        library = obj/"libmsmpi.dll.a"
        run(LLVM/"llvm-dlltool.exe", "-m", "i386:x86-64", "-d", msmpi/"msmpi.def", "-l", library)
        libraries.append(library)
    (obj/"config.h").write_text(config)
    (obj/"meep").mkdir(exist_ok=True)
    (obj/"meep/meep-config.h").write_text(precision + "\n")

    # Generate the same quadrature table and contiguous loops as src/Makefile.am.
    run(LLVM/"clang++.exe", "-static", src/"sphere-quad.cpp", "-o", obj/"quad.exe")
    with (obj/"sphere-quad.h").open("wb") as out:
        run(obj/"quad.exe", stdout=out)
    stride = (src/"step_generic.cpp").read_text(encoding="utf8").replace("LOOP_OVER", "S1LOOP_OVER")
    for func in ("step_curl", "step_update_EDHB", "step_beta", "step_bfast"):
        stride = stride.replace(func, func+"_stride1")
    (obj/"stride.cpp").write_text(stride, encoding="utf8")
    wrapper = obj/"wrapper.cpp"
    # The upstream interface exports a method defined only when linked to MPB.
    interface = (py/"meep.i").read_text(encoding="utf8")
    (obj/"meep.i").write_text(interface.replace("%module meep",
        "%module meep\n%ignore meep::fields::populate_maxwell_dielectric;"), encoding="utf8")
    run(SWIG/"bin/swig.exe", *includes, "-outdir", obj, "-c++", "-nofastunpack",
        "-python", "-o", wrapper, obj/"meep.i",
        env=dict(os.environ, SWIG_LIB=str(SWIG/"share/swig/4.3.1")))

    def compiler(cxx):
        return LLVM / (target + "-w64-mingw32-clang" + ("++" if cxx else "") + ".exe")

    def build(source):
        output = obj / (source.stem+".o")
        cxx = source.suffix == ".cpp"
        flags = ["-std=c++17"] if cxx else ["-DLIBCTLGEOM"]
        run(compiler(cxx), *flags, *includes, "-O2", "-DNDEBUG", "-DHAVE_CONFIG_H",
            "-c", source, "-o", output)
        return output

    sources = [wrapper, obj/"stride.cpp", DEPS/"mt19937ar.c",
               CTL/"utils/geom.c", CTL/"utils/geom-ctl-io.c", CTL/"src/ctl-math.c",
               CTL/"src/integrator.c"]
    sources += sorted(p for p in src.glob("*.cpp") if p.name != "sphere-quad.cpp")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = list(pool.map(build, sources))
    run(compiler(True), "-static", "-shared", "-s", *objects, *libraries, "-o", obj/"_meep.pyd")


def install_runtime(arch, dest, single=False, mpi=False):
    dep = DEPS / arch
    obj = build_directory(arch, single, mpi)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(CACHE / (arch+".zip")) as python:
        python.extractall(dest)
    # Isolated embedded Python ignores PYTHONPATH and the working directory.
    (dest/"python313._pth").write_text("python313.zip\n.\n../app\n")
    for package in ("numpy", "scipy"):
        for folder in (dep/"pkgs").glob(package+"*"):
            if folder.is_dir():
                shutil.copytree(folder, dest/folder.name,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
    package = dest/"meep"
    package.mkdir()
    shutil.copyfile(obj/"_meep.pyd", package/"_meep.pyd")
    # RFE plots in the browser. Keep this headless build independent of Matplotlib.
    init = (obj/"meep.py").read_text(encoding="utf8")
    start = init.index("from .visualization import (")
    end = init.index("from .verbosity_mgr import (", start)
    (package/"__init__.py").write_text(init[:start]+init[end:]+'\n__version__ = "1.36.0"\n',
                                        encoding="utf8")
    for module in ("geom", "simulation", "source", "verbosity_mgr"):
        code = (MEEP/"python"/(module+".py")).read_text(encoding="utf8")
        code = code.replace("from matplotlib.axes import Axes", "from typing import Any as Axes")
        (package/(module+".py")).write_text(code, encoding="utf8")
    for file, name in [(MEEP/"LICENSE", "MEEP-LICENSE"), (MEEP/"COPYRIGHT", "MEEP-COPYRIGHT"),
                       (CTL/"COPYING", "LIBCTL-COPYING"), (CTL/"COPYRIGHT", "LIBCTL-COPYRIGHT"),
                       (LLVM.parent/"LICENSE.TXT", "LLVM-LICENSE")]:
        shutil.copyfile(file, dest/(name+".txt"))
    sources = dest/"sources"
    sources.mkdir()
    for name in ("meep.tar.gz", "libctl.tar.gz", "mt19937ar.c"):
        shutil.copyfile(CACHE/name, sources/name)
    for name in ("native.py", "native-lock.json"):
        shutil.copyfile(ROOT/"tools"/name, sources/name)


def package_runtime(arch):
    archive = ROOT/"platform"/arch/"NativeRuntime.zip"
    with tempfile.TemporaryDirectory(dir=DEPS) as tmp:
        runtime = Path(tmp)/"runtime"
        install_runtime(arch, runtime)
        output = Path(tmp)/archive.name
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(runtime.rglob("*")):
                if path.is_file():
                    info = zipfile.ZipInfo(path.relative_to(runtime).as_posix())
                    z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        # A Windows TemporaryDirectory can have an owner-only ACL.
        staged = archive.with_suffix(".zip.part")
        shutil.copyfile(output, staged)
        staged.replace(archive)
    archive.with_suffix(".sha256").write_text(f"{sha(archive)}  {archive.name}\n")
    print("Built", archive, sha(archive), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("amd64", "arm64", "all"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--single", action="store_true", help="build an isolated single-precision runtime")
    parser.add_argument("--runtime", type=Path, help="install an unpacked runtime into a new directory")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--msmpi", type=Path, help="directory containing Microsoft's mpi.h and msmpi.def")
    parser.add_argument("--mpi4py-wheel", type=Path, help="local CPython 3.13 x64 Windows mpi4py wheel")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.single and args.runtime is None:
        parser.error("--single requires --runtime to preserve the packaged runtime")
    if args.runtime is not None and (args.arch == "all" or args.runtime.exists()):
        parser.error("--runtime requires one architecture and a new directory")
    if args.msmpi is not None:
        sdk_ready=all((args.msmpi/name).is_file() for name in ("mpi.h", "msmpi.def"))
        wheel=args.mpi4py_wheel
        if (args.arch != "amd64" or args.runtime is None or not sdk_ready or wheel is None
                or not wheel.is_file() or not wheel.name.endswith("-cp313-cp313-win_amd64.whl")):
            parser.error("--msmpi requires amd64, a new runtime directory, mpi.h, msmpi.def and --mpi4py-wheel")
    elif args.mpi4py_wheel is not None:
        parser.error("--mpi4py-wheel requires --msmpi")
    arches = ("amd64", "arm64") if args.arch == "all" else (args.arch,)
    prepare(arches, args.offline)
    for arch in arches:
        compile_meep(arch, args.single, args.jobs, args.msmpi)
        if args.runtime is None:
            package_runtime(arch)
        else:
            install_runtime(arch, args.runtime, args.single, args.msmpi is not None)
            if args.mpi4py_wheel is not None:
                with zipfile.ZipFile(args.mpi4py_wheel) as archive:
                    archive.extractall(args.runtime)
