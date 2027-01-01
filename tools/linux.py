"""Create portable glibc bundles on Linux or Windows, retaining POSIX symlinks."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out/linux-deps"
LOCK = Path(__file__).with_name("linux-lock.json")
SITES = "python/lib/python3.13/site-packages/"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, digest, offline):
    path = CACHE / url.split("/")[-1]
    if not path.exists() and not offline:
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", tmp], check=True)
        if sha(tmp) != digest:
            raise ValueError(url)
        tmp.replace(path)
    if not path.is_file() or sha(path) != digest:
        raise ValueError(f"Missing or damaged dependency: {path}")
    return path


def build(arch, packages, offline, out):
    CACHE.mkdir(parents=True, exist_ok=True)
    python, *wheels = [fetch(url, digest, offline) for url, digest in packages]
    target = out/f"RFEStudio_0.1_Linux_{arch}.tar.gz"
    tmp = target.with_suffix(".part")
    prefix = "RFEStudio/"
    seen = set()

    def append(name, data, mode=0o644):
        if name in seen or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError(name)
        seen.add(name)
        if data.startswith(b"\x7fELF") and int.from_bytes(data[18:20], "little") != (
                62 if arch == "x86_64" else 183):
            raise ValueError(f"Wrong ELF machine: {name}")
        member = tarfile.TarInfo(prefix+name)
        member.size, member.mode = len(data), mode
        archive.addfile(member, io.BytesIO(data))

    with tarfile.open(tmp, "w:gz", compresslevel=4) as archive:
        with tarfile.open(python, "r:gz") as src:
            for member in src:
                if member.isdir() or "__pycache__" in member.name or member.name.endswith(".pyc"):
                    continue
                if member.isfile():
                    append(member.name, src.extractfile(member).read(), member.mode & 0o777)
                elif member.issym() or member.islnk():
                    member.name = prefix+member.name
                    if member.islnk():
                        member.linkname = prefix+member.linkname
                    archive.addfile(member)
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as source:
                for item in source.infolist():
                    name = item.filename
                    if item.is_dir() or name.endswith(".pyc"):
                        continue
                    if ".data/" in name:
                        scheme, rest = name.split(".data/",1)[1].split("/",1)
                        root = {"purelib":SITES, "platlib":SITES, "data":"python/",
                                "scripts":"python/bin/", "headers":"python/include/"}[scheme]
                        name = root+rest
                    else:
                        name = SITES+name
                    append(name, source.read(item), 0o755 if item.external_attr >> 16 & 0o111 else 0o644)
        for folder in ("app", "examples", "docs"):
            for p in sorted((ROOT/folder).rglob("*")):
                rel = p.relative_to(ROOT)
                if not p.is_file() or any(s.startswith(".") or s == "__pycache__" for s in rel.parts):
                    continue
                if p.is_symlink() or p.suffix in {".pyc",".key",".pem",".log",".bak"}:
                    continue
                if p.name.startswith("session") or (folder != "examples" and p.name.endswith(".optics.json")):
                    continue
                append(rel.as_posix(), p.read_bytes())
        launcher = (ROOT/"platform/linux/rfestudio").read_bytes()
        if arch == "aarch64":
            # The SVE OpenBLAS path can repeat rows of a 6x3 product on
            # QEMU max. Keep SVE available to other libraries (including Meep).
            header, body = launcher.split(b"\n", 1)
            launcher = header + b'\nexport OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-ARMV8}"\n' + body
        append("rfestudio", launcher, 0o755)
        append("linux-lock.json", LOCK.read_bytes())
        append("README.md", (ROOT/"platform/linux/README.md").read_bytes())
        for name in ("python/bin/python3.13", "python/lib/libmpi.so.12", SITES+"meep/_meep.so"):
            if name not in seen:
                raise ValueError("Missing "+name)
    tmp.replace(target)
    print(target, sha(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["all","x86_64","aarch64"])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT/"out")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for arch, packages in json.loads(LOCK.read_text()).items():
        if args.arch in ("all", arch):
            build(arch, packages, args.offline, args.out)
