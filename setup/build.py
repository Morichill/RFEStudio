"""Build the two Windows installer roles in an isolated Go module."""
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import zipfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pe(path, arch):
    with path.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise ValueError(f"Missing DOS header: {path}")
        stream.seek(60)
        stream.seek(struct.unpack("<I", stream.read(4))[0])
        signature, machine = struct.unpack("<4sH", stream.read(6))
    if signature != b"PE\0\0" or machine != {"amd64": 0x8664, "arm64": 0xaa64}[arch]:
        raise ValueError(f"Expected Windows {arch}: {path}")


def build(base, arch, exe, work):
    work.mkdir()
    setup = base / "setup"
    for src in [setup / "go.mod", *setup.glob("*.go")]:
        shutil.copyfile(src, work / src.name)
    env = dict(os.environ, GOOS="windows", GOARCH=arch, CGO_ENABLED="0")

    def link(role, path, digest=None):
        shutil.copyfile(setup / "resources" / f"{role}_{arch}.syso", work / "resource.syso")
        flags = "-s -w -H windowsgui"
        args = ["go", "build", "-buildvcs=false", "-trimpath"]
        if digest:
            flags += " -X main.payloadHash=" + digest
        else:
            args.append("-tags=uninstaller")
        subprocess.run([*args, "-ldflags", flags, "-o", str(path), "."],
                       check=True, env=env, cwd=work)
        pe(path, arch)

    link("uninstall", work / "Uninstall.exe")
    payload = work / "payload.zip"
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(base.rglob("*")):
            name = path.relative_to(base)
            if path.is_file() and not any(part.startswith(".") for part in name.parts):
                z.write(work / name if name.as_posix() == "Uninstall.exe" else path, name.as_posix())
    link("setup", exe, sha(payload))
