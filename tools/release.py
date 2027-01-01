"""Stage the installed layout for RFE Studio 0.1. Python >= 3.11."""
from pathlib import Path
import argparse, hashlib, mmap, os, shutil, subprocess, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT/"setup"))
from build import build, sha, pe


def stage(base, arch, rebuild):
    target = ROOT/"platform"/arch
    for d in ("app","setup","examples","docs"):
        shutil.copytree(ROOT/d,base/d,ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.log","*.bak",".git",
                           "session*.json","payload.zip","*.env","*.key","*.pem",
                           *([] if d=="examples" else ["*.optics.json"])))
    for n in ("START_RU.txt","Launcher.md"):
        shutil.copy2(ROOT/n,base/n)
    shutil.copytree(target/"win",base/"win",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    # Keep the legacy WSL hash in the launcher for explicit imports only.
    hashes=base/"win"/"SHA256SUMS.txt"
    old={name:h for h,name in (line.split() for line in hashes.read_text().splitlines())}
    runtime=old["OpticsRuntime.tar.gz"]
    native=target/"NativeRuntime.zip"
    if sha(native)!=(target/"NativeRuntime.sha256").read_text().split()[0]:
        raise ValueError("Native runtime checksum mismatch. Check git lfs pull.")
    with zipfile.ZipFile(native) as z:
        z.extractall(base/"runtime")
    for file in (base/"runtime").rglob("*"):
        # CPython 3.13.12 ARM64 includes Microsoft's ARM64EC CRT companion.
        # Its COFF machine is AMD64. Permit only the exact file in that bundle.
        if arch=="arm64" and file==base/"runtime/vcruntime140_1.dll":
            if sha(file)!="47b622f5d31d62c5609d2b439ceab507ab3dda8f212969f8a5c968a04f3c3ec5":
                raise ValueError("Unexpected ARM64EC CRT")
            continue
        if file.suffix.lower() in {".exe",".dll",".pyd"}:
            pe(file,arch)
    for name in ("python.exe","python313._pth","meep/_meep.pyd"):
        if not (base/"runtime"/name).is_file():
            raise ValueError("Incomplete runtime: "+name)
    shutil.copy2(target/"Uninstall.exe",base/"Uninstall.exe")
    pe(base/"Uninstall.exe",arch)
    if not rebuild:
        if sha(target/"RFEStudio.exe")!=old["RFEStudio.exe"]:
            raise ValueError("Launcher checksum mismatch")
        shutil.copy2(target/"RFEStudio.exe",base/"RFEStudio.exe")
    else:
        env=dict(os.environ,GOOS="windows",GOARCH=arch,CGO_ENABLED="0")
        subprocess.run(["go","build","-buildvcs=false","-trimpath","-ldflags",
                        "-s -w -H windowsgui -X main.expectedHash="+runtime,
                        "-o",str(base/"RFEStudio.exe"),"."],check=True,cwd=base/"win",env=env)
    with hashes.open("w", encoding="utf8") as out:
        for name in ("RFEStudio.exe","runtime/python.exe","runtime/meep/_meep.pyd"):
            out.write(sha(base/name)+"  "+name+"\n")
    pe(base/"RFEStudio.exe",arch)
    print("Staged",arch,"at",base,flush=True)


def check(exe, base, work, arch):
    pe(exe,arch)
    payload=work/"payload.zip"
    digest=sha(payload)
    if not matches_embedded_payload(exe,payload,digest):
        raise ValueError("Embedded payload hash mismatch")
    with zipfile.ZipFile(payload) as z:
        expected={p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and not any(v.startswith(".") for v in p.relative_to(base).parts)}
        names=z.namelist()
        if len(set(names))!=len(names) or set(names)!=expected:
            raise ValueError("Unexpected or duplicate entry in the installer ZIP")
        for item in z.infolist():
            name=item.filename
            origin=(work if name=="Uninstall.exe" else base)/name
            # Reading to EOF checks the ZIP CRC while hashing the contents.
            with z.open(item) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=sha(origin):raise ValueError(name)
        print("Verified",arch,len(expected),"files",sha(exe),flush=True)


def matches_embedded_payload(exe,payload,digest):
    size=payload.stat().st_size
    if size<22 or exe.stat().st_size<size:
        return False
    with payload.open("rb") as source:
        source.seek(-min(64,size),os.SEEK_END)
        marker=source.read()
    # Go embeds the ZIP in the executable's data section. It may add bytes
    # after the ZIP. Locate the archive by its suffix then verify its exact size.
    with exe.open("rb") as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
        if data.find(digest.encode("ascii"))<0:
            return False
        end=len(data)
        while (position:=data.rfind(marker,0,end))>=size-len(marker):
            start=position+len(marker)-size
            stream.seek(start)
            remaining=size
            embedded=hashlib.sha256()
            while remaining:
                block=stream.read(min(2**20,remaining))
                if not block:
                    return False
                embedded.update(block)
                remaining-=len(block)
            if embedded.hexdigest()==digest:
                return True
            end=position+len(marker)-1
        return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arch",choices=("amd64","arm64","all"))
    parser.add_argument("--rebuild-launcher",action="store_true")
    parser.add_argument("--stage-only",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"out")
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    for arch in (("amd64","arm64") if args.arch=="all" else (args.arch,)):
        if args.stage_only:
            base=out/arch
            base.mkdir()
            stage(base,arch,args.rebuild_launcher)
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            base=Path(tmp)/"files"
            work=Path(tmp)/"work"
            stage(base,arch,args.rebuild_launcher)
            exe=Path(tmp)/("RFEStudio_0.1_Setup_"+("x64" if arch=="amd64" else "ARM64")+".exe")
            build(base,arch,exe,work)
            check(exe,base,work,arch)
            staged=out/(exe.name+".part")
            shutil.copyfile(exe,staged)
            staged.replace(out/exe.name)


if __name__=="__main__":
    main()
