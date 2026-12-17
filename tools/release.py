"""Stage the installed layout from the recovered 3.5 tree. Python >= 3.11."""
from pathlib import Path
import argparse, hashlib, os, shutil, struct, subprocess, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT/"setup"))
from build import build, sha, pe


def stage(base, arch, rebuild):
    target = ROOT/"platform"/arch
    for d in ("app","setup","examples","docs"):
        shutil.copytree(ROOT/d,base/d,ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.log","*.bak",".git"))
    for n in ("START_RU.txt","Launcher.md"):
        shutil.copy2(ROOT/n,base/n)
    shutil.copytree(target/"win",base/"win",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for n in ("RFEStudio.exe","OpticsRuntime.tar.gz","Uninstall.exe"):
        shutil.copy2(target/n,base/n)
    hashes=base/"win"/"SHA256SUMS.txt"
    for line in hashes.read_text().splitlines():
        h,n=line.split()
        if sha(base/n)!=h:
            raise ValueError("Check original binary: "+n)
    if rebuild:
        runtime=sha(base/"OpticsRuntime.tar.gz")
        env=dict(os.environ,GOOS="windows",GOARCH=arch,CGO_ENABLED="0")
        subprocess.run(["go","build","-buildvcs=false","-trimpath","-ldflags",
                        "-s -w -H windowsgui -X main.expectedHash="+runtime,
                        "-o",str(base/"RFEStudio.exe"),"."],check=True,cwd=base/"win",env=env)
        hashes.write_text(sha(base/"RFEStudio.exe")+"  RFEStudio.exe\n"+runtime+"  OpticsRuntime.tar.gz\n")
    pe(base/"RFEStudio.exe",arch)
    print("Staged",arch,"at",base,flush=True)


def check(exe, base, work, arch):
    pe(exe,arch)
    raw=exe.read_bytes()
    end=raw.rfind(b"PK\x05\x06")
    size,at,comment=struct.unpack_from("<IIH",raw,end+12)
    start=end-size-at
    payload=work/"payload.zip"
    if sha(payload).encode() not in raw or sha(payload)!=hashlib.sha256(memoryview(raw)[start:end+22+comment]).hexdigest():
        raise ValueError("Embedded payload hash mismatch")
    with zipfile.ZipFile(payload) as z:
        if z.testzip():raise ValueError("ZIP CRC mismatch")
        expected={p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and not any(v.startswith(".") for v in p.relative_to(base).parts)}
        if set(z.namelist())!=expected:raise ValueError(expected.symmetric_difference(z.namelist()))
        for name in z.namelist():
            origin=(work if name=="Uninstall.exe" else base)/name
            with z.open(name) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=sha(origin):raise ValueError(name)
        print("Verified",arch,len(expected),"files",sha(exe),flush=True)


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
            exe=Path(tmp)/("RFEStudio_3.5_Setup_"+("x64" if arch=="amd64" else "ARM64")+".exe")
            build(base,arch,exe,work)
            check(exe,base,work,arch)
            exe.replace(out/exe.name)


if __name__=="__main__":
    main()
