"""Reassemble an offline WSL appliance using the exact Debian packages in packages.tsv."""
import csv, subprocess, hashlib, tarfile, shutil, gzip, os
from pathlib import Path
src=Path(__file__).resolve().parent
def run(*a): subprocess.run(a,check=True)
root=Path('rootfs')
root.mkdir()
for name,version,source,url,h in csv.reader(open(src/'packages.tsv'),delimiter='\t'):
    p=Path('pool')/(name+'.deb')
    p.parent.mkdir(exist_ok=True)
    if not p.exists(): run('curl','-fsSL','--retry','2',url,'-o',p)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise RuntimeError('Check failed: '+name)
    run('dpkg-deb','-x',p,root)
for d in 'etc home/optics dev dev/pts proc sys run root tmp var/tmp mnt/c usr/share/doc/optics-runtime'.split():
    (root/d).mkdir(parents=True,exist_ok=True)
for d in ['tmp','var/tmp']:(root/d).chmod(0o1777)
(root/'root').chmod(0o700)
for a in root.rglob('*'):
    if not a.is_symlink() and (a.stat().st_mode & 0o6000):a.chmod(a.stat().st_mode & 0o1777)
for n in ('blas','lapack'):
    (root/f'usr/lib/aarch64-linux-gnu/lib{n}.so.3').symlink_to(f'{n}/lib{n}.so.3')
(root/'usr/bin/awk').symlink_to('mawk')
for file,line in [('passwd','optics:x:1000:1000:RFE Studio:/home/optics:/bin/bash'),('group','optics:x:1000:')]:
    master=(root/'usr/share/base-passwd'/(file+'.master')).read_text().strip()
    (root/'etc'/file).write_text(master+'\n'+line+'\n')
(root/'etc/fstab').touch()
(root/'etc/nsswitch.conf').write_text('passwd: files\ngroup: files\nhosts: files dns\n')
(root/'etc/wsl.conf').write_text('[automount]\nenabled=true\nmountFsTab=false\n[user]\ndefault=optics\n[interop]\nenabled=false\nappendWindowsPath=false\n')
for file in ('packages.tsv','sources.tsv','get_sources.py','runtime.py','RUNTIME.txt'):
    if (src/file).exists():shutil.copy(src/file,root/'usr/share/doc/optics-runtime'/file)
if os.environ.get('NO_ARCHIVE'):quit()
def owner(i):
    home=i.name.startswith('./home/optics')
    i.uid=i.gid=1000 if home else 0
    i.uname=i.gname='optics' if home else 'root'
    i.mtime=0
    return i
with gzip.GzipFile('OpticsRuntime.tar.gz','wb',compresslevel=5,mtime=0) as compressed:
    with tarfile.open(fileobj=compressed,mode='w',format=tarfile.GNU_FORMAT) as t:
        t.add(root,arcname='.',filter=owner)
print(hashlib.sha256(Path('OpticsRuntime.tar.gz').read_bytes()).hexdigest())
