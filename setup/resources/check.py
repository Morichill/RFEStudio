"""Cross-build four tiny GUI programs and verify the resulting PE resource data."""
import mmap
import os
from pathlib import Path
import shutil
from struct import unpack_from
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
from generate import HERE, ICON, ROLES, TARGETS, coff, resources


def extract(path, arch):
    # The installer can carry a large appended archive. Map the file and
    # touch only the PE headers and .rsrc in the verifier.
    with path.open('rb') as exe, mmap.mmap(exe.fileno(), 0, access=mmap.ACCESS_READ) as pe:
        return parse_pe(pe, arch)


def parse_pe(pe, arch):
    sig, = unpack_from('<I', pe, 0x3c)
    assert pe[sig:sig+4] == b'PE\0\0'
    machine, count = unpack_from('<HH', pe, sig+4)
    assert machine == TARGETS[arch][0]
    size, = unpack_from('<H', pe, sig+20)
    optional = sig+24
    assert unpack_from('<H', pe, optional)[0] == 0x20b
    assert unpack_from('<H', pe, optional+68)[0] == 2  # Windows GUI
    base, length = unpack_from('<II', pe, optional+112+2*8)
    for i in range(count):
        name, _, rva, rawsize, offset = unpack_from('<8sIIII', pe, optional+size+i*40)
        if name.rstrip(b'\0') == b'.rsrc':
            assert rva == base and 0 < length <= rawsize
            data = pe[offset:offset+length]
            break
    else:
        raise ValueError('Missing .rsrc')

    def visit(pos, level):
        named, n = unpack_from('<HH', data, pos+12)
        assert not named and n
        result = {}
        for j in range(n):
            key, child = unpack_from('<II', data, pos+16+8*j)
            assert key not in result
            if level < 2:
                assert child & 0x80000000
                result[key] = visit(child & 0x7fffffff, level+1)
            else:
                rva, length = unpack_from('<II', data, child)
                start = rva-base
                assert start % 4 == 0 and 0 <= start < start+length <= len(data)
                result[key] = data[start:start+length]
        return result

    return visit(0,0)


def parse_version(data, start=0):
    length, units, kind = unpack_from('<HHH', data, start)
    end = start+length
    i = start+6
    while unpack_from('<H', data, i)[0]:
        i += 2
    key = data[start+6:i].decode('utf-16le')
    i = (i+2+3) & ~3
    stop = i+units*(2 if kind else 1)
    assert start < end <= len(data) and stop <= end
    value = data[i:stop]
    if kind and units:
        value = value.decode('utf-16le')
        assert value.endswith('\0')
        value = value[:-1]
    sub = {}
    i = (stop+3) & ~3
    while i < end:
        name, entry, i = parse_version(data,i)
        sub[name] = entry
        i = (i+3) & ~3
    return key, (value,sub), end


def check(path, role, arch):
    data = extract(path, arch)
    assert data == resources(role, arch)
    ico = ICON.read_bytes()
    group = data[14][1][0]
    assert group[:6] == ico[:6]
    for i in range(unpack_from('<H', group, 4)[0]):
        pos, orig = 6+14*i, 6+16*i
        assert group[pos:pos+12] == ico[orig:orig+12]
        key, = unpack_from('<H', group, pos+12)
        size, off = unpack_from('<II', ico, orig+8)
        assert ico[off:off+size] == data[3][key][0]
    xml = ET.fromstring(data[24][1][0])
    assert xml.find('./{*}assemblyIdentity').get('version') == '3.5.0.0'
    assert xml.find('./{*}assemblyIdentity').get('processorArchitecture') == arch
    assert xml.find('.//{*}requestedExecutionLevel').attrib == dict(level='asInvoker', uiAccess='false')
    dll = xml.find('.//{*}dependentAssembly/{*}assemblyIdentity')
    assert dll.get('name') == 'Microsoft.Windows.Common-Controls' and dll.get('version') == '6.0.0.0'
    assert xml.find('.//{*}dpiAware').text == 'true'
    assert xml.find('.//{*}dpiAwareness').text == 'system'
    ver = data[16][1][0x419]
    root, (fixed, sub), end = parse_version(ver)
    assert root == 'VS_VERSION_INFO' and end == len(ver)
    assert unpack_from('<6I', fixed) == (0xfeef04bd, 0x10000, 0x30005, 0, 0x30005, 0)
    translation = sub['VarFileInfo'][1]['Translation'][0]
    assert unpack_from('<HH',translation) == (0x419,1200)
    strings = sub['StringFileInfo'][1]['041904B0'][1]
    assert strings['FileDescription'][0] == 'RFE Studio 3.5 · '+ROLES[role]
    assert strings['ProductVersion'][0] == strings['FileVersion'][0] == '3.5.0.0'
    assert not strings['CompanyName'][0]
    print('OK', path.name, arch, role, len(data[3]), 'icons, manifest, VERSIONINFO', flush=True)


def smoke():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        folder = Path(tmp)
        (folder/'go.mod').write_text('module optics-resource-test\n\ngo 1.21\n', encoding='utf-8')
        (folder/'main.go').write_text('package main\nfunc main() {}\n', encoding='utf-8')
        go = os.environ.get('GO', 'go')
        env = dict(os.environ, GOOS='windows', CGO_ENABLED='0', GOWORK='off',
                   GOTOOLCHAIN='local', GOPROXY='off', GOFLAGS='')
        for arch in TARGETS:
            env['GOARCH'] = arch
            for role in ROLES:
                filename = HERE/f'{role}_{arch}.syso'
                assert filename.read_bytes() == coff(role,arch)
                shutil.copyfile(filename, folder/'probe.syso')
                dest = folder/f'{role}_{arch}.exe'
                subprocess.run([go, 'build', '-trimpath','-buildvcs=false',
                                '-ldflags=-H=windowsgui -s -w','-o',str(dest),'.'],
                               cwd=tmp,env=env,check=True)
                check(dest,role,arch)


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O')
    if len(sys.argv) == 4:
        check(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 1:
        smoke()
    else:
        sys.exit('Usage: python check.py [path.exe setup|uninstall amd64|arm64]')
