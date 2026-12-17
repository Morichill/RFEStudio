"""Generate deterministic, single-section COFF resource objects for Go/Windows."""
from pathlib import Path
from struct import pack, pack_into, unpack_from

HERE = Path(__file__).resolve().parent
ICON = HERE.parent / 'win' / 'Optics.ico'
if not ICON.exists() and (HERE.parents[1]/'dist35').exists(): ICON = HERE.parents[1]/'dist35/win/Optics.ico'
if not ICON.exists() and (HERE.parents[1]/'dist35').exists(): ICON = HERE.parents[1]/'dist35/win/Optics.ico'
if not ICON.is_file():
    ICON = HERE.parents[1] / 'win' / 'Optics.ico'
if not ICON.is_file():
    ICON = HERE.parents[1] / 'platform/amd64/win/Optics.ico'
# (COFF Machine, architecture-specific ADDR32NB relocation)
TARGETS = {'amd64': (0x8664, 3), 'arm64': (0xaa64, 2)}
ROLES = {'setup': 'Установка', 'uninstall': 'Удаление'}
PRODUCT = 'RFE Studio 0.1'
RUSSIAN = 0x0419
UTF16 = 1200


def padded(data):
    return data + bytes(-len(data) % 4)


def wide(text):
    return (text+'\0').encode('utf-16le')


def block(key, value=b'', text=True, children=()):
    """VS_VERSION_INFO nodes have byte lengths, UTF-16 values count code units."""
    units = len(value)//2 if text else len(value)
    data = padded(pack('<HHH', 0, units, int(text))+wide(key)) + value
    for child in children:
        data = padded(data) + child
    return pack('<H', len(data)) + data[2:]


def version(role, description):
    # Signature, layout version, file/product numbers, mask/flags,
    # VOS_NT_WINDOWS32, VFT_APP, subtype and two time fields.
    fixed = pack('<13I', 0xFEEF04BD, 0x10000, 0x0001, 0, 0x0001, 0,
                 0x3f, 0, 0x40004, 1, 0, 0, 0)
    fields = {
        'CompanyName': '',
        'FileDescription': description,
        'FileVersion': '0.1.0.0',
        'InternalName': role.capitalize(),
        'OriginalFilename': 'RFEStudio.exe' if role=='launcher' else role.capitalize()+'.exe',
        'ProductName': PRODUCT,
        'ProductVersion': '0.1.0.0',
    }
    table = block(f'{RUSSIAN:04X}{UTF16:04X}', children=[
        block(key, wide(value)) for key, value in fields.items()])
    strings = block('StringFileInfo', children=[table])
    trans = block('Translation', pack('<HH', RUSSIAN, UTF16), text=False)
    translations = block('VarFileInfo', children=[trans])
    return block('VS_VERSION_INFO', fixed, False, [strings, translations])


def resources(role, arch):
    win = HERE.parents[1] / "platform" / arch / "win"
    ico = ((win/"Optics.ico") if role == "launcher" else ICON).read_bytes()
    reserved, kind, count = unpack_from('<HHH', ico)
    if (reserved,kind) != (0,1) or not count:
        raise ValueError('Expected Windows ICO')
    group = bytearray(ico[:6])
    images = {}
    for i in range(count):
        entry = 6+16*i
        length, start = unpack_from('<II', ico, entry+8)
        if not length or start < 6+16*count or start+length > len(ico):
            raise ValueError('Bad ICO image offset or length')
        images[i+1] = {0: ico[start:start+length]}
        group += ico[entry:entry+12] + pack('<H', i+1)
    description = PRODUCT+' · '+('Среда моделирования' if role=='launcher' else ROLES[role])
    xml = (HERE / 'installer.manifest.in').read_text('utf-8')
    manifest = (xml.replace('@ARCH@', arch).replace('@ROLE@', role.capitalize())
                .replace('@DESCRIPTION@', description).encode('utf-8'))
    if role == 'launcher':
        manifest = (win/'Optics.manifest').read_bytes()
    # Type / ID / LANGID. Neutral resources must load in any locale.
    return {3: images, 14: {1: {0: bytes(group)}},
            16: {1: {RUSSIAN: version(role, description)}}, 24: {1: {0: manifest}}}


def coff(role, arch):
    machine, reloc = TARGETS[arch]
    tree = resources(role, arch)
    data, leaves = bytearray(), []

    def directory(node):
        # Resource-directory offsets are relative to .rsrc, only leaf
        # IMAGE_RESOURCE_DATA_ENTRY pointers require link-time relocation.
        position = len(data)
        data.extend(pack('<IIHHHH', 0, 0, 0, 0, 0, len(node)))
        data.extend(bytes(8*len(node)))
        for i, (key, child) in enumerate(sorted(node.items())):
            entry = position+16+8*i
            if isinstance(child, dict):
                pack_into('<II', data, entry, key, 0x80000000 | len(data))
                directory(child)
            else:
                leaves.append((entry, key, child))

    directory(tree)
    start = len(data)
    data.extend(bytes(16*len(leaves)))
    relocations = bytearray()
    for i, (entry, key, payload) in enumerate(leaves):
        leaf = start+16*i
        pack_into('<II', data, entry, key, leaf)
        pack_into('<IIII', data, leaf, len(data), len(payload), 0, 0)
        data.extend(padded(payload))
        relocations.extend(pack('<IIH', leaf, 0, reloc))
    pos = 20+40+len(data)
    header = pack('<HHIIIHH', machine, 1, 0, pos+len(relocations), 1, 0, 0)
    section = pack('<8sIIIIIIHHI', b'.rsrc', 0, 0, len(data), 60, pos, 0, len(leaves), 0, 0x40300040)
    symbol = pack('<8sIhHBBI', b'.rsrc', 0, 1, 0, 3, 0, 4)
    return header + section + data + relocations + symbol


if __name__ == '__main__':
    for role in ROLES:
        for arch in TARGETS:
            path = HERE / f'{role}_{arch}.syso'
            path.write_bytes(coff(role, arch))
            print(path.name, path.stat().st_size)

    for arch in TARGETS:
        win = HERE.parents[1]/'platform'/arch/'win'
        if win.is_dir():
            (win/f'rsrc_windows_{arch}.syso').write_bytes(coff('launcher',arch))
