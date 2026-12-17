//go:build windows

package main

// Shell integration for a per-user installation. No PowerShell, scripts,
// elevation, or hard-coded localized paths are needed.

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const (
	osShellName = "RFE Studio"
	osShellKey  = `Software\Microsoft\Windows\CurrentVersion\Uninstall\RFE Studio`
)

var (
	osDesktopID  = syscall.GUID{Data1: 0xb4bfcc3a, Data2: 0xdb2c, Data3: 0x424c, Data4: [8]byte{0xb0, 0x29, 0x7f, 0xe9, 0x9a, 0x87, 0xc6, 0x41}}
	osProgramsID = syscall.GUID{Data1: 0xa77f5d77, Data2: 0x2e2b, Data3: 0x44c3, Data4: [8]byte{0xa6, 0xa2, 0xab, 0xa6, 0x01, 0x05, 0x4a, 0x51}}
	osLocalID    = syscall.GUID{Data1: 0xf1b32785, Data2: 0x6fba, Data3: 0x4fcf, Data4: [8]byte{0x9d, 0x55, 0x7b, 0x8e, 0x7f, 0x15, 0x70, 0x91}}

	osLinkClass  = syscall.GUID{Data1: 0x00021401, Data4: [8]byte{0xc0, 0, 0, 0, 0, 0, 0, 0x46}}
	osLinkIID    = syscall.GUID{Data1: 0x000214f9, Data4: [8]byte{0xc0, 0, 0, 0, 0, 0, 0, 0x46}}
	osPersistIID = syscall.GUID{Data1: 0x0000010b, Data4: [8]byte{0xc0, 0, 0, 0, 0, 0, 0, 0x46}}

	osShell32     = syscall.NewLazyDLL("shell32.dll")
	osAdvapi32    = syscall.NewLazyDLL("advapi32.dll")
	osKnownPath   = osShell32.NewProc("SHGetKnownFolderPath")
	osShellNotify = osShell32.NewProc("SHChangeNotify")
	osRegCreate   = osAdvapi32.NewProc("RegCreateKeyExW")
	osRegSet      = osAdvapi32.NewProc("RegSetValueExW")
	osRegDelete   = osAdvapi32.NewProc("RegDeleteKeyW")
)

// Resolve ole32 through the Windows system directory, not the setup directory.
// kernel32, shell32 and advapi32 are already system DLLs in Go's syscall package.
func osSystemCOM() *syscall.LazyDLL {
	var path [32768]uint16
	n, _, _ := syscall.NewLazyDLL("kernel32.dll").NewProc("GetSystemDirectoryW").Call(
		uintptr(unsafe.Pointer(&path[0])), uintptr(len(path)))
	if n == 0 || n >= uintptr(len(path)) {
		return nil
	}
	return syscall.NewLazyDLL(filepath.Join(syscall.UTF16ToString(path[:n]), "ole32.dll"))
}

var osOle32 = osSystemCOM()

func osHR(call string, hr uintptr) error {
	if int32(hr) < 0 {
		return fmt.Errorf("%s: HRESULT 0x%08X", call, uint32(hr))
	}
	return nil
}

func osFolder(id *syscall.GUID) (string, error) {
	if osOle32 == nil {
		return "", errors.New("Не удалось определить системную папку Windows")
	}
	var ptr *uint16
	// KF_FLAG_DONT_VERIFY preserves redirected folders even before first use.
	hr, _, _ := osKnownPath.Call(uintptr(unsafe.Pointer(id)), 0x4000, 0, uintptr(unsafe.Pointer(&ptr)))
	if ptr != nil {
		defer osOle32.NewProc("CoTaskMemFree").Call(uintptr(unsafe.Pointer(ptr)))
	}
	if err := osHR("SHGetKnownFolderPath", hr); err != nil {
		return "", err
	}
	if ptr != nil {
		for n := 0; n < 32768; n++ {
			if *(*uint16)(unsafe.Add(unsafe.Pointer(ptr), 2*n)) == 0 {
				path := syscall.UTF16ToString(unsafe.Slice(ptr, n))
				if filepath.IsAbs(path) {
					return filepath.Clean(path), nil
				}
				break
			}
		}
	}
	return "", errors.New("Windows не вернула полный путь к пользовательской папке")
}

func userLocal() (string, error) {
	var path string
	err := osWithCOM(func() error {
		var e error
		path, e = osFolder(&osLocalID)
		return e
	})
	return path, err
}

// The COM objects and all their calls must stay on the same thread. S_FALSE
// also requires CoUninitialize. An existing MTA belongs to the caller.
func osWithCOM(fn func() error) error {
	if osOle32 == nil {
		return errors.New("Системная папка Windows недоступна")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	hr, _, _ := osOle32.NewProc("CoInitializeEx").Call(0, 2) // COINIT_APARTMENTTHREADED
	if uint32(hr) != 0x80010106 {                            // RPC_E_CHANGED_MODE
		if err := osHR("CoInitializeEx", hr); err != nil {
			return err
		}
		defer osOle32.NewProc("CoUninitialize").Call()
	}
	return fn()
}

type osLinkW struct{ v *[21]uintptr }
type osPersistFile struct{ v *[9]uintptr }

func osWithLink(fn func(*osLinkW, *osPersistFile) error) error {
	var link *osLinkW
	hr, _, _ := osOle32.NewProc("CoCreateInstance").Call(
		uintptr(unsafe.Pointer(&osLinkClass)), 0, 1, uintptr(unsafe.Pointer(&osLinkIID)), uintptr(unsafe.Pointer(&link)))
	if err := osHR("CoCreateInstance(IShellLinkW)", hr); err != nil {
		return err
	}
	defer syscall.SyscallN(link.v[2], uintptr(unsafe.Pointer(link))) // Release
	var file *osPersistFile
	hr, _, _ = syscall.SyscallN(link.v[0], uintptr(unsafe.Pointer(link)), uintptr(unsafe.Pointer(&osPersistIID)), uintptr(unsafe.Pointer(&file)))
	if err := osHR("QueryInterface(IPersistFile)", hr); err != nil {
		return err
	}
	defer syscall.SyscallN(file.v[2], uintptr(unsafe.Pointer(file)))
	return fn(link, file)
}

type osShortcut struct{ path, target string }

func osSamePath(a, b string) bool {
	return filepath.IsAbs(a) && filepath.IsAbs(b) && strings.EqualFold(filepath.Clean(a), filepath.Clean(b))
}

func (s osShortcut) inspect() (exists, owned bool, err error) {
	info, err := os.Lstat(s.path)
	if errors.Is(err, os.ErrNotExist) {
		return false, false, nil
	}
	if err != nil {
		return false, false, err
	}
	if !info.Mode().IsRegular() {
		return true, false, nil
	}
	err = osWithLink(func(link *osLinkW, file *osPersistFile) error {
		p, e := syscall.UTF16PtrFromString(s.path)
		if e != nil {
			return e
		}
		hr, _, _ := syscall.SyscallN(file.v[5], uintptr(unsafe.Pointer(file)), uintptr(unsafe.Pointer(p)), 0) // STGM_READ
		// A foreign or malformed file with the same name must be kept.
		if int32(hr) < 0 {
			return nil
		}
		var buf [32768]uint16
		// SLGP_RAWPATH avoids resolving or searching for a removed executable.
		hr, _, _ = syscall.SyscallN(link.v[3], uintptr(unsafe.Pointer(link)),
			uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), 0, 4)
		if hr != 0 || !osSamePath(syscall.UTF16ToString(buf[:]), s.target) {
			return nil
		}
		// All links created here have no command-line arguments.
		buf[0] = 0
		hr, _, _ = syscall.SyscallN(link.v[10], uintptr(unsafe.Pointer(link)), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
		owned = int32(hr) >= 0 && buf[0] == 0
		return nil
	})
	return true, owned, err
}

func osNotifyPath(event uintptr, path string) {
	if p, err := syscall.UTF16PtrFromString(path); err == nil {
		osShellNotify.Call(event, 0x0005, uintptr(unsafe.Pointer(p)), 0) // SHCNF_PATHW
	}
}

// Save out of place and publish via MoveFileW, which refuses to replace a
// destination that appeared since inspection. Never save through an existing .lnk.
func (s osShortcut) create(dir string) error {
	folder := filepath.Dir(s.path)
	if err := os.MkdirAll(folder, 0755); err != nil {
		return err
	}
	f, err := os.CreateTemp(folder, ".optics-*.lnk")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if err = f.Close(); err != nil {
		return err
	}
	p, err := syscall.UTF16PtrFromString(tmp)
	if err != nil {
		return err
	}
	err = osWithLink(func(link *osLinkW, file *osPersistFile) error {
		for _, value := range []struct {
			slot       int
			name, text string
		}{
			{20, "SetPath", s.target}, {9, "SetWorkingDirectory", dir},
			{7, "SetDescription", strings.TrimSuffix(filepath.Base(s.path), ".lnk")},
		} {
			arg, e := syscall.UTF16PtrFromString(value.text)
			if e != nil {
				return e
			}
			hr, _, _ := syscall.SyscallN(link.v[value.slot], uintptr(unsafe.Pointer(link)), uintptr(unsafe.Pointer(arg)))
			if e = osHR("IShellLinkW."+value.name, hr); e != nil {
				return e
			}
		}
		hr, _, _ := syscall.SyscallN(file.v[6], uintptr(unsafe.Pointer(file)), uintptr(unsafe.Pointer(p)), 1)
		return osHR("IPersistFile.Save", hr)
	})
	if err != nil {
		return err
	}
	dst, err := syscall.UTF16PtrFromString(s.path)
	if err != nil {
		return err
	}
	if err = syscall.MoveFile(p, dst); err != nil {
		return err
	}
	osNotifyPath(2, s.path) // SHCNE_CREATE
	return nil
}

func (s osShortcut) remove() (bool, error) {
	_, owned, err := s.inspect()
	if err != nil || !owned {
		return false, err
	}
	if err = os.Remove(s.path); err != nil {
		return false, err
	}
	osNotifyPath(4, s.path) // SHCNE_DELETE
	return true, nil
}

func osShortcuts(dir string) ([]osShortcut, osShortcut, error) {
	base, err := osFolder(&osProgramsID)
	if err != nil {
		return nil, osShortcut{}, err
	}
	desk, err := osFolder(&osDesktopID)
	if err != nil {
		return nil, osShortcut{}, err
	}
	menu := filepath.Join(base, osShellName)
	items := []osShortcut{}
	for _, pair := range [][2]string{
		{osShellName, "RFEStudio.exe"}, {"Примеры", "examples"},
		{"Инструкция", "START_RU.txt"}, {"Удалить RFE Studio", "Uninstall.exe"},
	} {
		items = append(items, osShortcut{filepath.Join(menu, pair[0]+".lnk"), filepath.Join(dir, pair[1])})
	}
	return items, osShortcut{filepath.Join(desk, osShellName+".lnk"), items[0].target}, nil
}

func osRegRead(h syscall.Handle, name string) string {
	key, _ := syscall.UTF16PtrFromString(name)
	var buf [32768]uint16
	size, kind := uint32(len(buf)*2), uint32(0)
	err := syscall.RegQueryValueEx(h, key, nil, &kind, (*byte)(unsafe.Pointer(&buf[0])), &size)
	if err != nil || kind != syscall.REG_SZ || size < 2 || size%2 != 0 {
		return ""
	}
	return syscall.UTF16ToString(buf[:size/2])
}

func osUninstallString(dir string) string { return `"` + filepath.Join(dir, "Uninstall.exe") + `"` }

func osOwnKey(h syscall.Handle, dir string) bool {
	return osSamePath(osRegRead(h, "InstallLocation"), dir) &&
		strings.EqualFold(osRegRead(h, "UninstallString"), osUninstallString(dir)) &&
		osRegRead(h, "DisplayName") == osShellName
}

// Distinguish an absent key from an inaccessible or foreign registration.
func osRegState(dir string) (exists, owned bool, err error) {
	var h syscall.Handle
	name, _ := syscall.UTF16PtrFromString(osShellKey)
	err = syscall.RegOpenKeyEx(syscall.HKEY_CURRENT_USER, name, 0, syscall.KEY_QUERY_VALUE, &h)
	if err == syscall.ERROR_FILE_NOT_FOUND || err == syscall.ERROR_PATH_NOT_FOUND {
		return false, false, nil
	}
	if err != nil {
		return false, false, err
	}
	defer syscall.RegCloseKey(h)
	return true, osOwnKey(h, dir), nil
}

func appRegistered(dir string) bool {
	_, ours, err := osRegState(filepath.Clean(dir))
	return err == nil && ours
}

func osDeleteKey() error {
	name, _ := syscall.UTF16PtrFromString(osShellKey)
	rc, _, _ := osRegDelete.Call(syscall.HKEY_CURRENT_USER, uintptr(unsafe.Pointer(name)))
	if rc != 0 && syscall.Errno(rc) != syscall.ERROR_FILE_NOT_FOUND {
		return syscall.Errno(rc)
	}
	return nil
}

func osRegisterKey(dir, version string, sizeKiB uint32) (err error) {
	key, _ := syscall.UTF16PtrFromString(osShellKey)
	var h syscall.Handle
	var disposition uint32
	rc, _, _ := osRegCreate.Call(syscall.HKEY_CURRENT_USER, uintptr(unsafe.Pointer(key)), 0, 0, 0,
		syscall.KEY_QUERY_VALUE|syscall.KEY_SET_VALUE, 0, uintptr(unsafe.Pointer(&h)), uintptr(unsafe.Pointer(&disposition)))
	if rc != 0 {
		return syscall.Errno(rc)
	}
	defer func() {
		syscall.RegCloseKey(h)
		if err != nil && disposition == 1 {
			err = errors.Join(err, osDeleteKey())
		}
	}()
	if disposition != 1 && !osOwnKey(h, dir) {
		return errors.New("Запись RFE Studio принадлежит другой установке")
	}
	put := func(name string, kind uint32, data unsafe.Pointer, size int) error {
		p, _ := syscall.UTF16PtrFromString(name)
		rc, _, _ := osRegSet.Call(uintptr(h), uintptr(unsafe.Pointer(p)), 0, uintptr(kind), uintptr(data), uintptr(size))
		if rc != 0 {
			return fmt.Errorf("%s: %w", name, syscall.Errno(rc))
		}
		return nil
	}
	values := [][2]string{
		{"DisplayName", osShellName}, {"InstallLocation", dir}, {"UninstallString", osUninstallString(dir)},
		{"DisplayVersion", version}, {"DisplayIcon", `"` + filepath.Join(dir, "RFEStudio.exe") + `",0`},
		{"InstallDate", time.Now().Format("20060102")},
	}
	for _, v := range values {
		text, e := syscall.UTF16FromString(v[1])
		if e != nil {
			return e
		}
		if e = put(v[0], syscall.REG_SZ, unsafe.Pointer(&text[0]), 2*len(text)); e != nil {
			return e
		}
	}
	for _, v := range []struct {
		name string
		n    uint32
	}{{"EstimatedSize", sizeKiB}, {"NoModify", 1}, {"NoRepair", 1}} {
		if e := put(v.name, syscall.REG_DWORD, unsafe.Pointer(&v.n), 4); e != nil {
			return e
		}
	}
	return nil
}

func registerApp(dir, version string, sizeKiB uint32, desktop bool) error {
	dir = filepath.Clean(dir)
	if !filepath.IsAbs(dir) || strings.ContainsAny(dir, "\x00\"") {
		return errors.New("Нужен полный путь установки")
	}
	present, owned, err := osRegState(dir)
	if err != nil {
		return err
	}
	if present && !owned {
		return errors.New("В списке программ уже есть другая установка RFE Studio")
	}
	return osWithCOM(func() (err error) {
		menu, desk, err := osShortcuts(dir)
		if err != nil {
			return err
		}
		if desktop {
			menu = append(menu, desk)
		}
		var todo, added []osShortcut
		for _, s := range menu {
			exists, ours, e := s.inspect()
			if e != nil {
				return e
			}
			if exists && !ours {
				return fmt.Errorf("Файл уже занят другим ярлыком или документом: %s", s.path)
			}
			if !exists {
				todo = append(todo, s)
			}
		}
		defer func() {
			if err != nil {
				for _, s := range added {
					_, e := s.remove()
					err = errors.Join(err, e)
				}
			}
		}()
		for _, s := range todo {
			if e := s.create(dir); e != nil {
				return fmt.Errorf("Ярлык %s: %w", s.path, e)
			}
			added = append(added, s)
		}
		if !desktop {
			if _, e := desk.remove(); e != nil {
				return e
			}
		}
		return osRegisterKey(dir, version, sizeKiB)
	})
}

func unregisterApp(dir string) error {
	dir = filepath.Clean(dir)
	if !filepath.IsAbs(dir) {
		return errors.New("Нужен полный путь установки")
	}
	return osWithCOM(func() error {
		menu, desk, err := osShortcuts(dir)
		if err != nil {
			return err
		}
		removed := false
		for _, s := range menu {
			ok, e := s.remove()
			removed = removed || ok
			err = errors.Join(err, e)
		}
		if removed {
			// RemoveDirectoryW only removes an empty directory, never files.
			folder := filepath.Dir(menu[0].path)
			p, e := syscall.UTF16PtrFromString(folder)
			if e == nil {
				e = syscall.RemoveDirectory(p)
			}
			if e != nil && e != syscall.ERROR_DIR_NOT_EMPTY && e != syscall.ERROR_PATH_NOT_FOUND && e != syscall.ERROR_FILE_NOT_FOUND {
				err = errors.Join(err, e)
			}
		}
		_, e := desk.remove()
		err = errors.Join(err, e)
		_, owned, e := osRegState(dir)
		if e == nil && owned && err == nil {
			e = osDeleteKey()
		}
		return errors.Join(err, e)
	})
}
