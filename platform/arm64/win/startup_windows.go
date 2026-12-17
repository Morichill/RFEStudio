// Win32 first-run assistance for the installed and portable launchers.
package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const importSpace uint64 = 2 << 30
const installFlags = "--install --no-distribution"

func systemWSL() (string, error) {
	// UAC must target the system binary, never a path from the archive or PATH.
	var buf [32768]uint16
	n, _, e := kernel.NewProc("GetSystemDirectoryW").Call(uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	if n == 0 || n >= uintptr(len(buf)) {
		return "", fmt.Errorf("Не найден системный каталог Windows. %v", e)
	}
	return filepath.Join(syscall.UTF16ToString(buf[:n]), "wsl.exe"), nil
}

func installed() bool { return exists(filepath.Join(exeDir, "installed.json")) }

// SHELLEXECUTEINFOW on Windows x64 and ARM64.
type shellInfo struct {
	Size, Mask                        uint32
	Owner                             uintptr
	Verb, File, Parameters, Directory *uint16
	Show                              int32
	Instance, IDList, Class, Key      uintptr
	Hotkey                            uint32
	Icon                              uintptr
	Process                           syscall.Handle
}

// Only the Windows WSL installer runs elevated. The launcher, server,
// environment import and project data stay under the original user.
func installWSL() (uint32, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	ole := syscall.NewLazyDLL("ole32.dll")
	hr, _, _ := ole.NewProc("CoInitializeEx").Call(0, 6)
	if int32(hr) >= 0 {
		defer ole.NewProc("CoUninitialize").Call()
	}
	info := shellInfo{Mask: 0x40 | 0x100 | 0x400, Verb: ptr("runas"), File: ptr(wsl), Parameters: ptr(installFlags), Directory: ptr(filepath.Dir(wsl)), Show: 1}
	info.Size = uint32(unsafe.Sizeof(info))
	ok, _, e := syscall.NewLazyDLL("shell32.dll").NewProc("ShellExecuteExW").Call(uintptr(unsafe.Pointer(&info)))
	if ok == 0 {
		if e == syscall.Errno(1223) {
			return 0, fmt.Errorf("Установка WSL отменена. Когда будете готовы, снова откройте RFE Studio с ярлыка.")
		}
		return 0, fmt.Errorf("Windows не запустила установку WSL. %v\nОбратитесь к администратору или выполните в PowerShell от имени администратора команду wsl %s.", e, installFlags)
	}
	if info.Process == 0 {
		return 0, fmt.Errorf("Дождитесь окончания установки WSL, перезагрузите компьютер и снова откройте RFE Studio.")
	}
	defer syscall.CloseHandle(info.Process)
	stage("Установка WSL 2", "Дождитесь завершения установки в окне Windows.")
	result, err := syscall.WaitForSingleObject(info.Process, 30*60*1000)
	if err != nil || result != syscall.WAIT_OBJECT_0 {
		return 0, fmt.Errorf("Не удалось дождаться установщика Windows. Завершите установку WSL в его окне и повторите запуск после перезагрузки.")
	}
	var code uint32
	if err = syscall.GetExitCodeProcess(info.Process, &code); err != nil {
		return 0, err
	}
	return code, nil
}

// Never parse localized diagnostic text to decide whether to elevate.
// A working distribution list also covers installations without --status.
func probe(args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	c := exec.CommandContext(ctx, wsl, args...)
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	b, err := c.Output()
	s := strings.TrimSpace(decode(b))
	if ctx.Err() != nil {
		err = ctx.Err()
	}
	if err != nil {
		var extra string
		if e, ok := err.(*exec.ExitError); ok {
			extra = decode(e.Stderr)
		}
		fmt.Fprintln(log, "WSL", args, err, s, extra)
	}
	return s, err
}

func wslReady() (bool, error) {
	if !exists(wsl) {
		return false, fmt.Errorf("В Windows отсутствует системный файл wsl.exe. Установите WSL 2 по инструкции Microsoft https://aka.ms/wslinstall и снова запустите приложение с ярлыка.")
	}
	_, e := probe("--status")
	if e == nil {
		return true, nil
	}
	out, second := probe("--list", "--quiet")
	if second == nil && out != "" {
		return true, nil
	}
	if e == context.DeadlineExceeded || second == context.DeadlineExceeded {
		return false, fmt.Errorf("WSL не отвечает. Проверьте wsl --status в PowerShell. Если обновление Windows ещё не завершено, дождитесь окончания и повторите запуск.")
	}
	return false, nil
}

func ensureWSL() (bool, error) {
	stage("Подготовка приложения", "Проверяем подсистему Windows для Linux.")
	ready, e := wslReady()
	if ready || e != nil {
		return ready, e
	}
	hideStage()
	if dialog("Не удалось подтвердить готовность WSL 2. Установить этот компонент Windows?\n\nWindows запросит права администратора. Для загрузки компонентов может потребоваться интернет и перезагрузка. Существующие среды останутся на месте.\n\nБудет выполнена команда wsl "+installFlags+".", 0x24) != 6 {
		return false, nil
	}
	code, e := installWSL()
	if e != nil {
		return false, e
	}
	fmt.Fprintln(log, "WSL installer exit:", code)
	if code != 0 && code != 3010 && code != 1641 {
		return false, fmt.Errorf("Windows не завершила установку WSL (код 0x%08X). Проверьте доступ к сети, включённую виртуализацию и права администратора. Если Windows ожидает перезагрузки, перезагрузите компьютер и повторите запуск.\n\nИнструкция Microsoft https://aka.ms/wslinstall", code)
	}
	if code == 0 {
		stage("Проверка WSL 2", "Проверяем готовность установленных компонентов.")
		if ok, _ := wslReady(); ok {
			return true, nil
		}
	}
	hideStage()
	dialog("Windows завершила установку компонентов WSL. Сохраните работу, перезагрузите компьютер и снова откройте RFE Studio с ярлыка. Автоматической перезагрузки не будет.", 0x40)
	return false, nil
}

func preflightImport(where string) error {
	var free uint64
	ok, _, e := diskStatus.Call(uintptr(unsafe.Pointer(ptr(where))), uintptr(unsafe.Pointer(&free)), 0, 0)
	if ok == 0 {
		return fmt.Errorf("Не удалось узнать свободное место для установки в %s. %v", where, e)
	}
	if free < importSpace {
		return fmt.Errorf("На диске папки %s свободно %.2f ГиБ. Освободите место, чтобы перед импортом было доступно не менее 2 ГиБ, и повторите запуск.", where, float64(free)/(1<<30))
	}
	return nil
}

func setup() (string, error) {
	ready, e := ensureWSL()
	if !ready || e != nil {
		return "", e
	}
	stage("Подготовка приложения", "Проверяем среду расчётов Meep.")
	list, listErr := probe("--list", "--quiet")
	if listErr == context.DeadlineExceeded {
		return "", fmt.Errorf("WSL не вернула список сред. Проверьте wsl -l -v и повторите запуск.")
	}
	has := func(d string) bool { return listErr == nil && inList(list, d) }
	if d := os.Getenv("OPTICS_DISTRO"); d != "" {
		if !has(d) {
			return "", fmt.Errorf("Указанная среда %s не найдена. Проверьте wsl -l -v и переменную OPTICS_DISTRO.", d)
		}
		return d, nil
	}
	if has(custom) {
		return custom, nil
	}
	for _, p := range []string{exeDir, folder, filepath.Join(folder, "win"), filepath.Join(folder, "arm")} {
		if src := filepath.Join(p, archive); exists(src) {
			if !installed() {
				hideStage()
				if dialog("Установить среду Meep 1.29.0 для WSL 2?\n\n"+filepath.Join(home, runtimeDir)+"\n\nПонадобится 2 ГиБ свободного места. Импорт может занять несколько минут.", 0x24) != 6 {
					return "", nil
				}
			}
			return custom, install(src)
		}
	}
	if !installed() && has("Debian") {
		return "Debian", nil
	}
	return "", fmt.Errorf("Не найден %s. Повторно запустите установщик RFE Studio для этой архитектуры, чтобы восстановить комплект.", archive)
}

func inList(list, want string) bool {
	for _, line := range strings.Split(list, "\n") {
		if strings.EqualFold(strings.TrimSpace(strings.ReplaceAll(line, "\x00", "")), want) {
			return true
		}
	}
	return false
}
