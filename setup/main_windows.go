//go:build windows

package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"syscall"
	"unsafe"
)

var (
	ui                                                                                                                = syscall.NewLazyDLL("user32.dll")
	kernel32                                                                                                          = syscall.NewLazyDLL("kernel32.dll")
	gdi                                                                                                               = syscall.NewLazyDLL("gdi32.dll")
	sendMsg                                                                                                           = ui.NewProc("SendMessageW")
	postMsg                                                                                                           = ui.NewProc("PostMessageW")
	textSet                                                                                                           = ui.NewProc("SetWindowTextW")
	setShow                                                                                                           = ui.NewProc("ShowWindow")
	setEnabled                                                                                                        = ui.NewProc("EnableWindow")
	instance, ico, brush, inkFont, headFont, smallFont, subFont                                                       uintptr
	hwnd, primary, cancel, desktopCheck, autoCheck, opTitle, description, pathTitle, pathText, note, progress, status uintptr
	caption, home, folder, exe, arch, runTitle                                                                        string
	old                                                                                                               *manifest
	packageData                                                                                                       assets
	isBusy, finished, openNow                                                                                         bool
	result                                                                                                            = make(chan outcome, 1)
	reportQ                                                                                                           = make(chan update, 256)
	stopFlag                                                                                                          atomic.Bool
	dpi                                                                                                               int = 96
)

const (
	eventUpdate = 0x8001
	eventDone   = 0x8002
	winWidth    = 625
	winHeight   = 462
)

type outcome struct {
	kept   string
	err    error
	launch bool
}
type update struct {
	percent int
	line    string
}
type rect struct{ L, T, R, B int32 }
type wndClass struct {
	Style                         uint32
	Proc                          uintptr
	ClsExtra, WndExtra            int32
	Instance, Icon, Cursor, Brush uintptr
	Menu, Name                    *uint16
}
type message struct {
	Hwnd    uintptr
	Message uint32
	W, L    uintptr
	Time    uint32
	X, Y    int32
	Private uint32
}

func ws(s string) *uint16 {
	p, _ := syscall.UTF16PtrFromString(strings.ReplaceAll(s, "\x00", ""))
	return p
}
func px(n int) int { return (n*dpi + 48) / 96 }
func boolNum(b bool) uintptr {
	if b {
		return 1
	}
	return 0
}
func setTitle(h uintptr, s string) { textSet.Call(h, uintptr(unsafe.Pointer(ws(s)))) }
func showControl(h uintptr, b bool) {
	if b {
		setShow.Call(h, 5)
	} else {
		setShow.Call(h, 0)
	}
}
func showMsg(s string, style uintptr) uintptr {
	r, _, _ := ui.NewProc("MessageBoxW").Call(hwnd, uintptr(unsafe.Pointer(ws(s))), uintptr(unsafe.Pointer(ws(caption))), style|0x10000)
	return r
}
func setFocus(h uintptr) { ui.NewProc("SetFocus").Call(h) }
func font(size, weight int) uintptr {
	h, _, _ := gdi.NewProc("CreateFontW").Call(uintptr(-px(size)), 0, 0, 0, uintptr(weight), 0, 0, 0, 1, 0, 0, 5, 0, uintptr(unsafe.Pointer(ws("Segoe UI"))))
	return h
}
func control(class, text string, x, y, w, h int, style, id, font uintptr) uintptr {
	obj, _, _ := ui.NewProc("CreateWindowExW").Call(0, uintptr(unsafe.Pointer(ws(class))), uintptr(unsafe.Pointer(ws(text))), 0x50000000|style,
		uintptr(px(x)), uintptr(px(y)), uintptr(px(w)), uintptr(px(h)), hwnd, id, instance, 0)
	sendMsg.Call(obj, 0x30, font, 1)
	return obj
}
func label(s string, x, y, w, h int, style, f uintptr) uintptr {
	return control("STATIC", s, x, y, w, h, style|0x80, 0, f)
}
func checked(h uintptr) bool     { v, _, _ := sendMsg.Call(h, 0xf0, 0, 0); return v == 1 }
func setCheck(h uintptr, b bool) { sendMsg.Call(h, 0xf1, boolNum(b), 0) }

var browse, location uintptr

func installedLocation(fallback string) (string, error) {
	var h syscall.Handle
	e := syscall.RegOpenKeyEx(syscall.HKEY_CURRENT_USER, ws(osShellKey), 0, syscall.KEY_QUERY_VALUE, &h)
	if e == syscall.ERROR_FILE_NOT_FOUND || e == syscall.ERROR_PATH_NOT_FOUND {
		return fallback, nil
	}
	if e != nil {
		return "", e
	}
	defer syscall.RegCloseKey(h)
	path := osRegRead(h, "InstallLocation")
	if !filepath.IsAbs(path) || !osOwnKey(h, path) || !strings.EqualFold(filepath.Base(path), appName) {
		return "", errors.New("Не удалось проверить папку установленной RFE Studio.")
	}
	return filepath.Clean(path), nil
}
func chooseLocation() {
	if browse == 0 || isBusy || finished {
		return
	}
	err := osWithCOM(func() error {
		var name, path [260]uint16
		type browser struct {
			owner, root     uintptr
			display, title  *uint16
			flags           uint32
			callback, param uintptr
			image           int32
		}
		b := browser{owner: hwnd, display: &name[0], title: ws("Выберите папку для установки RFE Studio"), flags: 0x51}
		item, _, _ := osShell32.NewProc("SHBrowseForFolderW").Call(uintptr(unsafe.Pointer(&b)))
		runtime.KeepAlive(b)
		if item == 0 {
			return nil
		}
		defer osOle32.NewProc("CoTaskMemFree").Call(item)
		ok, _, _ := osShell32.NewProc("SHGetPathFromIDListW").Call(item, uintptr(unsafe.Pointer(&path[0])))
		if ok == 0 {
			return errors.New("Выберите папку на локальном диске.")
		}
		setTitle(location, syscall.UTF16ToString(path[:]))
		return nil
	})
	if err != nil {
		showMsg(err.Error(), 0x30)
	}
	setFocus(primary)
}
func checkDestination() error {
	if location != 0 {
		var buf [32768]uint16
		ui.NewProc("GetWindowTextW").Call(location, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
		base := filepath.Clean(strings.TrimSpace(syscall.UTF16ToString(buf[:])))
		if !filepath.IsAbs(base) || len(filepath.VolumeName(base)) != 2 || strings.ContainsAny(base[2:], "<>:\"|?*") {
			return errors.New("Введите полный путь на локальном диске.")
		}
		if !strings.EqualFold(filepath.Base(base), appName) {
			base = filepath.Join(base, appName)
		}
		if len(syscall.StringToUTF16(base)) > 170 {
			return errors.New("Укажите более короткий путь для файлов приложения.")
		}
		folder = base
		if m, e := metadata(folder); e != nil {
			return e
		} else if m != nil {
			return errors.New("Здесь уже есть копия программы. Выберите другую папку.")
		}
	}
	parent := filepath.Dir(folder)
	for {
		_, e := os.Stat(parent)
		if e == nil {
			break
		}
		if !os.IsNotExist(e) || filepath.Dir(parent) == parent {
			return e
		}
		parent = filepath.Dir(parent)
	}
	n, e := pcFree(parent)
	if e != nil {
		return e
	}
	need := uint64(370 * MiB)
	if old == nil {
		if strings.EqualFold(filepath.VolumeName(home), filepath.VolumeName(parent)) {
			need += 2048 * MiB
		} else {
			free, e := pcFree(home)
			if e != nil {
				return e
			}
			if free < 2048*MiB {
				return fmt.Errorf("Для WSL в профиле Windows нужно 2048 МиБ. Свободно %d МиБ.", free/MiB)
			}
		}
	}
	if n < need {
		return fmt.Errorf("Недостаточно места на диске %s Требуется %d МиБ. Свободно %d МиБ.", filepath.VolumeName(parent), need/MiB, n/MiB)
	}
	return nil
}
func makeControls() {
	inkFont = font(15, 400)
	headFont = font(25, 650)
	subFont = font(20, 600)
	smallFont = font(14, 400)
	iconView := control("STATIC", "", 28, 19, 48, 48, 3|0x40, 0, 0)
	sendMsg.Call(iconView, 0x0170, ico, 0) // STM_SETICON
	label("RFE Studio", 91, 12, 365, 35, 0, headFont)
	label("Версия "+displayVersion+"     /     Windows 11     /     "+arch, 92, 49, 385, 24, 0, smallFont)
	label("Meep 1.29", 451, 32, 144, 24, 2, inkFont)
	control("STATIC", "", 0, 86, winWidth, 2, 0x10, 0, 0)
	heading := "Установка для текущего пользователя"
	summary := "В комплект входят Meep, справочники материалов и примеры. В меню «Пуск» появятся ярлыки программы, примеров и инструкции."
	runTitle = "Установить"
	desktop := true
	if old != nil {
		heading = "Обновление и восстановление"
		summary = "Мастер проверит пакет и заменит файлы программы. Проекты, библиотеки пользователя и настройки сохранятся."
		runTitle = "Обновить"
		desktop = old.Desktop
	}
	if uninstall {
		heading = "Удалить RFE Studio?"
		summary = "Мастер удалит файлы программы, её ярлыки и запись из списка установленных приложений Windows."
		runTitle = "Удалить"
	}
	opTitle = label(heading, 30, 106, 565, 34, 0, subFont)
	description = label(summary, 30, 150, 565, 52, 0, inkFont)
	pathTitle = label("Папка приложения", 30, 211, 565, 21, 0, smallFont)
	pathText = label(folder, 30, 235, 565, 25, 0x8000, inkFont)
	if !uninstall && old == nil {
		setTitle(pathTitle, "Папка установки · внутри будет создана папка RFE Studio")
		showControl(pathText, false)
		location = control("EDIT", filepath.Dir(folder), 30, 235, 450, 27, 0x10000|0x800000|0x80, 304, inkFont)
		browse = control("BUTTON", "Обзор…", 488, 233, 107, 30, 0x10000, 305, inkFont)
	}
	if !uninstall {
		desktopCheck = control("BUTTON", "Создать ярлык на рабочем столе", 29, 273, 564, 25, 0x10003, 301, inkFont)
		autoCheck = control("BUTTON", "Открыть RFE Studio после установки", 29, 304, 564, 25, 0x10003, 302, inkFont)
		setCheck(desktopCheck, desktop)
		setCheck(autoCheck, true)
	}
	noteText := "При первом запуске программа подготовит среду WSL 2. Для установки компонента Windows могут потребоваться интернет и перезагрузка."
	if uninstall {
		noteText = "Проекты, библиотеки, профиль окна и вычислительная среда WSL 2 останутся на компьютере. При повторной установке их можно будет использовать снова."
	}
	note = label(noteText, 30, 343, 565, 50, 0, smallFont)
	if uninstall {
		ui.NewProc("MoveWindow").Call(note, uintptr(px(30)), uintptr(px(283)), uintptr(px(565)), uintptr(px(90)), 1)
	}
	progress = control("msctls_progress32", "", 30, 226, 563, 15, 1, 303, inkFont)
	status = label("", 30, 255, 565, 50, 0, smallFont)
	showControl(progress, false)
	showControl(status, false)
	control("STATIC", "", 0, 398, winWidth, 2, 0x10, 0, 0)
	primary = control("BUTTON", runTitle, 325, 413, 153, 34, 0x10001, 1, inkFont)
	cancel = control("BUTTON", "Отмена", 487, 413, 108, 34, 0x10000, 2, inkFont)
	if uninstall {
		setFocus(cancel)
	} else {
		setFocus(primary)
	}
}

func pcFree(dir string) (uint64, error) {
	var n uint64
	r, _, err := kernel32.NewProc("GetDiskFreeSpaceExW").Call(uintptr(unsafe.Pointer(ws(dir))), uintptr(unsafe.Pointer(&n)), 0, 0)
	if r == 0 {
		return 0, err
	}
	return n, nil
}

func begin() {
	if finished {
		ui.NewProc("DestroyWindow").Call(hwnd)
		return
	}
	if isBusy {
		return
	}
	if !uninstall {
		if err := checkDestination(); err != nil {
			showMsg(err.Error(), 0x30)
			return
		}
	}
	desktop, auto := false, false
	if !uninstall {
		desktop = checked(desktopCheck)
		auto = checked(autoCheck)
	}
	isBusy = true
	stopFlag.Store(false)
	for _, h := range []uintptr{location, browse, pathTitle, pathText, desktopCheck, autoCheck, note} {
		if h != 0 {
			showControl(h, false)
		}
	}
	setEnabled.Call(primary, 0)
	if uninstall {
		setEnabled.Call(cancel, 0)
		setTitle(opTitle, "Удаление программы")
	} else {
		setTitle(opTitle, "Установка программы")
	}
	setTitle(description, "Дождитесь завершения операции.")
	showControl(progress, true)
	showControl(status, true)
	setTitle(status, "Подготовка…")
	sendMsg.Call(progress, 0x402, 0, 0)
	go func() {
		last := -1
		progressUpdate := func(n int, s string) error {
			if stopFlag.Load() && n <= 90 {
				return interrupted
			}
			if n != last {
				last = n
				reportQ <- update{n, s}
				postMsg.Call(hwnd, eventUpdate, 0, 0)
			}
			return nil
		}
		p := platform{registerApp, unregisterApp, appRegistered}
		var r outcome
		if uninstall {
			r.kept, r.err = removeApp(folder, p, progressUpdate)
		} else {
			r.kept, r.err = installApp(packageData, folder, desktop, p, progressUpdate)
		}
		r.launch = auto && r.err == nil && r.kept == ""
		result <- r
		postMsg.Call(hwnd, eventDone, 0, 0)
	}()
}
func complete(r outcome) {
	isBusy = false
	finished = true
	showControl(progress, false)
	showControl(status, false)
	setEnabled.Call(primary, 1)
	showControl(cancel, false)
	setTitle(primary, "Готово")
	switch {
	case errors.Is(r.err, interrupted):
		setTitle(opTitle, "Установка отменена")
		setTitle(description, "Файлы программы остались без изменений.")
	case r.err != nil:
		setTitle(opTitle, "Операция не завершена")
		setTitle(description, "Проверьте указанную причину и повторите операцию.")
		showMsg(r.err.Error(), 0x10)
	case r.launch:
		openNow = true
		ui.NewProc("DestroyWindow").Call(hwnd)
		return
	default:
		if uninstall {
			setTitle(opTitle, "Программа удалена")
			setTitle(description, "Среда WSL 2 и пользовательские данные сохранены.")
		} else {
			setTitle(opTitle, "Установка завершена")
			setTitle(description, "Открыть RFE Studio можно через меню «Пуск».")
			if checked(desktopCheck) {
				setTitle(description, "Открыть RFE Studio можно с рабочего стола или через меню «Пуск».")
			}
			if checked(autoCheck) {
				setTitle(primary, "Запустить")
				openNow = true
			}
		}
		if r.kept != "" {
			setTitle(pathTitle, "Дополнительные или изменённые файлы оставлены в папке")
			setTitle(pathText, r.kept)
			showControl(pathTitle, true)
			showControl(pathText, true)
			showMsg("Дополнительные или изменённые файлы оставлены в папке\n\n"+r.kept, 0x40)
		}
	}
	setFocus(primary)
}
func quit() {
	if isBusy {
		if !uninstall {
			stopFlag.Store(true)
			setEnabled.Call(cancel, 0)
		}
		return
	}
	openNow = false
	ui.NewProc("DestroyWindow").Call(hwnd)
}

func handle(h uintptr, msg uint32, w, l uintptr) uintptr {
	switch msg {
	case 0x111:
		switch w & 0xffff {
		case 305:
			chooseLocation()
		case 1:
			begin()
		case 2:
			quit()
		}
		return 0
	case 0x138, 0x135:
		col := uintptr(0x392914)
		if l == note || l == pathTitle || l == status {
			col = 0x735b45
		}
		gdi.NewProc("SetBkMode").Call(w, 1)
		gdi.NewProc("SetTextColor").Call(w, col)
		return brush
	case 0x10:
		quit()
		return 0
	case 2:
		ui.NewProc("PostQuitMessage").Call(0)
		return 0
	case eventUpdate:
		select {
		case u := <-reportQ:
			setTitle(status, fmt.Sprintf("%s     %d %%", u.line, u.percent))
			sendMsg.Call(progress, 0x402, uintptr(u.percent), 0)
			if u.percent >= 90 {
				setEnabled.Call(cancel, 0)
			}
		default:
		}
		return 0
	case eventDone:
		select {
		case r := <-result:
			complete(r)
		default:
		}
		return 0
	}
	ret, _, _ := ui.NewProc("DefWindowProcW").Call(h, uintptr(msg), w, l)
	return ret
}

func wizard() error {
	init := struct{ Size, Class uint32 }{8, 0x4000 | 0x20}
	syscall.NewLazyDLL("comctl32.dll").NewProc("InitCommonControlsEx").Call(uintptr(unsafe.Pointer(&init)))
	instance, _, _ = kernel32.NewProc("GetModuleHandleW").Call(0)
	dc, _, _ := ui.NewProc("GetDC").Call(0)
	if dc != 0 {
		d, _, _ := gdi.NewProc("GetDeviceCaps").Call(dc, 88)
		if d >= 72 && d <= 768 {
			dpi = int(d)
		}
		ui.NewProc("ReleaseDC").Call(0, dc)
	}
	cls := ws("OpticsStudioSetupWindow")
	cursor, _, _ := ui.NewProc("LoadCursorW").Call(0, 32512)
	ico, _, _ = ui.NewProc("LoadImageW").Call(instance, 1, 1, uintptr(px(48)), uintptr(px(48)), 0)
	brush, _, _ = gdi.NewProc("GetStockObject").Call(0)
	c := wndClass{Proc: syscall.NewCallback(handle), Instance: instance, Cursor: cursor, Icon: ico, Brush: brush, Name: cls}
	if ok, _, e := ui.NewProc("RegisterClassW").Call(uintptr(unsafe.Pointer(&c))); ok == 0 {
		return e
	}
	style := uintptr(0x02ca0000)
	rc := rect{0, 0, int32(px(winWidth)), int32(px(winHeight))}
	ui.NewProc("AdjustWindowRectEx").Call(uintptr(unsafe.Pointer(&rc)), style, 0, 0)
	work := rect{0, 0, 1280, 720}
	ui.NewProc("SystemParametersInfoW").Call(0x30, 0, uintptr(unsafe.Pointer(&work)), 0)
	w, h := rc.R-rc.L, rc.B-rc.T
	x := work.L + max(0, (work.R-work.L-w)/2)
	y := work.T + max(0, (work.B-work.T-h)/2)
	var err error
	hwnd, _, err = ui.NewProc("CreateWindowExW").Call(0, uintptr(unsafe.Pointer(cls)), uintptr(unsafe.Pointer(ws(caption))), style,
		uintptr(x), uintptr(y), uintptr(w), uintptr(h), 0, 0, instance, 0)
	if hwnd == 0 {
		return err
	}
	makeControls()
	if primary == 0 || cancel == 0 {
		return errors.New("Не удалось создать элементы окна.")
	}
	setShow.Call(hwnd, 5)
	ui.NewProc("UpdateWindow").Call(hwnd)
	if uninstall {
		setFocus(cancel)
	} else {
		setFocus(primary)
	}
	var m message
	for {
		r, _, e := ui.NewProc("GetMessageW").Call(uintptr(unsafe.Pointer(&m)), 0, 0, 0)
		if int32(r) < 0 {
			return e
		}
		if r == 0 {
			break
		}
		if m.Message == 0x100 && m.W == 27 {
			quit()
			continue
		}
		if m.Message == 0x100 && m.W == 13 {
			focus, _, _ := ui.NewProc("GetFocus").Call()
			if browse != 0 && focus == browse {
				chooseLocation()
			} else if focus == cancel {
				quit()
			} else if focus == primary || !uninstall {
				begin()
			}
			continue
		}
		if hit, _, _ := ui.NewProc("IsDialogMessageW").Call(hwnd, uintptr(unsafe.Pointer(&m))); hit != 0 {
			continue
		}
		ui.NewProc("TranslateMessage").Call(uintptr(unsafe.Pointer(&m)))
		ui.NewProc("DispatchMessageW").Call(uintptr(unsafe.Pointer(&m)))
	}
	hwnd = 0
	return nil
}

// Run the uninstaller from a private temporary directory. The working directory
// and executable must both be outside the tree being retired.
func detach() error {
	sub, e := os.MkdirTemp("", "Optics-Uninstall-")
	if e != nil {
		return e
	}
	target := filepath.Join(sub, "Uninstall.exe")
	f, e := os.Open(exe)
	if e != nil {
		return e
	}
	defer f.Close()
	w, e := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0700)
	if e != nil {
		return e
	}
	_, e = io.Copy(w, f)
	done := w.Close()
	if e != nil {
		return e
	}
	if done != nil {
		return done
	}
	c := exec.Command(target, "--remove-copy")
	c.Dir = sub
	if e = c.Start(); e != nil {
		os.Remove(target)
		os.Remove(sub)
		return e
	}
	return c.Process.Release()
}
func retireTemp() {
	dir := filepath.Dir(exe)
	if !strings.HasPrefix(filepath.Base(dir), "Optics-Uninstall-") || !strings.EqualFold(filepath.Dir(dir), filepath.Clean(os.TempDir())) {
		return
	}
	// Windows may keep the running file mapped. If so, only this temporary
	// copy remains, to be reclaimed by Windows temporary-file cleanup.
	os.Remove(exe)
	os.Remove(dir)
}
func nativeArch() string {
	// GetNativeSystemInfo can report the emulated CPU to an x64 process.
	query := kernel32.NewProc("IsWow64Process2")
	if query.Find() == nil {
		var process, machine uint16
		ok, _, _ := query.Call(^uintptr(0), uintptr(unsafe.Pointer(&process)), uintptr(unsafe.Pointer(&machine)))
		if ok != 0 {
			switch machine {
			case 0xaa64:
				return "arm64"
			case 0x8664:
				return "amd64"
			}
		}
	}
	var info [64]byte
	kernel32.NewProc("GetNativeSystemInfo").Call(uintptr(unsafe.Pointer(&info[0])))
	switch info[0] {
	case 12:
		return "arm64"
	case 9:
		return "amd64"
	}
	return ""
}
func job() error {
	var e error
	exe, e = os.Executable()
	if e != nil {
		return e
	}
	home, e = userLocal()
	if e != nil {
		return e
	}
	folder, e = installedLocation(filepath.Join(home, "Programs", appName))
	if e != nil {
		return e
	}
	if uninstall {
		if len(os.Args) == 1 {
			if !osSamePath(exe, filepath.Join(folder, "Uninstall.exe")) {
				return errors.New("Удаление доступно через параметры Windows или меню «Пуск».")
			}
			return detach()
		}
		if len(os.Args) != 2 || os.Args[1] != "--remove-copy" || osSamePath(exe, filepath.Join(folder, "Uninstall.exe")) {
			return errors.New("Запустите удаление через меню «Пуск».")
		}
		defer retireTemp()
	}
	if !uninstall && nativeArch() == "arm64" && runtime.GOARCH == "amd64" {
		return errors.New("На этом компьютере установлен процессор ARM64. Запустите установщик RFE Studio для ARM64.")
	}
	if !uninstall {
		packageData, e = packageAssets()
		if e != nil {
			return e
		}
	}
	name := ws(`Local\OpticsStudioDesktop129`)
	lock, _, err := kernel32.NewProc("CreateMutexW").Call(0, 0, uintptr(unsafe.Pointer(name)))
	if lock == 0 {
		return err
	}
	defer syscall.CloseHandle(syscall.Handle(lock))
	if err == syscall.Errno(183) {
		return errors.New("Закройте RFE Studio или дождитесь завершения другой установки, затем повторите попытку.")
	}
	old, e = metadata(folder)
	if e != nil && !uninstall && !appRegistered(folder) {
		old = nil
		e = nil
	}
	if e != nil {
		return e
	}
	if uninstall && old == nil {
		return errors.New("Приложение уже удалено.")
	}
	return wizard()
}
func main() {
	runtime.LockOSThread()
	caption = "Установка RFE Studio"
	if uninstall {
		caption = "Удаление RFE Studio"
	}
	arch = "x64"
	if runtime.GOARCH == "arm64" {
		arch = "ARM64"
	}
	if e := job(); e != nil {
		showMsg(e.Error(), 0x10)
		return
	}
	if openNow {
		c := exec.Command(filepath.Join(folder, "RFEStudio.exe"))
		c.Dir = folder
		if e := c.Start(); e != nil {
			showMsg("Программа установлена. Запустите её через меню «Пуск».\n"+e.Error(), 0x30)
		} else {
			c.Process.Release()
		}
	}
}
