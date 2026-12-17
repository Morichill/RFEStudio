// Windows ARM64 launcher. No external Go dependencies, shell interpolation or downloaded code.
package main

import (
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"
	"unicode/utf16"
	"unsafe"
)

const title = "RFE Studio"
const custom = "OpticsStudio129ARM64"
const runtimeDir = "runtime-129-arm64"
const archive = "OpticsRuntime.tar.gz"
const port = "43861"
const address = "127.0.0.1:" + port
const base = "http://" + address

var expectedHash string // linked at build time
var user32 = syscall.NewLazyDLL("user32.dll")
var log *os.File
var folder, home, exeDir, wsl string
var client = &http.Client{Timeout: 2 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

func ptr(s string) *uint16 {
	p, _ := syscall.UTF16PtrFromString(strings.ReplaceAll(s, "\x00", ""))
	return p
}
func dialog(message string, style uintptr) uintptr {
	r, _, _ := user32.NewProc("MessageBoxW").Call(0, uintptr(unsafe.Pointer(ptr(message))), uintptr(unsafe.Pointer(ptr(title))), style|0x10000)
	return r
}
func exists(name string) bool { i, e := os.Stat(name); return e == nil && !i.IsDir() }
func run(exe string, args ...string) *exec.Cmd {
	c := exec.Command(exe, args...)
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return c
}
func decode(b []byte) string {
	if len(b) > 1 && (b[1] == 0 || b[0] == 255 || b[0] == 0) {
		words := make([]uint16, len(b)/2)
		for i := range words {
			words[i] = uint16(b[i*2]) + uint16(b[2*i+1])*256
		}
		return strings.TrimPrefix(string(utf16.Decode(words)), "\ufeff")
	}
	return string(b)
}
func install(src string) error {
	dir := filepath.Join(home, runtimeDir)
	stage("Проверка комплекта", "Проверяем свободное место и контрольную сумму среды Meep.")
	if info, e := os.ReadDir(dir); e == nil && len(info) > 0 {
		return fmt.Errorf("Папка %s уже содержит файлы. Проверьте в PowerShell список wsl -l -v. Не удаляйте файлы вручную. Инструкция по восстановлению находится в Launcher.md.", dir)
	} else if e != nil && !os.IsNotExist(e) {
		return e
	}
	if e := preflightImport(home); e != nil {
		return e
	}
	f, e := os.Open(src)
	if e != nil {
		return e
	}
	defer f.Close()
	h := sha256.New()
	if _, e = io.Copy(h, f); e != nil {
		return e
	}
	if expectedHash == "" || fmt.Sprintf("%x", h.Sum(nil)) != expectedHash {
		return fmt.Errorf("Контрольная сумма %s не совпала. Запустите установщик заново для восстановления комплекта.", archive)
	}
	if _, e = f.Seek(0, io.SeekStart); e != nil {
		return e
	}
	stage("Подготовка среды Meep", "Распаковываем проверенный архив во временную папку.")
	z, e := gzip.NewReader(f)
	if e != nil {
		return e
	}
	defer z.Close()
	tmp, e := os.CreateTemp(home, "runtime-*.tar")
	if e != nil {
		return e
	}
	defer os.Remove(tmp.Name())
	_, e = io.Copy(tmp, z)
	closeErr := tmp.Close()
	if e != nil {
		return e
	}
	if closeErr != nil {
		return closeErr
	}
	if info, e := os.ReadDir(dir); e == nil && len(info) > 0 {
		return fmt.Errorf("Папка %s уже занята. Проверьте wsl -l -v и предыдущую установку.", dir)
	}
	if e = os.MkdirAll(dir, 0700); e != nil {
		return e
	}
	stage("Установка среды Meep", "Регистрируем среду в WSL 2. Это может занять несколько минут.")
	out, e := run(wsl, "--import", custom, dir, tmp.Name(), "--version", "2").CombinedOutput()
	fmt.Fprintln(log, decode(out))
	if e != nil {
		return fmt.Errorf("Не удалось импортировать %s в WSL 2. Если WSL только что установлена, перезагрузите компьютер и откройте приложение с ярлыка. Иначе проверьте wsl --status, включённую виртуализацию и журнал.\n%.480s", custom, strings.TrimSpace(decode(out)))
	}
	return nil
}
func browser() string {
	for _, env := range []string{"ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"} {
		if dir := os.Getenv(env); dir != "" {
			for _, rel := range []string{`Microsoft\Edge\Application\msedge.exe`, `Google\Chrome\Application\chrome.exe`} {
				path := filepath.Join(dir, rel)
				if exists(path) {
					return path
				}
			}
		}
	}
	return ""
}
func stop(c *exec.Cmd, done chan error) {
	req, _ := http.NewRequest("POST", base+"/shutdown", nil)
	req.Header.Set("X-Optics", "1")
	if r, e := client.Do(req); e == nil {
		r.Body.Close()
	}
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		c.Process.Kill()
	}
}
func launch() error {
	b := browser()
	if b == "" {
		return fmt.Errorf("Нужен Microsoft Edge или Google Chrome для окна приложения.")
	}
	defer hideStage()
	ln, e := net.Listen("tcp4", address)
	if e != nil {
		return fmt.Errorf("Порт %s уже занят. Закройте предыдущий экземпляр RFE Studio.", port)
	}
	ln.Close()
	var d string
	if os.Getenv("OPTICS_DISTRO") != "" || os.Getenv("OPTICS_RUNTIME") == "wsl" {
		wsl, e = systemWSL()
		if e != nil {
			return e
		}
		d, e = setup()
		if e != nil || d == "" {
			return e
		}
		fmt.Fprintln(log, "WSL:", d)
	} else {
		if !exists(filepath.Join(folder, "runtime", "python.exe")) || !exists(filepath.Join(folder, "runtime", "meep", "_meep.pyd")) {
			return fmt.Errorf("Не найдена среда PyMeep для Windows. Повторите установку RFE Studio.")
		}
		fmt.Fprintln(log, "Native PyMeep:", runtime.GOARCH)
	}
	stage("Запуск Meep", "Проверяем ресурсы компьютера.")
	snapshot, stopMonitor := monitor(d)
	defer stopMonitor()
	c := serverCommand(d, snapshot)
	c.Stdout = log
	c.Stderr = log
	if e = c.Start(); e != nil {
		return e
	}
	stage("Запуск сервера", "Загружаем научные библиотеки. Окно откроется автоматически.")
	done := make(chan error, 1)
	go func() { done <- c.Wait() }()
	timeout := time.After(90 * time.Second)
	for {
		select {
		case <-done:
			return fmt.Errorf("Сервер остановлен при запуске. Проверьте путь к программе и наличие PyMeep.")
		case <-timeout:
			c.Process.Kill()
			return fmt.Errorf("Сервер %s не ответил за 90 с. Проверьте журнал запуска.", base)
		case <-time.After(250 * time.Millisecond):
		}
		r, e := client.Get(base + "/")
		if e != nil {
			continue
		}
		io.Copy(io.Discard, r.Body)
		r.Body.Close()
		if r.StatusCode == 200 {
			break
		}
	}
	defer stop(c, done)
	prof := filepath.Join(home, "Window")
	view := exec.Command(b, "--user-data-dir="+prof, "--app="+base+"/", "--no-first-run", "--no-default-browser-check", "--disable-background-mode", "--disable-sync", "--disable-background-networking", "--disable-extensions", "--window-size=1540,960")
	if e = view.Start(); e != nil {
		return e
	}
	hideStage()
	started := time.Now()
	exit := make(chan error, 1)
	go func() { exit <- view.Wait() }()
	select {
	case e := <-exit:
		if e != nil {
			return fmt.Errorf("Окно приложения закрылось с ошибкой. %w", e)
		}
		if time.Since(started) < 2*time.Second {
			dialog("Если окно приложения открылось в другом процессе, оставьте этот диалог открытым до завершения работы. Нажмите ОК, чтобы остановить сервер.", 0x40)
		}
	case <-done:
		done <- nil
		return fmt.Errorf("Локальный сервер завершил работу.")
	}
	return nil
}
func start() error {
	exe, e := os.Executable()
	if e != nil {
		return e
	}
	exeDir = filepath.Dir(exe)
	folder = exeDir
	if !exists(filepath.Join(folder, "app", "server.py")) {
		folder = filepath.Dir(folder)
	}
	if !exists(filepath.Join(folder, "app", "server.py")) {
		return fmt.Errorf("Не найден app/server.py. Запустите установщик для восстановления программы или распакуйте весь архив заново.")
	}
	home = filepath.Join(os.Getenv("LOCALAPPDATA"), "OpticsStudioARM64")
	if e = os.MkdirAll(home, 0700); e != nil {
		return e
	}
	log, e = os.Create(filepath.Join(home, "server.log"))
	if e != nil {
		return e
	}
	defer log.Close()
	if e = launch(); e != nil {
		return fmt.Errorf("%w\n\nЖурнал запуска\n%s", e, log.Name())
	}
	return nil
}
func main() {
	if len(os.Args) == 2 && os.Args[1] == "--preview-startup" {
		// Window-only smoke test. Never request elevation, import or run WSL.
		log = os.Stderr
		stage("Демонстрация окна запуска", "Проверка оформления и отображения русского текста.")
		time.Sleep(2 * time.Second)
		stage("Демонстрация второго этапа", "Проверка анимации. Окно закроется автоматически.")
		time.Sleep(2 * time.Second)
		hideStage()
		return
	}
	if len(os.Args) == 2 && os.Args[1] == gpuProbeArg {
		gpuProbe()
		return
	}
	mutex, _, err := syscall.NewLazyDLL("kernel32.dll").NewProc("CreateMutexW").Call(0, 0, uintptr(unsafe.Pointer(ptr(`Local\OpticsStudioDesktop129`))))
	if mutex != 0 {
		defer syscall.CloseHandle(syscall.Handle(mutex))
		if err == syscall.Errno(183) {
			dialog("RFE Studio уже открыт или устанавливается. Дождитесь окончания запуска.", 0x40)
			return
		}
	}
	if e := start(); e != nil {
		dialog(e.Error(), 0x10)
	}
}

// Windows host resources and the WSL guest have independent limits. A nil
// value is unavailable; a reported zero is meaningful and must stay zero.
const samplePeriod = 1500 * time.Millisecond
const gpuProbeArg = "--optics-gpu-probe"

type gpuInfo struct {
	Name       string  `json:"name"`
	Dedicated  uint64  `json:"dedicated_bytes"`
	Shared     uint64  `json:"shared_bytes"`
	Budget     *uint64 `json:"budget_bytes"`
	Used       *uint64 `json:"used_bytes"`
	Available  *uint64 `json:"available_bytes"`
	Integrated *bool   `json:"is_uma"`
}
type gpuCounters struct {
	GPUs      []gpuInfo `json:"gpus"`
	Available *uint64   `json:"vram_available"`
	Warnings  []string  `json:"warnings"`
}
type hostCounters struct {
	Version         int     `json:"version"`
	TS              float64 `json:"ts"`
	RamAvailable    *uint64 `json:"ram_available"`
	RamTotal        *uint64 `json:"ram_total"`
	CommitAvailable *uint64 `json:"commit_available"`
	DiskFree        *uint64 `json:"disk_free"`
	DiskTotal       *uint64 `json:"disk_total"`
	DiskPath        string  `json:"disk_path"`
	gpuCounters
}

var kernel = syscall.NewLazyDLL("kernel32.dll")
var memoryStatus = kernel.NewProc("GlobalMemoryStatusEx")
var diskStatus = kernel.NewProc("GetDiskFreeSpaceExW")

type memoryStatusEx struct {
	Length, Load                                       uint32
	TotalPhys, AvailPhys, TotalPageFile, AvailPageFile uint64
	TotalVirtual, AvailVirtual, AvailExtendedVirtual   uint64
}

func readHost(path, warning string, gpu gpuCounters) hostCounters {
	m := hostCounters{Version: 1, TS: float64(time.Now().UnixMilli()) / 1000, DiskPath: path, gpuCounters: gpu}
	m.Warnings = append([]string{}, gpu.Warnings...)
	if warning != "" {
		m.Warnings = append(m.Warnings, warning)
	}
	var s memoryStatusEx
	s.Length = uint32(unsafe.Sizeof(s))
	if ok, _, _ := memoryStatus.Call(uintptr(unsafe.Pointer(&s))); ok != 0 {
		m.RamTotal, m.RamAvailable, m.CommitAvailable = &s.TotalPhys, &s.AvailPhys, &s.AvailPageFile
	} else {
		m.Warnings = append(m.Warnings, "Windows не сообщила объём доступной оперативной памяти.")
	}
	var free, total uint64
	if ok, _, _ := diskStatus.Call(uintptr(unsafe.Pointer(ptr(path))), uintptr(unsafe.Pointer(&free)), uintptr(unsafe.Pointer(&total)), 0); ok != 0 {
		m.DiskFree, m.DiskTotal = &free, &total
	} else {
		m.Warnings = append(m.Warnings, "Не удалось измерить свободное место на диске Windows.")
	}
	return m
}

// WSL allows importing or moving a distro to a different drive. Read only
// the registered path and name under the current user's Lxss subkeys.
func regString(key syscall.Handle, name string) string {
	var size, typ uint32
	if syscall.RegQueryValueEx(key, ptr(name), nil, &typ, nil, &size) != nil || typ != syscall.REG_SZ || size < 2 || size > 65536 || size%2 != 0 {
		return ""
	}
	buf := make([]uint16, size/2)
	if syscall.RegQueryValueEx(key, ptr(name), nil, &typ, (*byte)(unsafe.Pointer(&buf[0])), &size) != nil {
		return ""
	}
	return syscall.UTF16ToString(buf)
}

func vhdDir(distro string) (string, string) {
	var key syscall.Handle
	if syscall.RegOpenKeyEx(syscall.HKEY_CURRENT_USER, ptr(`Software\Microsoft\Windows\CurrentVersion\Lxss`), 0, syscall.KEY_READ, &key) == nil {
		defer syscall.RegCloseKey(key)
		var name [256]uint16
		for i := uint32(0); ; i++ {
			n := uint32(len(name))
			if syscall.RegEnumKeyEx(key, i, &name[0], &n, nil, nil, nil, nil) != nil {
				break
			}
			var k syscall.Handle
			if syscall.RegOpenKeyEx(key, &name[0], 0, syscall.KEY_READ, &k) != nil {
				continue
			}
			match := strings.EqualFold(regString(k, "DistributionName"), distro)
			path := ""
			if match {
				path = regString(k, "BasePath")
			}
			syscall.RegCloseKey(k)
			if match && filepath.IsAbs(path) {
				if info, err := os.Stat(path); err == nil && info.IsDir() {
					return path, ""
				}
			}
		}
	}
	dir := filepath.Join(home, runtimeDir)
	if distro == custom && exists(filepath.Join(dir, "ext4.vhdx")) {
		return dir, ""
	}
	return home, "Путь к виртуальному диску WSL не определён. Показано место на диске LOCALAPPDATA."
}

func writeSnapshot(path string, m hostCounters) error {
	f, e := os.CreateTemp(filepath.Dir(path), ".optics-*.tmp")
	if e != nil {
		return e
	}
	defer os.Remove(f.Name())
	e = json.NewEncoder(f).Encode(m)
	closeErr := f.Close()
	if e != nil {
		return e
	}
	if closeErr != nil {
		return closeErr
	}
	// A DrvFs reader or a scanner may keep the destination open briefly.
	// Retain the previous complete file if replacement remains impossible.
	for i := 0; i < 5; i++ {
		if i > 0 {
			time.Sleep(time.Duration(i) * 15 * time.Millisecond)
		}
		e = os.Rename(f.Name(), path)
		if e == nil {
			return nil
		}
	}
	return e
}

func unknownGPU() gpuCounters {
	return gpuCounters{GPUs: []gpuInfo{}, Warnings: []string{"Windows не сообщила бюджет видеопамяти. Для расчёта на GPU действуют проверки WebGPU."}}
}

// Keep potentially slow or faulty graphics drivers in a separate process.
// Its output cannot hold up publishing the host RAM and disk measurements.
func watchGPU(ctx context.Context, samples chan<- gpuCounters) {
	defer close(samples)
	self, e := os.Executable()
	if e != nil {
		return
	}
	c := exec.CommandContext(ctx, self, gpuProbeArg)
	c.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	out, e := c.StdoutPipe()
	if e != nil {
		return
	}
	defer out.Close()
	if c.Start() != nil {
		return
	}
	defer c.Wait()
	dec := json.NewDecoder(out)
	for {
		var sample gpuCounters
		if dec.Decode(&sample) != nil {
			return
		}
		select {
		case samples <- sample:
		case <-ctx.Done():
			return
		}
	}
}

func monitor(distro string) (string, func()) {
	ctx, cancel := context.WithCancel(context.Background())
	path := filepath.Join(home, "host-metrics.json")
	dir, warning := home, ""
	if distro != "" {
		dir, warning = vhdDir(distro)
	}
	samples := make(chan gpuCounters, 1)
	go watchGPU(ctx, samples)
	gpu := unknownGPU()
	var updated time.Time
	failing := false
	publish := func() {
		if time.Since(updated) > 5*samplePeriod {
			gpu = unknownGPU()
		}
		e := writeSnapshot(path, readHost(dir, warning, gpu))
		if e != nil && !failing {
			fmt.Fprintln(log, "Host metrics:", e)
		}
		failing = e != nil
	}
	os.Remove(path)
	publish()
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(samplePeriod)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case next, ok := <-samples:
				if !ok {
					samples = nil
					gpu = unknownGPU()
					publish()
					continue
				}
				first := updated.IsZero()
				gpu, updated = next, time.Now()
				if first {
					publish()
				}
			case <-ticker.C:
				publish()
			}
		}
	}()
	return path, func() { cancel(); <-done; os.Remove(path) }
}

func wslEnv(value string) string {
	parts := []string{"OPTICS_HOST_METRICS/pu"}
	for _, part := range strings.Split(value, ":") {
		key, _, _ := strings.Cut(part, "/")
		if key != "" && !strings.EqualFold(key, "OPTICS_HOST_METRICS") && !strings.EqualFold(key, "OPTICS_HOST_REQUIRED") {
			parts = append(parts, part)
		}
	}
	return strings.Join(parts, ":")
}

func serverCommand(distro, path string) *exec.Cmd {
	if distro == "" {
		c := run(filepath.Join(folder, "runtime", "python.exe"), "-X", "utf8", "-B", "-u", filepath.Join(folder, "app", "server.py"), "--port", port)
		c.Dir = folder
		c.Env = append(os.Environ(), "OPTICS_HOST_REQUIRED=1", "OPTICS_HOST_METRICS="+path,
			"OPTICS_HOME="+filepath.Join(home, "state"))
		return c
	}
	args := []string{"-d", distro, "--cd", folder, "--exec", "/usr/bin/env", "LC_ALL=C.UTF-8", "PYTHONDONTWRITEBYTECODE=1", "MPLBACKEND=Agg", "OPTICS_HOST_REQUIRED=1"}
	// Prefer the actual automount root for the selected distro. Some minimal
	// WSL images omit /usr/bin/wslpath, so also supply WSLENV with path conversion.
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	translate := exec.CommandContext(ctx, wsl, "-d", distro, "--exec", "/usr/bin/wslpath", "-a", "-u", path)
	translate.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	b, e := translate.Output()
	p := strings.TrimRight(decode(b), "\r\n")
	if e == nil && strings.HasPrefix(p, "/") && !strings.ContainsAny(p, "\r\n\x00") {
		args = append(args, "OPTICS_HOST_METRICS="+p)
	} else if vol := filepath.VolumeName(path); distro == custom && len(vol) == 2 && vol[1] == ':' && filepath.IsAbs(path) {
		// The shipped appliance uses the default /mnt automount root.
		args = append(args, "OPTICS_HOST_METRICS=/mnt/"+strings.ToLower(vol[:1])+filepath.ToSlash(path[2:]))
	}
	args = append(args, "/usr/bin/python3", "-u", "app/server.py", "--port", port)
	c := run(wsl, args...)
	c.Env = append(os.Environ(), "WSLENV="+wslEnv(os.Getenv("WSLENV")), "OPTICS_HOST_METRICS="+path)
	return c
}

// Windows SDK dxgi.h, dxgi1_4.h and dxcore_interface.h, 64-bit ABI.
// All interface pointers are released on the probe's owning OS thread.
type comObject struct{ v *[17]uintptr }

func (o *comObject) release() {
	if o != nil {
		syscall.SyscallN(o.v[2], uintptr(unsafe.Pointer(o)))
	}
}
func createFactory(lib, proc string, iid *syscall.GUID) *comObject {
	p := syscall.NewLazyDLL(filepath.Join(os.Getenv("SystemRoot"), "System32", lib)).NewProc(proc)
	if p.Find() != nil {
		return nil
	}
	var result *comObject
	hr, _, _ := p.Call(uintptr(unsafe.Pointer(iid)), uintptr(unsafe.Pointer(&result)))
	if int32(hr) < 0 {
		return nil
	}
	return result
}

var iidDXGI = syscall.GUID{Data1: 0x770aae78, Data2: 0xf26f, Data3: 0x4dba, Data4: [8]byte{0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}}
var iidAdapter3 = syscall.GUID{Data1: 0x645967a4, Data2: 0x1392, Data3: 0x4310, Data4: [8]byte{0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}}
var iidDXCore = syscall.GUID{Data1: 0x78ee5945, Data2: 0xc36e, Data3: 0x4b13, Data4: [8]byte{0xa6, 0x69, 0x00, 0x5d, 0xd1, 0x1c, 0x0f, 0x06}}
var iidCoreAdapter = syscall.GUID{Data1: 0xf0db4c7f, Data2: 0xfe5a, Data3: 0x42a2, Data4: [8]byte{0xbd, 0x62, 0xf2, 0xa6, 0xcf, 0x6f, 0xc8, 0x3e}}

type adapterDesc1 struct {
	Description                                   [128]uint16
	Vendor, Device, Subsystem, Revision           uint32
	DedicatedVideo, DedicatedSystem, SharedSystem uint64
	LUID                                          [2]uint32
	Flags                                         uint32
}
type videoMemoryInfo struct {
	Budget, CurrentUsage, AvailableForReservation, CurrentReservation uint64
}

func integratedGPU(core *comObject, luid *[2]uint32) *bool {
	if core == nil {
		return nil
	}
	var adapter *comObject
	// IDXCoreAdapterFactory::GetAdapterByLuid
	hr, _, _ := syscall.SyscallN(core.v[4], uintptr(unsafe.Pointer(core)), uintptr(unsafe.Pointer(luid)), uintptr(unsafe.Pointer(&iidCoreAdapter)), uintptr(unsafe.Pointer(&adapter)))
	if int32(hr) < 0 || adapter == nil {
		return nil
	}
	defer adapter.release()
	var b byte
	// IDXCoreAdapter::GetProperty(DXCoreAdapterProperty::IsIntegrated)
	hr, _, _ = syscall.SyscallN(adapter.v[6], uintptr(unsafe.Pointer(adapter)), 12, 1, uintptr(unsafe.Pointer(&b)))
	if int32(hr) < 0 {
		return nil
	}
	ok := b != 0
	return &ok
}

func setBudget(g *gpuInfo, m videoMemoryInfo) {
	available := uint64(0)
	if m.Budget > m.CurrentUsage {
		available = m.Budget - m.CurrentUsage
	}
	g.Budget, g.Used, g.Available = &m.Budget, &m.CurrentUsage, &available
}

func (r *gpuCounters) addAdapter(info gpuInfo) {
	r.GPUs = append(r.GPUs, info)
	if info.Integrated != nil && !*info.Integrated && info.Available != nil && (r.Available == nil || *info.Available > *r.Available) {
		r.Available = info.Available
	}
}

func gpuDetails(adapter, core *comObject) *gpuInfo {
	defer adapter.release()
	var desc adapterDesc1
	hr, _, _ := syscall.SyscallN(adapter.v[10], uintptr(unsafe.Pointer(adapter)), uintptr(unsafe.Pointer(&desc)))
	if int32(hr) < 0 || desc.Flags&2 != 0 {
		return nil
	} // DXGI_ADAPTER_FLAG_SOFTWARE
	g := &gpuInfo{Name: syscall.UTF16ToString(desc.Description[:]), Dedicated: desc.DedicatedVideo, Shared: desc.SharedSystem, Integrated: integratedGPU(core, &desc.LUID)}
	var a3 *comObject
	hr, _, _ = syscall.SyscallN(adapter.v[0], uintptr(unsafe.Pointer(adapter)), uintptr(unsafe.Pointer(&iidAdapter3)), uintptr(unsafe.Pointer(&a3)))
	if int32(hr) < 0 || a3 == nil {
		return g
	}
	defer a3.release()
	// IDXGIAdapter3::QueryVideoMemoryInfo(node 0, LOCAL). This budget
	// applies to this process only, not to all applications or the guest.
	var m videoMemoryInfo
	hr, _, _ = syscall.SyscallN(a3.v[14], uintptr(unsafe.Pointer(a3)), 0, 0, uintptr(unsafe.Pointer(&m)))
	if int32(hr) >= 0 {
		setBudget(g, m)
	}
	return g
}

func queryGPU(dxgi, core *comObject) gpuCounters {
	r := gpuCounters{GPUs: []gpuInfo{}, Warnings: []string{}}
	for i := uintptr(0); i < 64; i++ {
		var adapter *comObject
		hr, _, _ := syscall.SyscallN(dxgi.v[12], uintptr(unsafe.Pointer(dxgi)), i, uintptr(unsafe.Pointer(&adapter)))
		if int32(hr) < 0 || adapter == nil {
			break
		}
		if info := gpuDetails(adapter, core); info != nil {
			r.addAdapter(*info)
		}
	}
	if len(r.GPUs) == 0 {
		return unknownGPU()
	}
	if r.Available == nil {
		r.Warnings = append(r.Warnings, "Нет данных о бюджете дискретной видеопамяти. Общая память GPU не прибавляется к RAM.")
	} else {
		r.Warnings = append(r.Warnings, "DXGI сообщает бюджет процесса Windows. Свободная VRAM всей системы может отличаться.")
	}
	return r
}

func gpuProbe() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	factory := createFactory("dxgi.dll", "CreateDXGIFactory1", &iidDXGI)
	if factory == nil {
		return
	}
	defer factory.release()
	core := createFactory("dxcore.dll", "DXCoreCreateAdapterFactory", &iidDXCore)
	defer core.release()
	enc := json.NewEncoder(os.Stdout)
	ticker := time.NewTicker(samplePeriod)
	defer ticker.Stop()
	for {
		if enc.Encode(queryGPU(factory, core)) != nil {
			return
		}
		<-ticker.C
	}
}
