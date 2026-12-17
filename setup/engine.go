package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

const displayVersion = "3.5.0"
const productID = "OpticsStudio.Desktop.129"
const markerName = "installed.json"
const appName = "RFE Studio"
const MiB = 1 << 20

var interrupted = errors.New("установка отменена")

type manifest struct {
	Product, Version, Arch string
	Desktop                bool
	KiB                    uint32
	Files                  map[string]string
}
type assets struct {
	stream io.ReaderAt
	length int64
	digest string
}
type platform struct {
	add        func(string, string, uint32, bool) error
	remove     func(string) error
	registered func(string) bool
}
type notify func(int, string) error

func goodPath(name string) bool {
	if !fs.ValidPath(name) || name == "." || !filepath.IsLocal(name) || strings.ContainsAny(name, "\\:<>\"|?*\x00") || len(name) > 190 || strings.EqualFold(name, markerName) {
		return false
	}
	for _, ch := range name {
		if ch < 32 {
			return false
		}
	}
	for _, piece := range strings.Split(name, "/") {
		if strings.TrimRight(piece, ". ") != piece {
			return false
		}
		word := strings.NewReplacer("¹", "1", "²", "2", "³", "3").Replace(strings.ToUpper(strings.TrimSpace(strings.Split(piece, ".")[0])))
		if word == "CONIN$" || word == "CONOUT$" || word == "CON" || word == "AUX" || word == "PRN" || word == "NUL" || len(word) == 4 && (strings.HasPrefix(word, "COM") || strings.HasPrefix(word, "LPT")) && word[3] >= '1' && word[3] <= '9' {
			return false
		}
	}
	return true
}
func metadata(dir string) (*manifest, error) {
	if f, e := os.Lstat(dir); os.IsNotExist(e) {
		return nil, nil
	} else if e != nil {
		return nil, e
	} else if !f.IsDir() || f.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("Папка установки недоступна или является ссылкой.\n%s", dir)
	}
	conflict := fmt.Errorf("В папке уже есть файлы без опознавательных данных RFE Studio. Перенесите их в другое место и повторите установку.\n%s", dir)
	path := filepath.Join(dir, markerName)
	if info, e := os.Lstat(path); e != nil || !info.Mode().IsRegular() {
		return nil, conflict
	}
	f, e := os.Open(path)
	if e != nil {
		return nil, conflict
	}
	defer f.Close()
	var m manifest
	if json.NewDecoder(io.LimitReader(f, 4*MiB)).Decode(&m) != nil || m.Product != productID || m.Arch != runtime.GOARCH || m.Version == "" || len(m.Files) < 3 || len(m.Files) > 4096 {
		return nil, conflict
	}
	if m.Files["RFEStudio.exe"] == "" || m.Files["Uninstall.exe"] == "" || m.Files["app/server.py"] == "" {
		return nil, conflict
	}
	for k, h := range m.Files {
		if !goodPath(k) || len(h) != 64 {
			return nil, conflict
		}
		if _, e = hex.DecodeString(h); e != nil {
			return nil, conflict
		}
	}
	return &m, nil
}

func extract(a assets, stage string, desktop bool, progress notify) (*manifest, error) {
	if a.length <= 0 || a.stream == nil || len(a.digest) != 64 {
		return nil, errors.New("В установщике отсутствует пакет приложения.")
	}
	h := sha256.New()
	rd := io.NewSectionReader(a.stream, 0, a.length)
	buf := make([]byte, 256*1024)
	var total int64
	for total < a.length {
		n, e := rd.Read(buf)
		if e != nil && e != io.EOF {
			return nil, e
		}
		if n == 0 {
			return nil, io.ErrUnexpectedEOF
		}
		h.Write(buf[:n])
		total += int64(n)
		if e = progress(int(total*14/a.length), "Проверяем целостность пакета"); e != nil {
			return nil, e
		}
	}
	if hex.EncodeToString(h.Sum(nil)) != a.digest {
		return nil, errors.New("Повреждён установочный файл. Скачайте его ещё раз.")
	}
	z, e := zip.NewReader(a.stream, a.length)
	if e != nil {
		return nil, e
	}
	if len(z.File) == 0 || len(z.File) > 4096 {
		return nil, errors.New("Неверное количество файлов.")
	}
	seen := map[string]bool{}
	exact := map[string]bool{}
	total = 0
	for _, f := range z.File {
		key := strings.ToLower(f.Name)
		if !goodPath(f.Name) || seen[key] || !f.Mode().IsRegular() || f.UncompressedSize64 > 1024*MiB {
			return nil, fmt.Errorf("Недопустимый элемент пакета %q", f.Name)
		}
		seen[key] = true
		exact[f.Name] = true
		total += int64(f.UncompressedSize64)
	}
	if total > 1536*MiB {
		return nil, errors.New("Превышен допустимый размер данных.")
	}
	for _, key := range []string{"RFEStudio.exe", "Uninstall.exe", "app/server.py", "app/ui/index.html", "START_RU.txt", "runtime/python.exe", "runtime/python313._pth", "runtime/meep/_meep.pyd", "app/data/ri.sqlite", "app/data/glass.sqlite"} {
		if !exact[key] {
			return nil, fmt.Errorf("Не найден файл %s", key)
		}
	}
	m := &manifest{Product: productID, Version: displayVersion, Arch: runtime.GOARCH, Desktop: desktop, KiB: uint32((total + 1023) / 1024), Files: map[string]string{}}
	var copied int64
	for _, f := range z.File {
		label := "Устанавливаем рабочие файлы"
		switch {
		case strings.HasPrefix(f.Name, "runtime/"):
			label = "Копируем вычислительную среду Meep"
		case strings.HasPrefix(f.Name, "app/data/"):
			label = "Копируем справочники материалов"
		case strings.HasPrefix(f.Name, "docs/") || strings.HasPrefix(f.Name, "examples/"):
			label = "Добавляем примеры и документацию"
		}
		path := filepath.Join(stage, filepath.FromSlash(f.Name))
		if e = os.MkdirAll(filepath.Dir(path), 0700); e != nil {
			return nil, e
		}
		e = func() error {
			r, e := f.Open()
			if e != nil {
				return e
			}
			defer r.Close()
			w, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0700)
			if e != nil {
				return e
			}
			defer w.Close()
			h.Reset()
			var wrote int64
			for {
				n, err := r.Read(buf)
				if n > 0 {
					if _, e = w.Write(buf[:n]); e != nil {
						return e
					}
					h.Write(buf[:n])
					copied += int64(n)
					wrote += int64(n)
					if e = progress(14+int(74*copied/total), label); e != nil {
						return e
					}
				}
				if err == io.EOF {
					break
				}
				if err != nil {
					return err
				}
			}
			if wrote != int64(f.UncompressedSize64) {
				return io.ErrUnexpectedEOF
			}
			if e = w.Close(); e != nil {
				return e
			}
			m.Files[f.Name] = hex.EncodeToString(h.Sum(nil))
			return nil
		}()
		if e != nil {
			return nil, fmt.Errorf("%s · %w", f.Name, e)
		}
	}
	bytes, e := json.MarshalIndent(m, "", "  ")
	if e != nil {
		return nil, e
	}
	if e = os.WriteFile(filepath.Join(stage, markerName), bytes, 0600); e != nil {
		return nil, e
	}
	return m, nil
}

// Preserve personal additions and modified originals. Never follow links out
// of the installation tree, even when a user has replaced a subdirectory.
func cleanKnown(dir string, m *manifest) string {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return dir
	}
	directories := map[string]bool{}
	for name, expected := range m.Files {
		if !goodPath(name) {
			continue
		}
		path := filepath.FromSlash(name)
		contained := true
		for parent := filepath.Dir(path); parent != "."; parent = filepath.Dir(parent) {
			if info, e := root.Lstat(parent); e != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
				contained = false
				break
			}
		}
		if !contained {
			continue
		}
		for parent := filepath.Dir(path); parent != "."; parent = filepath.Dir(parent) {
			directories[parent] = true
		}
		info, e := root.Lstat(path)
		if e != nil || !info.Mode().IsRegular() || info.Size() > 1024*MiB {
			continue
		}
		f, e := root.Open(path)
		if e != nil {
			continue
		}
		h := sha256.New()
		_, e = io.Copy(h, f)
		f.Close()
		if e == nil && hex.EncodeToString(h.Sum(nil)) == expected {
			root.Remove(path)
		}
	}
	root.Remove(markerName)
	for path := range directories {
		for parent := path; parent != "."; parent = filepath.Dir(parent) {
			if root.Remove(parent) != nil {
				break
			}
		}
	}
	root.Close()
	if os.Remove(dir) != nil {
		return dir
	}
	return ""
}

func moveOld(dir string) (string, error) {
	path, e := os.MkdirTemp(filepath.Dir(dir), "RFE Studio - Saved-")
	if e != nil {
		return "", e
	}
	if e = os.Remove(path); e != nil {
		return "", e
	}
	if e = os.Rename(dir, path); e != nil {
		return "", fmt.Errorf("Закройте RFE Studio и файлы из папки программы, затем повторите операцию.\n%w", e)
	}
	return path, nil
}
func installApp(a assets, dir string, desktop bool, p platform, report notify) (string, error) {
	old, e := metadata(dir)
	if e != nil {
		return "", e
	}
	if e = os.MkdirAll(filepath.Dir(dir), 0700); e != nil {
		return "", e
	}
	stage, e := os.MkdirTemp(filepath.Dir(dir), ".OpticsStage-")
	if e != nil {
		return "", e
	}
	defer func() {
		if stage != "" {
			os.RemoveAll(stage)
		}
	}()
	m, e := extract(a, stage, desktop, report)
	if e != nil {
		return "", e
	}
	if e = report(90, "Обновляем файлы приложения"); e != nil {
		return "", e
	}
	backup := ""
	if old != nil {
		backup, e = moveOld(dir)
		if e != nil {
			return "", e
		}
	}
	restore := func(cause error) error {
		if old != nil {
			if undo := os.Rename(backup, dir); undo != nil {
				return fmt.Errorf("%w\nКопия предыдущей версии осталась в %s\n%v", cause, backup, undo)
			}
			if undo := p.add(dir, old.Version, old.KiB, old.Desktop); undo != nil {
				return fmt.Errorf("%w\nФайлы восстановлены. Проверьте ярлыки. %v", cause, undo)
			}
		}
		return cause
	}
	if e = os.Rename(stage, dir); e != nil {
		return "", restore(e)
	}
	stage = ""
	report(93, "Создаём ярлыки и регистрируем приложение")
	if e = p.add(dir, m.Version, m.KiB, m.Desktop); e != nil {
		if old == nil {
			p.remove(dir)
		}
		if rest := cleanKnown(dir, m); rest != "" {
			return "", fmt.Errorf("Не удалось завершить установку. %w\nПроверьте папку %s. Копия прежней версии %s", e, dir, backup)
		}
		return "", restore(e)
	}
	report(97, "Завершаем установку")
	leftover := ""
	if old != nil {
		leftover = cleanKnown(backup, old)
	}
	return leftover, nil
}
func removeApp(dir string, p platform, report notify) (string, error) {
	m, e := metadata(dir)
	if e != nil {
		return "", e
	}
	if m == nil {
		return "", errors.New("Приложение уже удалено.")
	}
	if e = report(8, "Проверяем установку"); e != nil {
		return "", e
	}
	backup, e := moveOld(dir)
	if e != nil {
		return "", e
	}
	report(38, "Удаляем ярлыки и запись приложения")
	if e = p.remove(dir); e != nil {
		if err := os.Rename(backup, dir); err != nil {
			return "", fmt.Errorf("%w\nКопия файлов находится в %s", e, backup)
		}
		p.add(dir, m.Version, m.KiB, m.Desktop)
		return "", e
	}
	report(76, "Удаляем файлы программы")
	return cleanKnown(backup, m), nil
}
