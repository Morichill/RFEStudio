package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// Use real archives and filesystem transactions. Stub only Windows shell state.
type sampleEntry struct {
	name, body string
	mode       os.FileMode
}

func sampleFiles(tag string) []sampleEntry {
	files := []sampleEntry{}
	for _, name := range []string{"RFEStudio.exe", "Uninstall.exe", "app/server.py", "app/ui/index.html", "START_RU.txt", "runtime/python.exe", "runtime/python313._pth", "runtime/meep/_meep.pyd", "app/data/ri.sqlite", "app/data/glass.sqlite", "docs/Пример.md", "examples/Si.csv"} {
		body := tag + "|" + name
		if name == "runtime/meep/_meep.pyd" {
			body += strings.Repeat("x", 280000)
		}
		files = append(files, sampleEntry{name, body, 0600})
	}
	return files
}
func mustOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func hashBytes(raw []byte) string { return fmt.Sprintf("%x", sha256.Sum256(raw)) }
func sampleAssets(raw []byte) assets {
	return assets{stream: bytes.NewReader(raw), length: int64(len(raw)), digest: hashBytes(raw)}
}

func sampleZip(t *testing.T, files []sampleEntry) []byte {
	t.Helper()
	var b bytes.Buffer
	w := zip.NewWriter(&b)
	for _, f := range files {
		head := &zip.FileHeader{Name: f.name, Method: zip.Store}
		head.SetMode(f.mode)
		item, err := w.CreateHeader(head)
		mustOK(t, err)
		_, err = item.Write([]byte(f.body))
		mustOK(t, err)
	}
	mustOK(t, w.Close())
	return b.Bytes()
}
func sample(t *testing.T, tag string) assets { return sampleAssets(sampleZip(t, sampleFiles(tag))) }
func passProgress(int, string) error         { return nil }

type registration struct {
	dir, version string
	kib          uint32
	desktop      bool
}
type fakeShell struct {
	current             registration
	adds, removes       int
	failAdd, failRemove error
}

func (s *fakeShell) wiring() platform {
	return platform{
		registered: func(dir string) bool { return s.current.dir == dir },
		add: func(d, v string, n uint32, desk bool) error {
			s.adds++
			// Simulate partial mutation before a one-time platform failure.
			s.current = registration{d, v, n, desk}
			failure := s.failAdd
			s.failAdd = nil
			return failure
		},
		remove: func(d string) error {
			s.removes++
			s.current = registration{}
			failure := s.failRemove
			s.failRemove = nil
			return failure
		},
	}
}
func makeTarget(t *testing.T) string {
	return filepath.Join(t.TempDir(), "Оптика с пробелами")
}
func assertFile(t *testing.T, path, want string) {
	t.Helper()
	b, err := os.ReadFile(path)
	mustOK(t, err)
	if string(b) != want {
		t.Fatalf("file %q differs, got %d bytes, want %d", path, len(b), len(want))
	}
}
func assertOnly(t *testing.T, parent string, paths ...string) {
	t.Helper()
	entries, err := os.ReadDir(parent)
	mustOK(t, err)
	names := map[string]bool{}
	for _, p := range paths {
		names[filepath.Base(p)] = true
	}
	for _, f := range entries {
		if !names[f.Name()] {
			t.Fatalf("unexpected file or leaked stage in %s: %s", parent, f.Name())
		}
		delete(names, f.Name())
	}
	if len(names) != 0 {
		t.Fatalf("missing entries: %v", names)
	}
}
func checkInstalled(t *testing.T, dir, tag string, desk bool, s *fakeShell) {
	t.Helper()
	m, err := metadata(dir)
	mustOK(t, err)
	files := sampleFiles(tag)
	if m == nil || m.Product != productID || m.Version != displayVersion || m.Arch != runtime.GOARCH || m.Desktop != desk || len(m.Files) != len(files) {
		t.Fatalf("invalid manifest: %+v", m)
	}
	size := 0
	for _, f := range files {
		assertFile(t, filepath.Join(dir, filepath.FromSlash(f.name)), f.body)
		if m.Files[f.name] != hashBytes([]byte(f.body)) {
			t.Fatalf("hash mismatch for %s", f.name)
		}
		size += len(f.body)
	}
	want := registration{dir, displayVersion, uint32((size + 1023) / 1024), desk}
	if s.current != want || m.KiB != want.kib {
		t.Fatalf("registration %+v, want %+v", s.current, want)
	}
}
func firstInstall(t *testing.T) (string, *fakeShell) {
	t.Helper()
	dir, s := makeTarget(t), new(fakeShell)
	saved, err := installApp(sample(t, "old"), dir, true, s.wiring(), passProgress)
	mustOK(t, err)
	if saved != "" {
		t.Fatalf("unexpected backup %s", saved)
	}
	return dir, s
}

func TestInstallAndRemove(t *testing.T) {
	dir, s := makeTarget(t), new(fakeShell)
	last := 0
	progress := func(pc int, label string) error {
		if pc < last || pc > 100 || label == "" {
			t.Fatalf("invalid progress %d -> %d %q", last, pc, label)
		}
		last = pc
		return nil
	}
	saved, err := installApp(sample(t, "first"), dir, true, s.wiring(), progress)
	mustOK(t, err)
	if saved != "" || last < 90 || s.adds != 1 {
		t.Fatalf("unexpected install result %q, %d%%, adds %d", saved, last, s.adds)
	}
	checkInstalled(t, dir, "first", true, s)
	assertOnly(t, filepath.Dir(dir), dir)
	last = 0
	saved, err = removeApp(dir, s.wiring(), progress)
	mustOK(t, err)
	if saved != "" || s.current.dir != "" || s.removes != 1 || last == 0 {
		t.Fatal("uninstall incomplete")
	}
	if _, err = removeApp(dir, s.wiring(), progress); err == nil || s.removes != 1 {
		t.Fatal("second removal touched the shell")
	}
	assertOnly(t, filepath.Dir(dir))
}

func TestReinstallClean(t *testing.T) {
	dir, s := firstInstall(t)
	for _, tag := range []string{"old", "updated"} {
		saved, err := installApp(sample(t, tag), dir, false, s.wiring(), passProgress)
		mustOK(t, err)
		if saved != "" {
			t.Fatalf("clean update retained %s", saved)
		}
		checkInstalled(t, dir, tag, false, s)
		assertOnly(t, filepath.Dir(dir), dir)
	}
}

func TestPreservePersonalFiles(t *testing.T) {
	t.Run("directory-replaced-by-file", func(t *testing.T) {
		dir, s := firstInstall(t)
		path := filepath.Join(dir, "app", "data")
		mustOK(t, os.RemoveAll(path))
		mustOK(t, os.WriteFile(path, []byte("my replacement file"), 0600))
		saved, err := removeApp(dir, s.wiring(), passProgress)
		mustOK(t, err)
		if saved == "" {
			t.Fatal("personal file deleted in place of a directory")
		}
		assertFile(t, filepath.Join(saved, "app", "data"), "my replacement file")
		assertOnly(t, filepath.Dir(dir), saved)
	})
	for _, op := range []string{"remove", "update"} {
		t.Run(op, func(t *testing.T) {
			dir, s := firstInstall(t)
			mustOK(t, os.WriteFile(filepath.Join(dir, "docs", "Пример.md"), []byte("мои правки"), 0600))
			mustOK(t, os.WriteFile(filepath.Join(dir, "app", "data", "личное.csv"), []byte("n,k"), 0600))
			mustOK(t, os.Remove(filepath.Join(dir, "START_RU.txt")))
			var saved string
			var err error
			if op == "remove" {
				saved, err = removeApp(dir, s.wiring(), passProgress)
			} else {
				saved, err = installApp(sample(t, "new"), dir, false, s.wiring(), passProgress)
			}
			mustOK(t, err)
			if saved == "" || saved == dir || filepath.Dir(saved) != filepath.Dir(dir) {
				t.Fatalf("bad recovery location %q", saved)
			}
			assertFile(t, filepath.Join(saved, "docs", "Пример.md"), "мои правки")
			assertFile(t, filepath.Join(saved, "app", "data", "личное.csv"), "n,k")
			assertOnly(t, saved, "docs", "app")
			assertOnly(t, filepath.Join(saved, "app"), "data")
			assertOnly(t, filepath.Join(saved, "app", "data"), "личное.csv")
			if op == "remove" {
				assertOnly(t, filepath.Dir(dir), saved)
			} else {
				assertOnly(t, filepath.Dir(dir), dir, saved)
				checkInstalled(t, dir, "new", false, s)
			}
		})
	}
}

func TestInitialRegistrationFailure(t *testing.T) {
	dir, s := makeTarget(t), new(fakeShell)
	failure := errors.New("shell add failed")
	s.failAdd = failure
	_, err := installApp(sample(t, "bad"), dir, true, s.wiring(), passProgress)
	if !errors.Is(err, failure) || s.current.dir != "" || s.removes != 1 {
		t.Fatalf("partial installation survived: %v, %+v", err, s)
	}
	assertOnly(t, filepath.Dir(dir))
}
func TestRollbackShellFailure(t *testing.T) {
	for _, op := range []string{"update", "remove"} {
		t.Run(op, func(t *testing.T) {
			dir, s := firstInstall(t)
			before := s.current
			mustOK(t, os.WriteFile(filepath.Join(dir, "personal.txt"), []byte("keep"), 0600))
			marker, err := os.ReadFile(filepath.Join(dir, markerName))
			mustOK(t, err)
			failure := errors.New("shell refused")
			if op == "update" {
				s.failAdd = failure
				_, err = installApp(sample(t, "new"), dir, false, s.wiring(), passProgress)
			} else {
				s.failRemove = failure
				_, err = removeApp(dir, s.wiring(), passProgress)
			}
			if !errors.Is(err, failure) || s.current != before {
				t.Fatalf("failed rollback: %v, %+v", err, s)
			}
			assertOnly(t, filepath.Dir(dir), dir)
			assertFile(t, filepath.Join(dir, markerName), string(marker))
			assertFile(t, filepath.Join(dir, "personal.txt"), "keep")
			checkInstalled(t, dir, "old", true, s)
		})
	}
}
func TestCancelBeforeCommit(t *testing.T) {
	for _, pc := range []int{1, 15, 60, 90} {
		t.Run(fmt.Sprint(pc), func(t *testing.T) {
			dir, s := firstInstall(t)
			cancel := func(i int, _ string) error {
				if i >= pc {
					return interrupted
				}
				return nil
			}
			_, err := installApp(sample(t, "new"), dir, false, s.wiring(), cancel)
			if !errors.Is(err, interrupted) || s.adds != 1 || s.removes != 0 {
				t.Fatalf("cancellation at %d: %v %+v", pc, err, s)
			}
			checkInstalled(t, dir, "old", true, s)
			assertOnly(t, filepath.Dir(dir), dir)
		})
	}
	t.Run("remove", func(t *testing.T) {
		dir, s := firstInstall(t)
		_, err := removeApp(dir, s.wiring(), func(int, string) error { return interrupted })
		if !errors.Is(err, interrupted) || s.removes != 0 {
			t.Fatalf("unexpected removal: %v", err)
		}
		checkInstalled(t, dir, "old", true, s)
		assertOnly(t, filepath.Dir(dir), dir)
	})
}

func TestWindowsPathRules(t *testing.T) {
	for _, name := range []string{"app/data/ri.sqlite", "docs/Свой файл.md", "a/.hidden", "examples/COM10.csv", "x/console", "CONsole.txt"} {
		if !goodPath(name) {
			t.Errorf("valid name rejected: %q", name)
		}
	}
	for _, name := range []string{"", ".", "..", "a/../b", "./x", "a//b", "a/", "/x", "C:/test", "a\\..\\b", "x:stream", "a?", "a*", "a|b", "a<", "a>", "a\"", "a\x00", "a\x01", "a\t", "x/dir./file", "x/dir /file", "INSTALLED.json", "nUl.txt", "aux", "COM1.dat", "LPT9", "PRN.tmp", "CON", "CONIN$", "CONOUT$", "COM¹.txt", "AUX .txt", strings.Repeat("x", 191)} {
		if goodPath(name) {
			t.Errorf("unsafe name accepted: %q", name)
		}
	}
}

func TestInvalidZipEntries(t *testing.T) {
	tests := map[string]func([]sampleEntry) []sampleEntry{
		"too-many": func(f []sampleEntry) []sampleEntry {
			for len(f) < 4097 {
				f = append(f, sampleEntry{fmt.Sprintf("extra/%d.txt", len(f)), "x", 0600})
			}
			return f
		},
		"missing":        func(f []sampleEntry) []sampleEntry { return f[1:] },
		"wrong-case":     func(f []sampleEntry) []sampleEntry { f[0].name = "optics.exe"; return f },
		"duplicate":      func(f []sampleEntry) []sampleEntry { return append(f, f[3]) },
		"case-collision": func(f []sampleEntry) []sampleEntry { return append(f, sampleEntry{"APP/SERVER.PY", "1", 0600}) },
		"symlink": func(f []sampleEntry) []sampleEntry {
			return append(f, sampleEntry{"docs/link", "../../x", os.ModeSymlink | 0777})
		},
		"path-traversal": func(f []sampleEntry) []sampleEntry { return append(f, sampleEntry{"../escaped.txt", "bad", 0600}) },
		"marker":         func(f []sampleEntry) []sampleEntry { return append(f, sampleEntry{markerName, "bad", 0600}) },
		"hierarchy":      func(f []sampleEntry) []sampleEntry { return append(f, sampleEntry{"app/server.py/child", "bad", 0600}) },
	}
	for name, change := range tests {
		t.Run(name, func(t *testing.T) {
			dir, s := makeTarget(t), new(fakeShell)
			a := sampleAssets(sampleZip(t, change(sampleFiles("bad"))))
			if _, err := installApp(a, dir, true, s.wiring(), passProgress); err == nil || s.adds != 0 {
				t.Fatalf("invalid ZIP accepted: %v", err)
			}
			assertOnly(t, filepath.Dir(dir))
		})
	}
}
func TestCorruptAssets(t *testing.T) {
	raw := sampleZip(t, sampleFiles("damage"))
	badDigest := sampleAssets(raw)
	badDigest.digest = strings.Repeat("0", 64)
	truncated := sampleAssets(raw)
	truncated.length++
	damaged := bytes.Clone(raw)
	i := bytes.Index(damaged, []byte("damage|app/server.py"))
	if i < 0 {
		t.Fatal("test data not found")
	}
	damaged[i] ^= 1 // correct outer digest but invalid ZIP member CRC
	for label, a := range map[string]assets{
		"absent": {}, "bad-digest": badDigest, "bad-crc": sampleAssets(damaged), "truncated": truncated,
		"non-zip": sampleAssets([]byte("invalid")), "empty": sampleAssets(sampleZip(t, nil)),
	} {
		t.Run(label, func(t *testing.T) {
			dir, s := firstInstall(t)
			if _, err := installApp(a, dir, false, s.wiring(), passProgress); err == nil || s.adds != 1 {
				t.Fatalf("corrupted update accepted: %v", err)
			}
			checkInstalled(t, dir, "old", true, s)
			assertOnly(t, filepath.Dir(dir), dir)
		})
	}
}

func TestRefuseUnrecognizedDirectory(t *testing.T) {
	dir, s := makeTarget(t), new(fakeShell)
	mustOK(t, os.Mkdir(dir, 0700))
	mustOK(t, os.WriteFile(filepath.Join(dir, "personal"), []byte("existing"), 0600))
	for _, data := range []string{"", "{", "{}"} {
		if data != "" {
			mustOK(t, os.WriteFile(filepath.Join(dir, markerName), []byte(data), 0600))
		}
		if _, err := installApp(sample(t, "new"), dir, false, s.wiring(), passProgress); err == nil {
			t.Fatal("installed into foreign directory")
		}
		if _, err := removeApp(dir, s.wiring(), passProgress); err == nil {
			t.Fatal("removed foreign directory")
		}
		assertFile(t, filepath.Join(dir, "personal"), "existing")
		assertOnly(t, filepath.Dir(dir), dir)
	}
	if s.adds+s.removes != 0 {
		t.Fatal("unexpected shell calls")
	}
}

func TestInvalidManifest(t *testing.T) {
	for name, alter := range map[string]func(*manifest){
		"product":      func(m *manifest) { m.Product = "other" },
		"architecture": func(m *manifest) { m.Arch = "other" },
		"version":      func(m *manifest) { m.Version = "" },
		"digest":       func(m *manifest) { m.Files["app/server.py"] = strings.Repeat("q", 64) },
		"missing":      func(m *manifest) { delete(m.Files, "Uninstall.exe") },
		"path":         func(m *manifest) { m.Files["../escape"] = m.Files["RFEStudio.exe"] },
	} {
		t.Run(name, func(t *testing.T) {
			dir, s := firstInstall(t)
			m, err := metadata(dir)
			mustOK(t, err)
			alter(m)
			raw, err := json.Marshal(m)
			mustOK(t, err)
			mustOK(t, os.WriteFile(filepath.Join(dir, markerName), raw, 0600))
			if _, err = removeApp(dir, s.wiring(), passProgress); err == nil || s.removes != 0 {
				t.Fatalf("bad manifest trusted: %v", err)
			}
			assertFile(t, filepath.Join(dir, "RFEStudio.exe"), "old|RFEStudio.exe")
			assertOnly(t, filepath.Dir(dir), dir)
		})
	}
}

func TestLinkBoundaries(t *testing.T) {
	for _, kind := range []string{"root", "manifest", "directory", "file"} {
		t.Run(kind, func(t *testing.T) {
			dir, s := firstInstall(t)
			path := dir
			if kind == "manifest" {
				path = filepath.Join(dir, markerName)
			}
			if kind == "directory" {
				path = filepath.Join(dir, "app", "data")
			}
			if kind == "file" {
				path = filepath.Join(dir, "RFEStudio.exe")
			}
			outside := filepath.Join(filepath.Dir(dir), "outside")
			mustOK(t, os.Rename(path, outside))
			if err := os.Symlink(outside, path); err != nil {
				t.Skipf("symlinks unavailable: %v", err)
			}
			saved, err := removeApp(dir, s.wiring(), passProgress)
			switch kind {
			case "root", "manifest":
				if err == nil || s.removes != 0 {
					t.Fatalf("linked metadata trusted: %v", err)
				}
				assertFile(t, filepath.Join(dir, "RFEStudio.exe"), "old|RFEStudio.exe")
			default:
				mustOK(t, err)
				if saved == "" {
					t.Fatal("linked entry was not preserved")
				}
				rel, err := filepath.Rel(dir, path)
				mustOK(t, err)
				info, err := os.Lstat(filepath.Join(saved, rel))
				mustOK(t, err)
				if info.Mode()&os.ModeSymlink == 0 {
					t.Fatal("user link replaced during cleanup")
				}
				if kind == "directory" {
					assertFile(t, filepath.Join(outside, "ri.sqlite"), "old|app/data/ri.sqlite")
				} else {
					assertFile(t, outside, "old|RFEStudio.exe")
				}
				assertOnly(t, filepath.Dir(dir), outside, saved)
			}
		})
	}
}
