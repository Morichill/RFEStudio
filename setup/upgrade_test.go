package main

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// Use the field names, product identifier, architecture and version written by
// the previous installer, independently of the current manifest definition.
func installed31(t *testing.T, desktop bool) (string, *fakeShell, registration) {
	t.Helper()
	dir, s := firstInstall(t)
	current, err := metadata(dir)
	mustOK(t, err)
	previous := registration{dir, "3.1.0", current.KiB, desktop}
	values := map[string]any{
		"Product": "OpticsStudio.Desktop.129", "Version": previous.version, "Arch": runtime.GOARCH,
		"Desktop": desktop, "KiB": previous.kib, "Files": current.Files,
	}
	raw, err := json.MarshalIndent(values, "", "  ")
	mustOK(t, err)
	mustOK(t, os.WriteFile(filepath.Join(dir, "installed.json"), raw, 0600))
	s.current = previous
	return dir, s, previous
}

func TestUpgradeFrom31(t *testing.T) {
	for _, desktop := range []bool{false, true} {
		name := "without-desktop"
		if desktop {
			name = "with-desktop"
		}
		t.Run(name, func(t *testing.T) {
			dir, s, _ := installed31(t, desktop)
			old, err := metadata(dir)
			mustOK(t, err)
			if old == nil || old.Version != "3.1.0" || old.Desktop != desktop {
				t.Fatalf("invalid 3.1 manifest %+v", old)
			}
			saved, err := installApp(sample(t, "3.2"), dir, old.Desktop, s.wiring(), passProgress)
			mustOK(t, err)
			if saved != "" || s.current.version != "0.1.0" || s.adds != 2 || s.removes != 0 {
				t.Fatalf("unexpected upgrade: %q %+v", saved, s)
			}
			checkInstalled(t, dir, "3.2", desktop, s)
			assertOnly(t, filepath.Dir(dir), dir)
		})
	}
	t.Run("rollback", func(t *testing.T) {
		dir, s, old := installed31(t, false)
		fail := errors.New("cannot update registration")
		s.failAdd = fail
		_, err := installApp(sample(t, "3.2"), dir, true, s.wiring(), passProgress)
		if !errors.Is(err, fail) || s.current != old {
			t.Fatalf("failure did not restore 3.1: %v %+v", err, s)
		}
		restored, err := metadata(dir)
		mustOK(t, err)
		if restored == nil || restored.Version != old.version || restored.Desktop != old.desktop {
			t.Fatalf("bad rollback: %+v", restored)
		}
		assertFile(t, filepath.Join(dir, "app", "server.py"), "old|app/server.py")
		assertOnly(t, filepath.Dir(dir), dir)
	})
}

// An installed WSL distribution is external to the application directory.
// Replacing the bundled tarball must leave the user's files intact.
func TestUpgradeWSLToNative(t *testing.T) {
	dir, s := firstInstall(t)
	m, err := metadata(dir)
	mustOK(t, err)
	for _, name := range []string{"runtime/python.exe", "runtime/python313._pth", "runtime/meep/_meep.pyd"} {
		mustOK(t, os.Remove(filepath.Join(dir, name)))
		delete(m.Files, name)
	}
	mustOK(t, os.Remove(filepath.Join(dir, "runtime", "meep")))
	mustOK(t, os.Remove(filepath.Join(dir, "runtime")))
	archive := "OpticsRuntime.tar.gz"
	body := []byte("legacy image")
	m.Version = "3.5.0"
	m.Files[archive] = hashBytes(body)
	mustOK(t, os.WriteFile(filepath.Join(dir, archive), body, 0600))
	raw, err := json.Marshal(m)
	mustOK(t, err)
	mustOK(t, os.WriteFile(filepath.Join(dir, markerName), raw, 0600))
	mustOK(t, os.WriteFile(filepath.Join(dir, "user.optics.json"), []byte("keep"), 0600))
	saved, err := installApp(sample(t, "native"), dir, true, s.wiring(), passProgress)
	mustOK(t, err)
	checkInstalled(t, dir, "native", true, s)
	assertFile(t, filepath.Join(saved, "user.optics.json"), "keep")
	if _, err := os.Stat(filepath.Join(dir, archive)); !os.IsNotExist(err) {
		t.Fatal("legacy tarball in the native installation")
	}
}
