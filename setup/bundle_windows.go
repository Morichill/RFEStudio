//go:build windows && !uninstaller

package main

import (
	"embed"
	"errors"
	"io"
)

//go:embed payload.zip
var bundle embed.FS
var payloadHash string

const uninstall = false

func packageAssets() (assets, error) {
	f, e := bundle.Open("payload.zip")
	if e != nil {
		return assets{}, e
	}
	info, e := f.Stat()
	if e != nil {
		return assets{}, e
	}
	stream, ok := f.(io.ReaderAt)
	if !ok {
		return assets{}, errors.New("Не удалось открыть встроенный пакет.")
	}
	return assets{stream, info.Size(), payloadHash}, nil
}
