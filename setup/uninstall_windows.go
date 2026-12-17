//go:build windows && uninstaller

package main

import "errors"

const uninstall = true

func packageAssets() (assets, error) {
	return assets{}, errors.New("Запустите установщик для установки программы.")
}
