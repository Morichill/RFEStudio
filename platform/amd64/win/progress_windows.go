// A dedicated Win32 message loop keeps the indeterminate progress strip
// responsive during WSL import. No fixed duration or fabricated percentage.
package main

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf16"
	"unsafe"
)

type stageText struct{ heading, detail string }

var currentStage atomic.Pointer[stageText]
var stageWindow uintptr
var stageDone chan struct{}

func stage(heading, detail string) {
	fmt.Fprintln(log, time.Now().Format(time.RFC3339), heading, detail)
	currentStage.Store(&stageText{heading, detail})
	if stageWindow == 0 {
		ready := make(chan uintptr, 1)
		stageDone = make(chan struct{})
		go progressLoop(ready, stageDone)
		stageWindow = <-ready
	} else {
		invalidate.Call(stageWindow, 0, 0)
	}
}
func hideStage() {
	if stageWindow != 0 {
		user32.NewProc("PostMessageW").Call(stageWindow, 0x8001, 0, 0)
		<-stageDone
		stageWindow = 0
	}
}

type winRect struct{ left, top, right, bottom int32 }
type paintStruct struct {
	dc           uintptr
	erase        int32
	rc           winRect
	restore, inc int32
	reserved     [32]byte
}
type windowClass struct {
	style                      uint32
	proc                       uintptr
	classBytes, windowBytes    int32
	instance, icon, cursor, bg uintptr
	menu, name                 *uint16
}
type windowMessage struct {
	hwnd           uintptr
	message        uint32
	wParam, lParam uintptr
	stamp          uint32
	x, y           int32
	internal       uint32
}

var gdi = syscall.NewLazyDLL("gdi32.dll")
var invalidate = user32.NewProc("InvalidateRect")
var fillRect = user32.NewProc("FillRect")
var drawText = user32.NewProc("DrawTextW")
var foreground = gdi.NewProc("SetTextColor")
var selectObject = gdi.NewProc("SelectObject")
var defaultProc = user32.NewProc("DefWindowProcW")
var beginPaint = user32.NewProc("BeginPaint")
var endPaint = user32.NewProc("EndPaint")
var bgMode = gdi.NewProc("SetBkMode")
var brushColor = gdi.NewProc("SetDCBrushColor")
var getStock = gdi.NewProc("GetStockObject")
var fonts [3]uintptr
var stageStart time.Time

func rectangle(dc uintptr, r winRect, color uintptr) {
	brush, _, _ := getStock.Call(18) // DC_BRUSH
	brushColor.Call(dc, color)
	fillRect.Call(dc, uintptr(unsafe.Pointer(&r)), brush)
}

func label(dc uintptr, text string, font, color uintptr, bounds winRect) {
	old, _, _ := selectObject.Call(dc, font)
	foreground.Call(dc, color)
	words := utf16.Encode([]rune(text))
	if len(words) > 0 {
		drawText.Call(dc, uintptr(unsafe.Pointer(&words[0])), uintptr(len(words)), uintptr(unsafe.Pointer(&bounds)), 0x800|0x10)
	}
	selectObject.Call(dc, old)
}

func paintWindow(hwnd uintptr) {
	var p paintStruct
	dc, _, _ := beginPaint.Call(hwnd, uintptr(unsafe.Pointer(&p)))
	defer endPaint.Call(hwnd, uintptr(unsafe.Pointer(&p)))
	if dc == 0 {
		return
	}
	rectangle(dc, winRect{0, 0, 640, 240}, 0x392513)
	bgMode.Call(dc, 1)
	text := currentStage.Load()
	label(dc, "OPTICS  STUDIO", fonts[0], 0xc6e358, winRect{28, 20, 550, 43})
	label(dc, text.heading, fonts[1], 0xffffff, winRect{28, 46, 559, 83})
	label(dc, text.detail, fonts[2], 0xdfcebb, winRect{28, 88, 559, 139})
	rectangle(dc, winRect{28, 144, 554, 149}, 0x60472d)
	x := int32(time.Since(stageStart).Milliseconds()%3200) * 400 / 1600
	if x > 400 {
		x = 800 - x
	}
	rectangle(dc, winRect{28 + x, 144, 154 + x, 149}, 0xc6e358)
}

func windowProc(hwnd, msg, w, l uintptr) uintptr {
	switch msg {
	case 0x000f:
		paintWindow(hwnd)
		return 0 // WM_PAINT
	case 0x0014:
		return 1 // WM_ERASEBKGND
	case 0x0010:
		return 0 // Closing a progress window cannot safely cancel a WSL import.
	case 0x0113:
		bar := winRect{28, 144, 554, 149}
		invalidate.Call(hwnd, uintptr(unsafe.Pointer(&bar)), 0)
		return 0
	case 0x8001:
		user32.NewProc("DestroyWindow").Call(hwnd)
		return 0
	case 0x0002:
		user32.NewProc("PostQuitMessage").Call(0)
		return 0
	}
	result, _, _ := defaultProc.Call(hwnd, msg, w, l)
	return result
}

var stageCallback = syscall.NewCallback(windowProc)

func progressLoop(ready chan<- uintptr, done chan<- struct{}) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer close(done)
	handle, _, _ := kernel.NewProc("GetModuleHandleW").Call(0)
	cursor, _, _ := user32.NewProc("LoadCursorW").Call(0, 32512)
	icon, _, _ := user32.NewProc("LoadIconW").Call(handle, 1)
	class := windowClass{proc: stageCallback, instance: handle, icon: icon, cursor: cursor, name: ptr("OpticsStudioStartup31")}
	atom, _, _ := user32.NewProc("RegisterClassW").Call(uintptr(unsafe.Pointer(&class)))
	if atom == 0 {
		ready <- 0
		return
	}
	defer user32.NewProc("UnregisterClassW").Call(uintptr(unsafe.Pointer(class.name)), handle)
	for i, size := range []int32{-14, -25, -17} {
		weight := uintptr(600)
		if i == 2 {
			weight = 400
		}
		fonts[i], _, _ = gdi.NewProc("CreateFontW").Call(uintptr(size), 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 5, 0, uintptr(unsafe.Pointer(ptr("Segoe UI"))))
		if fonts[i] != 0 {
			defer gdi.NewProc("DeleteObject").Call(fonts[i])
		}
	}
	stageStart = time.Now()
	work := winRect{0, 0, 1024, 768}
	user32.NewProc("SystemParametersInfoW").Call(48, 0, uintptr(unsafe.Pointer(&work)), 0)
	x, y := (work.left+work.right-600)/2, (work.top+work.bottom-222)/2
	hwnd, _, _ := user32.NewProc("CreateWindowExW").Call(0x40000, atom, uintptr(unsafe.Pointer(ptr(title))), 0x80c00000, uintptr(x), uintptr(y), 600, 222, 0, 0, handle, 0)
	if hwnd == 0 {
		ready <- 0
		return
	}
	user32.NewProc("ShowWindow").Call(hwnd, 5)
	user32.NewProc("UpdateWindow").Call(hwnd)
	user32.NewProc("SetTimer").Call(hwnd, 1, 40, 0)
	ready <- hwnd
	var msg windowMessage
	get := user32.NewProc("GetMessageW")
	dispatch := user32.NewProc("DispatchMessageW")
	for {
		r, _, _ := get.Call(uintptr(unsafe.Pointer(&msg)), 0, 0, 0)
		if int32(r) <= 0 {
			break
		}
		dispatch.Call(uintptr(unsafe.Pointer(&msg)))
	}
}
