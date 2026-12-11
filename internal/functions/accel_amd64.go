package functions

import (
	"golang.org/x/sys/cpu"
	"runtime"
)

var UseAVX2 bool = cpu.X86.HasAVX2 && cpu.X86.HasFMA && runtime.GOOS != "darwin"

const UseNEON = false

// Acceleration reports whether SIMD acceleration is currently enabled.
func Acceleration() bool {
	return UseAVX2
}

// SetAcceleration toggles SIMD acceleration. Not thread safe.
func SetAcceleration(enabled bool) {
	if enabled && !(cpu.X86.HasAVX2 && cpu.X86.HasFMA) {
		panic("acceleration not supported on this platform")
	}
	UseAVX2 = enabled
}
