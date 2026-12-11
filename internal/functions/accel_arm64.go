package functions

import "golang.org/x/sys/cpu"

const UseAVX2 = false

var UseNEON bool = cpu.ARM64.HasASIMD

// Acceleration reports whether SIMD acceleration is currently enabled.
func Acceleration() bool {
	return UseNEON
}

// SetAcceleration toggles SIMD acceleration. Not thread safe.
func SetAcceleration(enabled bool) {
	if enabled && !cpu.ARM64.HasASIMD {
		panic("acceleration not supported on this platform")
	}
	UseNEON = enabled
}
