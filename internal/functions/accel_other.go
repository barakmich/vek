//go:build !amd64 && !arm64

package functions

const UseAVX2 = false
const UseNEON = false

// Acceleration reports whether SIMD acceleration is currently enabled.
func Acceleration() bool {
	return false
}

// SetAcceleration toggles SIMD acceleration. Not thread safe.
func SetAcceleration(enabled bool) {
	if enabled {
		panic("acceleration not supported on this platform")
	}
}
