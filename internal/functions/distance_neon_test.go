//go:build arm64

package functions

import (
	"fmt"
	"math"
	"testing"

	"github.com/chewxy/math32"
	"github.com/stretchr/testify/require"
	"golang.org/x/exp/rand"
)

func requireCloseF64(t *testing.T, expected, actual float64, msgAndArgs ...any) {
	t.Helper()
	if math.IsNaN(expected) {
		require.True(t, math.IsNaN(actual), msgAndArgs...)
		return
	}
	tol := math.Max(1e-11, math.Abs(expected)*1e-11)
	require.InDelta(t, expected, actual, tol, msgAndArgs...)
}

func requireCloseF32(t *testing.T, expected, actual float32, scale float64, msgAndArgs ...any) {
	t.Helper()
	if math32.IsNaN(expected) {
		require.True(t, math32.IsNaN(actual), msgAndArgs...)
		return
	}
	tol := math.Max(1e-5, math.Max(math.Abs(float64(expected)), scale)*1e-5)
	require.InDelta(t, float64(expected), float64(actual), tol, msgAndArgs...)
}

func dotScaleF32(x, y []float32) float64 {
	var s float64
	for i := range x {
		s += math.Abs(float64(x[i]) * float64(y[i]))
	}
	return s
}

func dotExactF32(x, y []float32) float64 {
	var s float64
	for i := range x {
		s += float64(x[i]) * float64(y[i])
	}
	return s
}

func TestDistanceNEON_AllSizes(t *testing.T) {
	rand.Seed(2)

	testSizes := make([]int, 0, 270)
	for s := 0; s <= 256; s++ {
		testSizes = append(testSizes, s)
	}
	testSizes = append(testSizes, 1000, 1001, 1023, 1024, 1025, 10_000)

	for _, size := range testSizes {
		x64 := Random[float64](size)
		y64 := Random[float64](size)

		requireCloseF64(t, Dot_Go(x64, y64), Dot_NEON_F64(x64, y64), "Dot_F64 size=%d", size)
		requireCloseF64(t, Norm_Go_F64(x64), Norm_NEON_F64(x64), "Norm_F64 size=%d", size)
		requireCloseF64(t, Distance_Go_F64(x64, y64), Distance_NEON_F64(x64, y64), "Distance_F64 size=%d", size)
		requireCloseF64(t, ManhattanNorm_Go_F64(x64), ManhattanNorm_NEON_F64(x64), "ManhattanNorm_F64 size=%d", size)
		requireCloseF64(t, ManhattanDistance_Go_F64(x64, y64), ManhattanDistance_NEON_F64(x64, y64), "ManhattanDistance_F64 size=%d", size)
		requireCloseF64(t, CosineSimilarity_Go_F64(x64, y64), CosineSimilarity_NEON_F64(x64, y64), "CosineSimilarity_F64 size=%d", size)

		x32 := Random[float32](size)
		y32 := Random[float32](size)
		dScale := dotScaleF32(x32, y32)

		// Compare Dot_NEON_F32 against exact float64 sum (tighter than Dot_Go under cancellation)
		dotGot := Dot_NEON_F32(x32, y32)
		requireCloseF32(t, float32(dotExactF32(x32, y32)), dotGot, dScale, "Dot_F32 exact size=%d", size)
		requireCloseF32(t, Dot_Go(x32, y32), dotGot, dScale, "Dot_F32 go size=%d", size)
		requireCloseF32(t, Norm_Go_F32(x32), Norm_NEON_F32(x32), 0, "Norm_F32 size=%d", size)
		requireCloseF32(t, Distance_Go_F32(x32, y32), Distance_NEON_F32(x32, y32), 0, "Distance_F32 size=%d", size)
		requireCloseF32(t, ManhattanNorm_Go_F32(x32), ManhattanNorm_NEON_F32(x32), 0, "ManhattanNorm_F32 size=%d", size)
		requireCloseF32(t, ManhattanDistance_Go_F32(x32, y32), ManhattanDistance_NEON_F32(x32, y32), 0, "ManhattanDistance_F32 size=%d", size)
		requireCloseF32(t, CosineSimilarity_Go_F32(x32, y32), CosineSimilarity_NEON_F32(x32, y32), 1, "CosineSimilarity_F32 size=%d", size)
	}
}

func TestDistanceNEON_UnalignedAndEdgeCases(t *testing.T) {
	rand.Seed(42)

	// Unaligned sub-slices (every alignment offset mod 16 bytes)
	rawX64 := Random[float64](100)
	rawY64 := Random[float64](100)
	for offX := 0; offX < 4; offX++ {
		for offY := 0; offY < 4; offY++ {
			x := rawX64[offX : offX+73]
			y := rawY64[offY : offY+73]
			requireCloseF64(t, Dot_Go(x, y), Dot_NEON_F64(x, y))
			requireCloseF64(t, Norm_Go_F64(x), Norm_NEON_F64(x))
			requireCloseF64(t, Distance_Go_F64(x, y), Distance_NEON_F64(x, y))
			requireCloseF64(t, ManhattanNorm_Go_F64(x), ManhattanNorm_NEON_F64(x))
			requireCloseF64(t, ManhattanDistance_Go_F64(x, y), ManhattanDistance_NEON_F64(x, y))
			requireCloseF64(t, CosineSimilarity_Go_F64(x, y), CosineSimilarity_NEON_F64(x, y))
		}
	}

	rawX32 := Random[float32](100)
	rawY32 := Random[float32](100)
	for offX := 0; offX < 8; offX++ {
		for offY := 0; offY < 8; offY++ {
			x := rawX32[offX : offX+73]
			y := rawY32[offY : offY+73]
			dScale := dotScaleF32(x, y)
			requireCloseF32(t, float32(dotExactF32(x, y)), Dot_NEON_F32(x, y), dScale)
			requireCloseF32(t, Norm_Go_F32(x), Norm_NEON_F32(x), 0)
			requireCloseF32(t, Distance_Go_F32(x, y), Distance_NEON_F32(x, y), 0)
			requireCloseF32(t, ManhattanNorm_Go_F32(x), ManhattanNorm_NEON_F32(x), 0)
			requireCloseF32(t, ManhattanDistance_Go_F32(x, y), ManhattanDistance_NEON_F32(x, y), 0)
			requireCloseF32(t, CosineSimilarity_Go_F32(x, y), CosineSimilarity_NEON_F32(x, y), 1)
		}
	}

	// Deterministic edge cases: zeros, identical, antiparallel, orthogonal
	zeros64 := make([]float64, 19)
	require.Equal(t, 0.0, Dot_NEON_F64(zeros64, zeros64))
	require.Equal(t, 0.0, Norm_NEON_F64(zeros64))
	require.Equal(t, 0.0, Distance_NEON_F64(zeros64, zeros64))
	require.Equal(t, 0.0, ManhattanNorm_NEON_F64(zeros64))
	require.Equal(t, 0.0, ManhattanDistance_NEON_F64(zeros64, zeros64))
	require.True(t, math.IsNaN(CosineSimilarity_NEON_F64(zeros64, zeros64)))

	zeros32 := make([]float32, 35)
	require.Equal(t, float32(0), Dot_NEON_F32(zeros32, zeros32))
	require.Equal(t, float32(0), Norm_NEON_F32(zeros32))
	require.Equal(t, float32(0), Distance_NEON_F32(zeros32, zeros32))
	require.Equal(t, float32(0), ManhattanNorm_NEON_F32(zeros32))
	require.Equal(t, float32(0), ManhattanDistance_NEON_F32(zeros32, zeros32))
	require.True(t, math32.IsNaN(CosineSimilarity_NEON_F32(zeros32, zeros32)))

	pos32 := []float32{1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17}
	neg32 := make([]float32, len(pos32))
	for i, v := range pos32 {
		neg32[i] = -v
	}
	require.Equal(t, float32(0), Distance_NEON_F32(pos32, pos32))
	require.Equal(t, float32(0), ManhattanDistance_NEON_F32(pos32, pos32))
	requireCloseF32(t, 1, CosineSimilarity_NEON_F32(pos32, pos32), 1)
	requireCloseF32(t, -1, CosineSimilarity_NEON_F32(pos32, neg32), 1)
	requireCloseF32(t, 153, ManhattanNorm_NEON_F32(pos32), 0)
	requireCloseF32(t, 306, ManhattanDistance_NEON_F32(pos32, neg32), 0)

	// Orthogonal vectors
	a32 := []float32{1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0}
	b32 := []float32{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1}
	require.Equal(t, float32(0), Dot_NEON_F32(a32, b32))
	require.Equal(t, float32(0), CosineSimilarity_NEON_F32(a32, b32))
}

var (
	benchSinkF64 float64
	benchSinkF32 float32
)

func BenchmarkDistanceNEON(b *testing.B) {
	for _, size := range sizes {
		x64 := Random[float64](size)
		y64 := Random[float64](size)
		x32 := Random[float32](size)
		y32 := Random[float32](size)

		b.Run(fmt.Sprintf("dot_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Dot_Go(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("dot_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Dot_NEON_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("dot_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Dot_Go(x32, y32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("dot_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Dot_NEON_F32(x32, y32)
			}
			benchSinkF32 = r
		})

		b.Run(fmt.Sprintf("norm_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Norm_Go_F64(x64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("norm_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Norm_NEON_F64(x64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("norm_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Norm_Go_F32(x32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("norm_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Norm_NEON_F32(x32)
			}
			benchSinkF32 = r
		})

		b.Run(fmt.Sprintf("dist_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Distance_Go_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("dist_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = Distance_NEON_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("dist_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Distance_Go_F32(x32, y32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("dist_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = Distance_NEON_F32(x32, y32)
			}
			benchSinkF32 = r
		})

		b.Run(fmt.Sprintf("mnorm_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = ManhattanNorm_Go_F64(x64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("mnorm_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = ManhattanNorm_NEON_F64(x64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("mnorm_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = ManhattanNorm_Go_F32(x32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("mnorm_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = ManhattanNorm_NEON_F32(x32)
			}
			benchSinkF32 = r
		})

		b.Run(fmt.Sprintf("mdist_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = ManhattanDistance_Go_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("mdist_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = ManhattanDistance_NEON_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("mdist_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = ManhattanDistance_Go_F32(x32, y32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("mdist_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = ManhattanDistance_NEON_F32(x32, y32)
			}
			benchSinkF32 = r
		})

		b.Run(fmt.Sprintf("cosim_go_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = CosineSimilarity_Go_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("cosim_neon_f64_%d", size), func(b *testing.B) {
			var r float64
			for i := 0; i < b.N; i++ {
				r = CosineSimilarity_NEON_F64(x64, y64)
			}
			benchSinkF64 = r
		})
		b.Run(fmt.Sprintf("cosim_go_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = CosineSimilarity_Go_F32(x32, y32)
			}
			benchSinkF32 = r
		})
		b.Run(fmt.Sprintf("cosim_neon_f32_%d", size), func(b *testing.B) {
			var r float32
			for i := 0; i < b.N; i++ {
				r = CosineSimilarity_NEON_F32(x32, y32)
			}
			benchSinkF32 = r
		})
	}
}
