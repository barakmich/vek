//go:build !arm64

package functions

// Distance

func Dot_NEON_F64(x, y []float64) float64 {
	panic("not implemented")
}

func Dot_NEON_F32(x, y []float32) float32 {
	panic("not implemented")
}

func Norm_NEON_F64(x []float64) float64 {
	panic("not implemented")
}

func Norm_NEON_F32(x []float32) float32 {
	panic("not implemented")
}

func Distance_NEON_F64(x, y []float64) float64 {
	panic("not implemented")
}

func Distance_NEON_F32(x, y []float32) float32 {
	panic("not implemented")
}

func ManhattanNorm_NEON_F64(x []float64) float64 {
	panic("not implemented")
}

func ManhattanNorm_NEON_F32(x []float32) float32 {
	panic("not implemented")
}

func ManhattanDistance_NEON_F64(x, y []float64) float64 {
	panic("not implemented")
}

func ManhattanDistance_NEON_F32(x, y []float32) float32 {
	panic("not implemented")
}

func CosineSimilarity_NEON_F64(x, y []float64) float64 {
	panic("not implemented")
}

func CosineSimilarity_NEON_F32(x, y []float32) float32 {
	panic("not implemented")
}
