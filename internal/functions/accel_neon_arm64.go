package functions

// Distance

//go:noescape
func Dot_NEON_F64(x, y []float64) float64

//go:noescape
func Dot_NEON_F32(x, y []float32) float32

//go:noescape
func Norm_NEON_F64(x []float64) float64

//go:noescape
func Norm_NEON_F32(x []float32) float32

//go:noescape
func Distance_NEON_F64(x, y []float64) float64

//go:noescape
func Distance_NEON_F32(x, y []float32) float32

//go:noescape
func ManhattanNorm_NEON_F64(x []float64) float64

//go:noescape
func ManhattanNorm_NEON_F32(x []float32) float32

//go:noescape
func ManhattanDistance_NEON_F64(x, y []float64) float64

//go:noescape
func ManhattanDistance_NEON_F32(x, y []float32) float32

//go:noescape
func CosineSimilarity_NEON_F64(x, y []float64) float64

//go:noescape
func CosineSimilarity_NEON_F32(x, y []float32) float32
