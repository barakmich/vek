package functions

// Arithmetic

//go:noescape
func Add_NEON_F64(x, y []float64)

//go:noescape
func Add_NEON_F32(x, y []float32)

//go:noescape
func AddNumber_NEON_F64(x []float64, a float64)

//go:noescape
func AddNumber_NEON_F32(x []float32, a float32)

//go:noescape
func Sub_NEON_F64(x, y []float64)

//go:noescape
func Sub_NEON_F32(x, y []float32)

//go:noescape
func SubNumber_NEON_F64(x []float64, a float64)

//go:noescape
func SubNumber_NEON_F32(x []float32, a float32)

//go:noescape
func Mul_NEON_F64(x, y []float64)

//go:noescape
func Mul_NEON_F32(x, y []float32)

//go:noescape
func MulNumber_NEON_F64(x []float64, a float64)

//go:noescape
func MulNumber_NEON_F32(x []float32, a float32)

//go:noescape
func Div_NEON_F64(x, y []float64)

//go:noescape
func Div_NEON_F32(x, y []float32)

//go:noescape
func DivNumber_NEON_F64(x []float64, a float64)

//go:noescape
func DivNumber_NEON_F32(x []float32, a float32)

//go:noescape
func Abs_NEON_F64(x []float64)

//go:noescape
func Abs_NEON_F32(x []float32)

//go:noescape
func Neg_NEON_F64(x []float64)

//go:noescape
func Neg_NEON_F32(x []float32)

//go:noescape
func Inv_NEON_F64(x []float64)

//go:noescape
func Inv_NEON_F32(x []float32)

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
