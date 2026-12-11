#include "textflag.h"

// Arithmetic (ARM64 NEON)
//
// In-place element-wise kernels unrolled 4×128-bit (8×float64 or 16×float32 = 64B/iter),
// followed by a 1×128-bit vector loop and scalar tail.

#define ARITH_BIN_F64(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	MOVD	y_base+24(FP), R1; \
	CMP	$8, R2; \
	BLO	tail2; \
loop8: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VLD1.P	64(R1), [V20.B16, V21.B16, V22.B16, V23.B16]; \
	VOP	V20.D2, V16.D2, V16.D2; \
	VOP	V21.D2, V17.D2, V17.D2; \
	VOP	V22.D2, V18.D2, V18.D2; \
	VOP	V23.D2, V19.D2, V19.D2; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$8, R2; \
	CMP	$8, R2; \
	BHS	loop8; \
tail2: \
	CMP	$2, R2; \
	BLO	tail1; \
loop2: \
	VLD1	(R0), [V16.B16]; \
	VLD1.P	16(R1), [V20.B16]; \
	VOP	V20.D2, V16.D2, V16.D2; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$2, R2; \
	CMP	$2, R2; \
	BHS	loop2; \
tail1: \
	CBZ	R2, done; \
	FMOVD	(R0), F16; \
	FMOVD	(R1), F20; \
	SOP	F20, F16, F16; \
	FMOVD	F16, (R0); \
done: \
	RET

#define ARITH_BIN_F32(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	MOVD	y_base+24(FP), R1; \
	CMP	$16, R2; \
	BLO	tail4; \
loop16: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VLD1.P	64(R1), [V20.B16, V21.B16, V22.B16, V23.B16]; \
	VOP	V20.S4, V16.S4, V16.S4; \
	VOP	V21.S4, V17.S4, V17.S4; \
	VOP	V22.S4, V18.S4, V18.S4; \
	VOP	V23.S4, V19.S4, V19.S4; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$16, R2; \
	CMP	$16, R2; \
	BHS	loop16; \
tail4: \
	CMP	$4, R2; \
	BLO	tail1_check; \
loop4: \
	VLD1	(R0), [V16.B16]; \
	VLD1.P	16(R1), [V20.B16]; \
	VOP	V20.S4, V16.S4, V16.S4; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$4, R2; \
	CMP	$4, R2; \
	BHS	loop4; \
tail1_check: \
	CBZ	R2, done; \
tail1: \
	FMOVS	(R0), F16; \
	FMOVS.P	4(R1), F20; \
	SOP	F20, F16, F16; \
	FMOVS.P	F16, 4(R0); \
	SUBS	$1, R2; \
	BNE	tail1; \
done: \
	RET

#define ARITH_SCALAR_BODY_F64(VOP, SOP) \
	CMP	$8, R2; \
	BLO	tail2; \
loop8: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VOP	V0.D2, V16.D2, V16.D2; \
	VOP	V0.D2, V17.D2, V17.D2; \
	VOP	V0.D2, V18.D2, V18.D2; \
	VOP	V0.D2, V19.D2, V19.D2; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$8, R2; \
	CMP	$8, R2; \
	BHS	loop8; \
tail2: \
	CMP	$2, R2; \
	BLO	tail1; \
loop2: \
	VLD1	(R0), [V16.B16]; \
	VOP	V0.D2, V16.D2, V16.D2; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$2, R2; \
	CMP	$2, R2; \
	BHS	loop2; \
tail1: \
	CBZ	R2, done; \
	FMOVD	(R0), F16; \
	SOP	F0, F16, F16; \
	FMOVD	F16, (R0); \
done: \
	RET

#define ARITH_SCALAR_F64(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	CBZ	R2, done; \
	MOVD	a+24(FP), R3; \
	VDUP	R3, V0.D2; \
	ARITH_SCALAR_BODY_F64(VOP, SOP)

#define ARITH_SCALAR_BODY_F32(VOP, SOP) \
	CMP	$16, R2; \
	BLO	tail4; \
loop16: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VOP	V0.S4, V16.S4, V16.S4; \
	VOP	V0.S4, V17.S4, V17.S4; \
	VOP	V0.S4, V18.S4, V18.S4; \
	VOP	V0.S4, V19.S4, V19.S4; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$16, R2; \
	CMP	$16, R2; \
	BHS	loop16; \
tail4: \
	CMP	$4, R2; \
	BLO	tail1_check; \
loop4: \
	VLD1	(R0), [V16.B16]; \
	VOP	V0.S4, V16.S4, V16.S4; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$4, R2; \
	CMP	$4, R2; \
	BHS	loop4; \
tail1_check: \
	CBZ	R2, done; \
tail1: \
	FMOVS	(R0), F16; \
	SOP	F0, F16, F16; \
	FMOVS.P	F16, 4(R0); \
	SUBS	$1, R2; \
	BNE	tail1; \
done: \
	RET

#define ARITH_SCALAR_F32(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	CBZ	R2, done; \
	FMOVS	a+24(FP), F0; \
	VDUP	V0.S[0], V0.S4; \
	ARITH_SCALAR_BODY_F32(VOP, SOP)

#define ARITH_UNARY_F64(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	CMP	$8, R2; \
	BLO	tail2; \
loop8: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VOP	V16.D2, V16.D2; \
	VOP	V17.D2, V17.D2; \
	VOP	V18.D2, V18.D2; \
	VOP	V19.D2, V19.D2; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$8, R2; \
	CMP	$8, R2; \
	BHS	loop8; \
tail2: \
	CMP	$2, R2; \
	BLO	tail1; \
loop2: \
	VLD1	(R0), [V16.B16]; \
	VOP	V16.D2, V16.D2; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$2, R2; \
	CMP	$2, R2; \
	BHS	loop2; \
tail1: \
	CBZ	R2, done; \
	FMOVD	(R0), F16; \
	SOP	F16, F16; \
	FMOVD	F16, (R0); \
done: \
	RET

#define ARITH_UNARY_F32(VOP, SOP) \
	MOVD	x_base+0(FP), R0; \
	MOVD	x_len+8(FP), R2; \
	CMP	$16, R2; \
	BLO	tail4; \
loop16: \
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]; \
	VOP	V16.S4, V16.S4; \
	VOP	V17.S4, V17.S4; \
	VOP	V18.S4, V18.S4; \
	VOP	V19.S4, V19.S4; \
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0); \
	SUB	$16, R2; \
	CMP	$16, R2; \
	BHS	loop16; \
tail4: \
	CMP	$4, R2; \
	BLO	tail1_check; \
loop4: \
	VLD1	(R0), [V16.B16]; \
	VOP	V16.S4, V16.S4; \
	VST1.P	[V16.B16], 16(R0); \
	SUB	$4, R2; \
	CMP	$4, R2; \
	BHS	loop4; \
tail1_check: \
	CBZ	R2, done; \
tail1: \
	FMOVS	(R0), F16; \
	SOP	F16, F16; \
	FMOVS.P	F16, 4(R0); \
	SUBS	$1, R2; \
	BNE	tail1; \
done: \
	RET

// Binary element-wise operations

// func Add_NEON_F64(x, y []float64)
TEXT ·Add_NEON_F64(SB), NOSPLIT, $0-48
	ARITH_BIN_F64(VFADD, FADDD)

// func Add_NEON_F32(x, y []float32)
TEXT ·Add_NEON_F32(SB), NOSPLIT, $0-48
	ARITH_BIN_F32(VFADD, FADDS)

// func Sub_NEON_F64(x, y []float64)
TEXT ·Sub_NEON_F64(SB), NOSPLIT, $0-48
	ARITH_BIN_F64(VFSUB, FSUBD)

// func Sub_NEON_F32(x, y []float32)
TEXT ·Sub_NEON_F32(SB), NOSPLIT, $0-48
	ARITH_BIN_F32(VFSUB, FSUBS)

// func Mul_NEON_F64(x, y []float64)
TEXT ·Mul_NEON_F64(SB), NOSPLIT, $0-48
	ARITH_BIN_F64(VFMUL, FMULD)

// func Mul_NEON_F32(x, y []float32)
TEXT ·Mul_NEON_F32(SB), NOSPLIT, $0-48
	ARITH_BIN_F32(VFMUL, FMULS)

// func Div_NEON_F64(x, y []float64)
TEXT ·Div_NEON_F64(SB), NOSPLIT, $0-48
	ARITH_BIN_F64(VFDIV, FDIVD)

// func Div_NEON_F32(x, y []float32)
TEXT ·Div_NEON_F32(SB), NOSPLIT, $0-48
	ARITH_BIN_F32(VFDIV, FDIVS)

// Vector-scalar operations

// func AddNumber_NEON_F64(x []float64, a float64)
TEXT ·AddNumber_NEON_F64(SB), NOSPLIT, $0-32
	ARITH_SCALAR_F64(VFADD, FADDD)

// func AddNumber_NEON_F32(x []float32, a float32)
TEXT ·AddNumber_NEON_F32(SB), NOSPLIT, $0-28
	ARITH_SCALAR_F32(VFADD, FADDS)

// func SubNumber_NEON_F64(x []float64, a float64)
TEXT ·SubNumber_NEON_F64(SB), NOSPLIT, $0-32
	ARITH_SCALAR_F64(VFSUB, FSUBD)

// func SubNumber_NEON_F32(x []float32, a float32)
TEXT ·SubNumber_NEON_F32(SB), NOSPLIT, $0-28
	ARITH_SCALAR_F32(VFSUB, FSUBS)

// func MulNumber_NEON_F64(x []float64, a float64)
TEXT ·MulNumber_NEON_F64(SB), NOSPLIT, $0-32
	ARITH_SCALAR_F64(VFMUL, FMULD)

// func MulNumber_NEON_F32(x []float32, a float32)
TEXT ·MulNumber_NEON_F32(SB), NOSPLIT, $0-28
	ARITH_SCALAR_F32(VFMUL, FMULS)

// DivNumber multiplies by 1/a (matches AVX2 -ffast-math optimization).
// func DivNumber_NEON_F64(x []float64, a float64)
TEXT ·DivNumber_NEON_F64(SB), NOSPLIT, $0-32
	MOVD	x_base+0(FP), R0
	MOVD	x_len+8(FP), R2
	CBZ	R2, done
	FMOVD	a+24(FP), F0
	FMOVD	$(1.0), F1
	FDIVD	F0, F1, F0
	FMOVD	F0, R3
	VDUP	R3, V0.D2
	ARITH_SCALAR_BODY_F64(VFMUL, FMULD)

// func DivNumber_NEON_F32(x []float32, a float32)
TEXT ·DivNumber_NEON_F32(SB), NOSPLIT, $0-28
	MOVD	x_base+0(FP), R0
	MOVD	x_len+8(FP), R2
	CBZ	R2, done
	FMOVS	a+24(FP), F0
	FMOVS	$(1.0), F1
	FDIVS	F0, F1, F0
	VDUP	V0.S[0], V0.S4
	ARITH_SCALAR_BODY_F32(VFMUL, FMULS)

// Unary operations

// func Abs_NEON_F64(x []float64)
TEXT ·Abs_NEON_F64(SB), NOSPLIT, $0-24
	ARITH_UNARY_F64(VFABS, FABSD)

// func Abs_NEON_F32(x []float32)
TEXT ·Abs_NEON_F32(SB), NOSPLIT, $0-24
	ARITH_UNARY_F32(VFABS, FABSS)

// func Neg_NEON_F64(x []float64)
TEXT ·Neg_NEON_F64(SB), NOSPLIT, $0-24
	ARITH_UNARY_F64(VFNEG, FNEGD)

// func Neg_NEON_F32(x []float32)
TEXT ·Neg_NEON_F32(SB), NOSPLIT, $0-24
	ARITH_UNARY_F32(VFNEG, FNEGS)

// func Inv_NEON_F64(x []float64)
TEXT ·Inv_NEON_F64(SB), NOSPLIT, $0-24
	MOVD	x_base+0(FP), R0
	MOVD	x_len+8(FP), R2
	CBZ	R2, done
	FMOVD	$(1.0), F0
	FMOVD	F0, R3
	VDUP	R3, V0.D2
	CMP	$8, R2
	BLO	tail2
loop8:
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]
	VFDIV	V16.D2, V0.D2, V16.D2
	VFDIV	V17.D2, V0.D2, V17.D2
	VFDIV	V18.D2, V0.D2, V18.D2
	VFDIV	V19.D2, V0.D2, V19.D2
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0)
	SUB	$8, R2
	CMP	$8, R2
	BHS	loop8
tail2:
	CMP	$2, R2
	BLO	tail1
loop2:
	VLD1	(R0), [V16.B16]
	VFDIV	V16.D2, V0.D2, V16.D2
	VST1.P	[V16.B16], 16(R0)
	SUB	$2, R2
	CMP	$2, R2
	BHS	loop2
tail1:
	CBZ	R2, done
	FMOVD	(R0), F16
	FDIVD	F16, F0, F16
	FMOVD	F16, (R0)
done:
	RET

// func Inv_NEON_F32(x []float32)
TEXT ·Inv_NEON_F32(SB), NOSPLIT, $0-24
	MOVD	x_base+0(FP), R0
	MOVD	x_len+8(FP), R2
	CBZ	R2, done
	FMOVS	$(1.0), F0
	VDUP	V0.S[0], V0.S4
	CMP	$16, R2
	BLO	tail4
loop16:
	VLD1	(R0), [V16.B16, V17.B16, V18.B16, V19.B16]
	VFDIV	V16.S4, V0.S4, V16.S4
	VFDIV	V17.S4, V0.S4, V17.S4
	VFDIV	V18.S4, V0.S4, V18.S4
	VFDIV	V19.S4, V0.S4, V19.S4
	VST1.P	[V16.B16, V17.B16, V18.B16, V19.B16], 64(R0)
	SUB	$16, R2
	CMP	$16, R2
	BHS	loop16
tail4:
	CMP	$4, R2
	BLO	tail1_check
loop4:
	VLD1	(R0), [V16.B16]
	VFDIV	V16.S4, V0.S4, V16.S4
	VST1.P	[V16.B16], 16(R0)
	SUB	$4, R2
	CMP	$4, R2
	BHS	loop4
tail1_check:
	CBZ	R2, done
tail1:
	FMOVS	(R0), F16
	FDIVS	F16, F0, F16
	FMOVS.P	F16, 4(R0)
	SUBS	$1, R2
	BNE	tail1
done:
	RET
