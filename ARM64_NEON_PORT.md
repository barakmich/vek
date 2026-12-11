# ARM64 NEON Port Checklist

Tracking checklist for porting the x86-64 AVX2 assembly kernels in `internal/functions/accel_avx2_amd64.s` to ARM64 NEON (ASIMD).

## Summary

| Group | Status | ASM Kernels |
| :--- | :--- | ---: |
| [1. Arithmetic](#1-arithmetic) | **Implemented** | 22 |
| [2. Aggregates](#2-aggregates) | Unimplemented | 8 |
| [3. Distance & Norms](#3-distance--norms) | **Implemented** | 12 |
| [4. Matrix Operations](#4-matrix-operations) | Unimplemented | 8 |
| [5. Special Math — Hardware FP](#5-special-math--hardware-fp) | Unimplemented | 8 |
| [6. Special Math — Transcendentals](#6-special-math--transcendentals) | Unimplemented | 9 |
| [7. Min, Max & Search](#7-min-max--search) | Unimplemented | 14 |
| [8. Element-Wise Comparisons](#8-element-wise-comparisons) | Unimplemented | 24 |
| [9. Boolean Operations](#9-boolean-operations) | Unimplemented | 8 |
| [10. Construction & Type Conversions](#10-construction--type-conversions) | Unimplemented | 18 |
| **Total** | **34 / 131** | **131** |

---

## 1. Arithmetic

**Status:** Implemented (`internal/functions/arithmetic_neon_arm64.s`)

- [x] **Element-wise vector ops** (`F64`, `F32`): `Add`, `Sub`, `Mul`, `Div`
- [x] **Vector-scalar ops** (`F64`, `F32`): `AddNumber`, `SubNumber`, `MulNumber`, `DivNumber`
- [x] **Unary ops** (`F64`, `F32`): `Abs`, `Neg`, `Inv`

---

## 2. Aggregates

**Status:** Unimplemented

- [ ] **Reductions** (`F64`, `F32`): `Sum`, `Prod`
- [ ] **Prefix scans** (`F64`, `F32`): `CumSum`, `CumProd`

---

## 3. Distance & Norms

**Status:** Implemented (`internal/functions/accel_neon_arm64.s`)

- [x] **Inner product & Euclidean metrics** (`F64`, `F32`): `Dot`, `Norm`, `Distance`
- [x] **Manhattan metrics** (`F64`, `F32`): `ManhattanNorm`, `ManhattanDistance`
- [x] **Cosine similarity** (`F64`, `F32`): `CosineSimilarity`

---

## 4. Matrix Operations

**Status:** Unimplemented

- [ ] **4×4 matrix multiply** (`F64`, `F32`): `Mat4Mul`
- [ ] **General & tiled matrix multiply** (`F64`, `F32`): `MatMul`, `MatMulTiled`
- [ ] **Matrix-vector multiply** (`F64`, `F32`): `MatMulVec`

---

## 5. Special Math — Hardware FP

**Status:** Unimplemented

- [ ] **Square root** (`F64`, `F32`): `Sqrt`
- [ ] **Rounding** (`F64`, `F32`): `Round`, `Floor`, `Ceil`

---

## 6. Special Math — Transcendentals

**Status:** Unimplemented

- [ ] **Power** (`F64`, `F32`): `Pow` (vectorized main loop; AVX2 uses `Pow_4x` / `Pow_8x`)
- [ ] **Trigonometric** (`F32` only): `Sin`, `Cos`, `SinCos`
- [ ] **Exponential & logarithmic** (`F32` only): `Exp`, `Log`, `Log2`, `Log10` (vectorized main loops; AVX2 uses `*_Len8x`)

---

## 7. Min, Max & Search

**Status:** Unimplemented

- [ ] **Reductions** (`F64`, `F32`): `Min`, `Max`
- [ ] **Element-wise min/max** (`F64`, `F32`): `Minimum`, `MinimumNumber`, `Maximum`, `MaximumNumber`
- [ ] **Linear search** (`F64`, `F32`): `Find`

---

## 8. Element-Wise Comparisons

**Status:** Unimplemented

- [ ] **Vector-to-vector** (`F64`, `F32` → `[]bool`): `Lt`, `Lte`, `Gt`, `Gte`, `Eq`, `Neq`
- [ ] **Vector-to-scalar** (`F64`, `F32` → `[]bool`): `LtNumber`, `LteNumber`, `GtNumber`, `GteNumber`, `EqNumber`, `NeqNumber`

---

## 9. Boolean Operations

**Status:** Unimplemented

- [ ] **Element-wise bitwise/logical**: `Not`, `And`, `Or`, `Xor`
- [ ] **Predicates & count**: `All`, `Any`, `None`, `Count`

---

## 10. Construction & Type Conversions

**Status:** Unimplemented

- [ ] **Fill & sequence** (`F64`, `F32`): `Repeat`, `Range`
- [ ] **Conversions to float** (`F64`, `F32`): `FromBool`, `FromInt32`, `FromInt64`, `FromFloat32` (→ `F64`), `FromFloat64` (→ `F32`)
- [ ] **Conversions from float** (`F64`, `F32`): `ToBool`, `ToInt32`, `ToInt64`
