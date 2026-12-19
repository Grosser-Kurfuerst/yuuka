//go:build hip && linux

package hip

import "github.com/yuuka-ai/yuuka/tensor"

// traitOf returns the shared quantization descriptor of dtype. An unknown
// dtype yields the zero descriptor, so every capability predicate is false.
func traitOf(dtype tensor.DType) tensor.QuantTraits {
	traits, _ := tensor.DTypeTraits(dtype)
	return traits
}

// DTypeTraits returns the exported quantization descriptor used by the model
// planners. An unknown dtype yields the zero descriptor.
func DTypeTraits(dtype tensor.DType) tensor.QuantTraits { return traitOf(dtype) }

// RouteOpClass identifies the operator family a route candidate serves.
type RouteOpClass uint8

const (
	// OpClassDensePrefill is a dense prefill matrix projection.
	OpClassDensePrefill RouteOpClass = iota
	// OpClassDecodeMatvec is a single-row decode matrix-vector projection.
	OpClassDecodeMatvec
	// OpClassLMHead is the streaming output projection.
	OpClassLMHead
	// OpClassMoEExperts is a routed-expert projection.
	OpClassMoEExperts
	// OpClassMoEShared is the shared-expert projection.
	OpClassMoEShared
)

// String returns the diagnostic name of an operator class.
func (c RouteOpClass) String() string {
	switch c {
	case OpClassDensePrefill:
		return "dense-prefill"
	case OpClassDecodeMatvec:
		return "decode-matvec"
	case OpClassLMHead:
		return "lm-head"
	case OpClassMoEExperts:
		return "moe-experts"
	case OpClassMoEShared:
		return "moe-shared"
	default:
		return "unknown"
	}
}

// NumericalClass marks the numerical contract of a route. Exact routes keep
// the tier-1/parity arithmetic; fast routes meet the diverse-criteria gate.
type NumericalClass uint8

const (
	// NumericalExact keeps the reference/parity arithmetic of its family.
	NumericalExact NumericalClass = iota
	// NumericalFast is a measured tier-2 route that drifts from the reference.
	NumericalFast
)

// String returns the diagnostic name of a numerical class.
func (n NumericalClass) String() string {
	if n == NumericalFast {
		return "fast"
	}
	return "exact"
}

// RouteShape is the concrete shape a route candidate is queried for.
type RouteShape struct {
	Rows, K, N int64
}

// RouteCandidate is one plan-level route for an operator class and dtype.
// Exactly one of Path, Decode, and MoE is meaningful for the class.
type RouteCandidate struct {
	Class      RouteOpClass
	Device     string
	Numerical  NumericalClass
	Portable   bool
	Path       PrefillPath
	Decode     DecodeGemvPath
	MoE        MoEPrefillPath
	FallbackOf string
}

// denseF16Rule is one measured cell of the wide F16 dense route table, keyed
// by device, dtype, shape, and row bucket.
type denseF16Rule struct {
	device  string
	dtype   tensor.DType
	inExact int64
	outMin  int64
	outMax  int64
	minRows int64
	maxRows int64
}

// denseF16Rules is the measured wide F16 dense shape table. An empty inExact
// is a wildcard K; outMax zero is unbounded. Rows outside the cell fall back to
// the portable prefill selector. The mixed-quant cells cover the qwen4exp planner's
// largest measurement submission (16384 rows); the prefill row cap is enforced by
// the planner, so the table admits every row count the planner can submit.
var denseF16Rules = [...]denseF16Rule{
	// BF16 indexer query and PLE key/value projections.
	{device: "gfx1151", dtype: tensor.BF16, outMin: 512, minRows: 128},
	// Mixed-quantization qwen4exp attention and recurrent projections.
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 512, outMax: 512, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q4_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q5_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.Q6_K, inExact: 512, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 2048, outMin: 4096, outMax: 4096, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 2048, outMin: 8192, outMax: 8192, minRows: 128, maxRows: 16384},
	{device: "gfx1151", dtype: tensor.IQ4XS, inExact: 4096, outMin: 2048, outMax: 2048, minRows: 128, maxRows: 16384},
	// Q8_0 hyper-connection up, output, and query projections.
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 256, outMin: 4096, minRows: 128},
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 4096, outMin: 2048, minRows: 256},
	{device: "gfx1151", dtype: tensor.Q8_0, inExact: 2048, outMin: 4096, minRows: 128},
}

// MoEF16AutoDType reports whether the measured default dispatch selects the
// F16 expert route for a dtype at any row count. Capability (MoEF16DType) is
// wider than the production policy so an A/B forced route can exercise a
// candidate dtype before its measurement promotes it.
func MoEF16AutoDType(dtype tensor.DType) bool {
	switch dtype {
	case tensor.Q4_K, tensor.Q5_K, tensor.Q6_K, tensor.Q8_0:
		return true
	default:
		return false
	}
}

// MoEF16AutoEligible applies the measured default policy for a routed-expert
// layer: the K-quant/Q8_0 pair takes F16 from the fast row floor; an IQ pair
// with no quantized alternative (IQ1_M) takes it from the same floor because
// the FP32 grouped fallback measures 2-7x slower; the remaining IQ codebooks
// take it from 512 rows, where the GSQ shape sweep beat int8 WMMA on every
// measured pair (gate/up and down 1.4-3.6 ms vs 2.6-12.5 ms).
func MoEF16AutoEligible(gate, down tensor.DType, rows int64) bool {
	if rows < MoEF16MinRows || !MoEF16DType(gate) || !MoEF16DType(down) {
		return false
	}
	if MoEF16AutoDType(gate) && MoEF16AutoDType(down) {
		return true
	}
	quantized := func(dtype tensor.DType) bool {
		traits := traitOf(dtype)
		return traits.MoEInt8Digits || traits.MoEDP4A
	}
	if !quantized(gate) || !quantized(down) {
		return true
	}
	return rows >= 512
}

// DenseF16ShapeEligible reports whether the measured wide F16 dense table
// selects the route for a device, dtype, row bucket, and shape bucket. The
// portable selector remains the fallback for every cell outside the table.
func DenseF16ShapeEligible(device string, dtype tensor.DType, rows, nIn, nOut int64) bool {
	traits := traitOf(dtype)
	if !traits.F16Dense || rows < traits.F16DenseMinRows ||
		nIn%traits.F16DenseKAlign != 0 || nOut%traits.F16DenseNAlign != 0 || nOut <= 256 {
		return false
	}
	for _, rule := range denseF16Rules {
		if rule.device != device || rule.dtype != dtype {
			continue
		}
		if rule.inExact != 0 && rule.inExact != nIn {
			continue
		}
		if nOut < rule.outMin || (rule.outMax != 0 && nOut > rule.outMax) {
			continue
		}
		if rows < rule.minRows || (rule.maxRows != 0 && rows > rule.maxRows) {
			continue
		}
		return true
	}
	return false
}

// densePrefillCandidates returns the ordered dense prefill routes for a dtype
// and shape. The first entry is the selected route; the portable route follows
// a fast table match so a rejected fast arm never drops the fallback.
func densePrefillCandidates(device string, dtype tensor.DType, shape RouteShape, fast bool) []RouteCandidate {
	traits := traitOf(dtype)
	if !traits.HIPDense {
		return nil
	}
	var out []RouteCandidate
	if fast && DenseF16ShapeEligible(device, dtype, shape.Rows, shape.K, shape.N) {
		out = append(out, RouteCandidate{
			Class: OpClassDensePrefill, Device: device, Numerical: NumericalFast, Path: PrefillF16,
		})
	}
	portable := portableDensePrefillPath(dtype, shape)
	candidate := RouteCandidate{
		Class: OpClassDensePrefill, Device: "portable", Numerical: numericalClassOfPrefill(portable),
		Portable: true, Path: portable,
	}
	if len(out) != 0 {
		candidate.FallbackOf = "gfx1151-table"
	}
	out = append(out, candidate)
	return out
}

// portableDensePrefillPath is the portable shape fallback used when no device
// table cell matches.
func portableDensePrefillPath(dtype tensor.DType, shape RouteShape) PrefillPath {
	return SelectPrefillPath(dtype, shape.Rows, shape.K, shape.N)
}

func numericalClassOfPrefill(path PrefillPath) NumericalClass {
	switch path {
	case PrefillStreaming, PrefillStreamingWS, PrefillBatchedGemv:
		return NumericalExact
	default:
		return NumericalFast
	}
}

// decodeCandidates returns the decode matvec routes a dtype supports.
func decodeCandidates(device string, dtype tensor.DType, shape RouteShape) []RouteCandidate {
	traits := traitOf(dtype)
	if !traits.HIPDense {
		return nil
	}
	path := SelectDecodeGemvPath(dtype, shape.K, shape.N, false)
	out := []RouteCandidate{{
		Class: OpClassDecodeMatvec, Device: device, Numerical: NumericalFast,
		Decode: path,
	}}
	if traits.Int8Matvec {
		out = append(out, RouteCandidate{
			Class: OpClassDecodeMatvec, Device: device, Numerical: NumericalFast,
			Decode: DecodeGemvInt8, FallbackOf: path.String(),
		})
	}
	out = append(out, RouteCandidate{
		Class: OpClassDecodeMatvec, Device: "portable", Numerical: NumericalExact,
		Portable: true, Decode: DecodeGemvPerRow,
	})
	return out
}

// lmHeadCandidates returns the streaming LM head route and its batched fallback.
func lmHeadCandidates(device string, dtype tensor.DType, shape RouteShape) []RouteCandidate {
	traits := traitOf(dtype)
	if !traits.HIPDense {
		return nil
	}
	path := PrefillBatchedGemv
	if SelectLMHeadPath(dtype, shape.Rows, shape.K, shape.N) {
		path = PrefillStreaming
	} else if SelectLMHeadWSPath(dtype, shape.Rows, shape.K, shape.N) {
		path = PrefillStreamingWS
	}
	return []RouteCandidate{
		{Class: OpClassLMHead, Device: device, Numerical: NumericalExact, Path: path},
		{Class: OpClassLMHead, Device: "portable", Numerical: NumericalExact, Portable: true, Path: PrefillBatchedGemv},
	}
}

// moeCandidates returns the routed-expert routes a dtype supports for a shape.
func moeCandidates(device string, dtype tensor.DType, shape RouteShape, experts, used int64) []RouteCandidate {
	traits := traitOf(dtype)
	if !traits.HIPMoE {
		return nil
	}
	var out []RouteCandidate
	// A candidate is listed when the dtype capability and the route alignment
	// admit it; the measured selector still owns the default ordering.
	if device == "gfx1151" && traits.F16Expert && shape.Rows >= MoEF16MinRows &&
		shape.K%traits.MoEF16KAlign == 0 && shape.N%traits.MoEF16NAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillF16,
		})
	}
	if traits.MoEInt8Digits && shape.K%traits.MoEMMQKAlign == 0 && shape.N%traits.MoEMMQNAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillMMQ,
		})
	}
	if traits.MoEDP4A && shape.K%traits.MoEDP4AKAlign == 0 && shape.N%traits.MoEDP4ANAlign == 0 {
		out = append(out, RouteCandidate{
			Class: OpClassMoEExperts, Device: device, Numerical: NumericalFast,
			MoE: MoEPrefillQ8,
		})
	}
	out = append(out, RouteCandidate{
		Class: OpClassMoEExperts, Device: "portable", Numerical: NumericalExact,
		Portable: true, MoE: MoEPrefillF32Grouped,
	})
	return out
}

// RouteCandidates returns every candidate route for an operator class, device,
// dtype, and shape. The table-driven coverage test calls it for every
// supported (dtype, class) pair.
func RouteCandidates(class RouteOpClass, device string, dtype tensor.DType, shape RouteShape, experts, used int64) []RouteCandidate {
	switch class {
	case OpClassDensePrefill, OpClassMoEShared:
		candidates := densePrefillCandidates(device, dtype, shape, device != "portable")
		for i := range candidates {
			candidates[i].Class = class
		}
		return candidates
	case OpClassDecodeMatvec:
		return decodeCandidates(device, dtype, shape)
	case OpClassLMHead:
		return lmHeadCandidates(device, dtype, shape)
	case OpClassMoEExperts:
		return moeCandidates(device, dtype, shape, experts, used)
	default:
		return nil
	}
}
