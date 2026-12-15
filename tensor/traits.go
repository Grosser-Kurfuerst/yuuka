package tensor

// DecodeKind names the packed-block decode family of a quantization. Routes
// use it to select a decoder without hard-coding dtype switches in planners or
// the HIP bridge.
type DecodeKind uint8

const (
	// DecodeUnsupported is a dtype without an execution kernel.
	DecodeUnsupported DecodeKind = iota
	// DecodeDense is an unpacked 16- or 32-bit element layout.
	DecodeDense
	// DecodeQ4 is a 32-value symmetric 4-bit block.
	DecodeQ4
	// DecodeQ5 is a 32-value 5-bit block with a minimum.
	DecodeQ5
	// DecodeQ8 is a 32-value symmetric 8-bit block.
	DecodeQ8
	// DecodeKQuant is a 256-value super-block with six-bit sub-scales.
	DecodeKQuant
	// DecodeQ2 is the 64-value two-bit block used only by MoE experts.
	DecodeQ2
	// DecodeIQ4 is an IQ4 lookup-table codebook (IQ4_NL or IQ4_XS).
	DecodeIQ4
	// DecodeIQCodebook is an IQ2/IQ3/IQ1 codebook block.
	DecodeIQCodebook
)

// QuantTraits is the single quantization descriptor consumed by the Go
// planners, the route policy, and the native bridge validation tables. Fields
// describe the packed block layout, the decode family, the route capabilities
// and every route's alignment or size floor.
type QuantTraits struct {
	DType DType
	// Block is the GGML packed storage block of one row.
	Block Block
	// Decode is the block decode family.
	Decode DecodeKind
	// Codebook names the lookup-table codebook when Decode is an IQ family.
	Codebook string
	// CPUSupported reports a CPU reference decoder.
	CPUSupported bool
	// HIPDense reports a HIP dense matvec/GEMM/TABLE kernel.
	HIPDense bool
	// HIPMoE reports a HIP grouped or selected expert kernel.
	HIPMoE bool
	// Int8Matvec reports the int8 decode matvec form.
	Int8Matvec bool
	// Int8Digits reports the dense int8 MMQ digit form.
	Int8Digits bool
	// MoEInt8Digits reports the grouped int8 WMMA expert digit form.
	MoEInt8Digits bool
	// MoEDP4A reports the grouped Q8_1 dp4a expert form.
	MoEDP4A bool
	// F16Dense reports the wide F16 dense WMMA decode form.
	F16Dense bool
	// F16Expert reports the grouped F16 WMMA expert decode form.
	F16Expert bool

	// DenseKAlign is the generic dense matvec/GEMM input alignment.
	DenseKAlign int64
	// StreamKAlign is the LM-head and streaming decode input alignment.
	StreamKAlign int64
	// MMQKAlign is the dense int8 MMQ input alignment; zero when unsupported.
	MMQKAlign int64
	// MMQNAlign is the dense int8 MMQ output alignment.
	MMQNAlign int64
	// F16DenseKAlign is the wide F16 dense input alignment.
	F16DenseKAlign int64
	// F16DenseNAlign is the wide F16 dense output alignment.
	F16DenseNAlign int64
	// F16DenseMinRows is the wide F16 dense row floor.
	F16DenseMinRows int64
	// F16DenseMaxRows is the wide F16 dense row ceiling; zero means unbounded.
	F16DenseMaxRows int64
	// LMHeadMinOutputs is the measured streaming LM-head output floor.
	LMHeadMinOutputs int64

	// MoEKAlign is the generic grouped/selected expert input alignment.
	MoEKAlign int64
	// MoEMMQKAlign is the int8 WMMA expert input alignment.
	MoEMMQKAlign int64
	// MoEMMQNAlign is the int8 WMMA expert output alignment.
	MoEMMQNAlign int64
	// MoEF16KAlign is the F16 WMMA expert input alignment.
	MoEF16KAlign int64
	// MoEF16NAlign is the F16 WMMA expert output alignment.
	MoEF16NAlign int64
	// MoEF16MinRows is the F16 WMMA expert row floor.
	MoEF16MinRows int64
	// MoEDP4AKAlign is the Q8_1 dp4a expert input alignment.
	MoEDP4AKAlign int64
	// MoEDP4ANAlign is the Q8_1 dp4a expert output alignment.
	MoEDP4ANAlign int64
}

// quantTraitsTable is the authoritative descriptor table. The native bridge
// mirrors the same rows in backend/hip/bridge/quant_traits.def; the Go test
// TestQuantTraitsMatchNative checks the two stay in sync.
var quantTraitsTable = map[DType]QuantTraits{
	F32: {
		DType: F32, Block: Block{1, 4}, Decode: DecodeDense,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		F16Dense:    true,
		DenseKAlign: 1, StreamKAlign: 256,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        1,
	},
	F16: {
		DType: F16, Block: Block{1, 2}, Decode: DecodeDense,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		F16Dense:    true,
		DenseKAlign: 1, StreamKAlign: 256,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        1,
	},
	BF16: {
		DType: BF16, Block: Block{1, 2}, Decode: DecodeDense,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		F16Dense:    true,
		DenseKAlign: 1, StreamKAlign: 32,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        1,
	},
	Q4_0: {
		DType: Q4_0, Block: Block{32, 18}, Decode: DecodeQ4,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		DenseKAlign: 32, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 32,
	},
	Q4_1: {
		DType: Q4_1, Block: Block{32, 20}, Decode: DecodeQ4,
		DenseKAlign: 32, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 32,
	},
	Q5_0: {
		DType: Q5_0, Block: Block{32, 22}, Decode: DecodeQ5,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		DenseKAlign: 32, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 32,
	},
	Q5_1: {
		DType: Q5_1, Block: Block{32, 24}, Decode: DecodeQ5,
		DenseKAlign: 32, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 32,
	},
	Q8_0: {
		DType: Q8_0, Block: Block{32, 34}, Decode: DecodeQ8,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		Int8Matvec: true, Int8Digits: true,
		MoEDP4A: false, F16Dense: true, F16Expert: true,
		DenseKAlign: 32, StreamKAlign: 256, MMQKAlign: 128, MMQNAlign: 128,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        32, MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	Q8_1: {
		DType: Q8_1, Block: Block{32, 40}, Decode: DecodeQ8,
		DenseKAlign: 32, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 32,
	},
	Q2_K: {
		DType: Q2_K, Block: Block{256, 84}, Decode: DecodeKQuant,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 512,
		MoEKAlign: 256,
	},
	Q3_K: {
		DType: Q3_K, Block: Block{256, 110}, Decode: DecodeKQuant,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 512,
		MoEKAlign: 256,
	},
	Q4_K: {
		DType: Q4_K, Block: Block{256, 144}, Decode: DecodeKQuant,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		Int8Matvec: true, Int8Digits: true, MoEInt8Digits: true,
		F16Dense: true, F16Expert: true,
		DenseKAlign: 256, StreamKAlign: 256, MMQKAlign: 256, MMQNAlign: 1,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 512,
		MoEKAlign:        256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	Q5_K: {
		DType: Q5_K, Block: Block{256, 176}, Decode: DecodeKQuant,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		Int8Matvec: true, Int8Digits: true, MoEInt8Digits: true,
		F16Dense: true, F16Expert: true,
		DenseKAlign: 256, StreamKAlign: 256, MMQKAlign: 256, MMQNAlign: 1,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 512,
		MoEKAlign:        256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	Q6_K: {
		DType: Q6_K, Block: Block{256, 210}, Decode: DecodeKQuant,
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		Int8Matvec: true, Int8Digits: true, MoEInt8Digits: true,
		F16Dense: true, F16Expert: true,
		DenseKAlign: 256, StreamKAlign: 256, MMQKAlign: 256, MMQNAlign: 1,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 512,
		MoEKAlign:        256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	Q8_K: {
		DType: Q8_K, Block: Block{256, 292}, Decode: DecodeKQuant,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 512,
		MoEKAlign: 256,
	},
	IQ2XXS: {
		DType: IQ2XXS, Block: Block{256, 66}, Decode: DecodeIQCodebook, Codebook: "iq2xxs",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true, MoEDP4A: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
		MoEDP4AKAlign: 256, MoEDP4ANAlign: 256,
	},
	IQ2XS: {
		DType: IQ2XS, Block: Block{256, 74}, Decode: DecodeIQCodebook, Codebook: "iq2xs",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true, MoEDP4A: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
		MoEDP4AKAlign: 256, MoEDP4ANAlign: 256,
	},
	IQ3XXS: {
		DType: IQ3XXS, Block: Block{256, 98}, Decode: DecodeIQCodebook, Codebook: "iq3xxs",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	IQ1S: {
		DType: IQ1S, Block: Block{256, 50}, Decode: DecodeIQCodebook, Codebook: "iq1s",
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256,
	},
	IQ4NL: {
		DType: IQ4NL, Block: Block{32, 18}, Decode: DecodeIQ4, Codebook: "iq4nl",
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		F16Expert:  true,
		Int8Digits: true, MoEInt8Digits: true,
		DenseKAlign: 32, StreamKAlign: 32, MMQKAlign: 128, MMQNAlign: 1,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        32, MoEMMQKAlign: 128, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	IQ3S: {
		DType: IQ3S, Block: Block{256, 110}, Decode: DecodeIQCodebook, Codebook: "iq3s",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true, MoEDP4A: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
		MoEDP4AKAlign: 256, MoEDP4ANAlign: 256,
	},
	IQ2S: {
		DType: IQ2S, Block: Block{256, 82}, Decode: DecodeIQCodebook, Codebook: "iq2s",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true, MoEDP4A: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
		MoEDP4AKAlign: 256, MoEDP4ANAlign: 256,
	},
	IQ4XS: {
		DType: IQ4XS, Block: Block{256, 136}, Decode: DecodeIQ4, Codebook: "iq4xs",
		CPUSupported: true, HIPDense: true, HIPMoE: true,
		Int8Digits: true, MoEInt8Digits: true, F16Dense: true, F16Expert: true,
		DenseKAlign: 256, StreamKAlign: 256, MMQKAlign: 256, MMQNAlign: 1,
		F16DenseKAlign: 64, F16DenseNAlign: 128, F16DenseMinRows: 128,
		LMHeadMinOutputs: 1024,
		MoEKAlign:        256, MoEMMQKAlign: 256, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	IQ1M: {
		DType: IQ1M, Block: Block{256, 56}, Decode: DecodeIQCodebook, Codebook: "iq1m",
		CPUSupported: true, HIPMoE: true,
		F16Expert:   true,
		DenseKAlign: 256, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign:    256,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
	Q2_0: {
		DType: Q2_0, Block: Block{64, 18}, Decode: DecodeQ2, Codebook: "q2_0",
		CPUSupported: true, HIPMoE: true, MoEInt8Digits: true,
		F16Expert:   true,
		DenseKAlign: 64, StreamKAlign: 256, LMHeadMinOutputs: 1024,
		MoEKAlign: 64, MoEMMQKAlign: 128, MoEMMQNAlign: 128,
		MoEF16KAlign: 256, MoEF16NAlign: 256, MoEF16MinRows: 128,
	},
}

// DTypeTraits returns the quantization descriptor of dtype.
func DTypeTraits(dtype DType) (QuantTraits, bool) {
	traits, ok := quantTraitsTable[dtype]
	return traits, ok
}

// AllQuantTraits returns every known descriptor in a stable order (the DType
// value ascending). It is used by coverage tests and the bridge consistency
// check.
func AllQuantTraits() []QuantTraits {
	all := make([]QuantTraits, 0, len(quantTraitsTable))
	for _, traits := range quantTraitsTable {
		all = append(all, traits)
	}
	for i := 1; i < len(all); i++ {
		for j := i; j > 0 && all[j].DType < all[j-1].DType; j-- {
			all[j], all[j-1] = all[j-1], all[j]
		}
	}
	return all
}
