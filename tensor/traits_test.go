package tensor

import "testing"

func TestQuantTraitsMatchBlockLayouts(t *testing.T) {
	for _, traits := range AllQuantTraits() {
		block, err := traits.DType.BlockLayout()
		if err != nil {
			t.Fatalf("%s: BlockLayout failed for a described dtype: %v", traits.DType, err)
		}
		if block != traits.Block {
			t.Fatalf("%s: BlockLayout = %+v, traits = %+v", traits.DType, block, traits.Block)
		}
		if traits.Block.Elements <= 0 || traits.Block.Bytes <= 0 {
			t.Fatalf("%s: invalid block %+v", traits.DType, traits.Block)
		}
	}
	// A dtype that is not described has no block layout.
	if _, err := DType(250).BlockLayout(); err == nil {
		t.Fatal("unknown dtype accepted by BlockLayout")
	}
}

func TestQuantTraitsCapabilityContracts(t *testing.T) {
	for _, traits := range AllQuantTraits() {
		if traits.CPUSupported && traits.Decode == DecodeUnsupported {
			t.Errorf("%s: CPU decoder without a decode kind", traits.DType)
		}
		if traits.HIPDense {
			if traits.Decode == DecodeUnsupported {
				t.Errorf("%s: dense HIP kernel without a decode kind", traits.DType)
			}
			if traits.DenseKAlign <= 0 || traits.StreamKAlign <= 0 ||
				traits.LMHeadMinOutputs <= 0 {
				t.Errorf("%s: dense HIP route is missing an alignment or floor: %+v",
					traits.DType, traits)
			}
		}
		if traits.HIPMoE && traits.MoEKAlign <= 0 {
			t.Errorf("%s: MoE HIP route is missing K alignment", traits.DType)
		}
		if traits.Int8Digits && (traits.HIPDense || traits.HIPMoE) == false {
			t.Errorf("%s: int8 digit capability without a HIP consumer", traits.DType)
		}
		if traits.MoEInt8Digits && (traits.MoEMMQKAlign <= 0 || traits.MoEMMQNAlign <= 0) {
			t.Errorf("%s: MoE int8 digits without MMQ alignment", traits.DType)
		}
		if traits.MoEDP4A && (traits.MoEDP4AKAlign <= 0 || traits.MoEDP4ANAlign <= 0) {
			t.Errorf("%s: MoE dp4a without alignment", traits.DType)
		}
		if traits.F16Dense && (traits.F16DenseKAlign <= 0 || traits.F16DenseNAlign <= 0 ||
			traits.F16DenseMinRows <= 0) {
			t.Errorf("%s: wide F16 dense capability without shape constraints", traits.DType)
		}
		if traits.F16Expert && (traits.MoEF16KAlign <= 0 || traits.MoEF16NAlign <= 0 ||
			traits.MoEF16MinRows <= 0) {
			t.Errorf("%s: F16 expert capability without shape constraints", traits.DType)
		}
		if traits.Decode == DecodeIQ4 || traits.Decode == DecodeIQCodebook {
			if traits.Codebook == "" {
				t.Errorf("%s: IQ decode kind without a codebook name", traits.DType)
			}
		}
	}
}

func TestQuantTraitsExecutionSets(t *testing.T) {
	dense := map[DType]bool{}
	moeOnly := map[DType]bool{}
	for _, traits := range AllQuantTraits() {
		if traits.HIPDense {
			dense[traits.DType] = true
		}
		if traits.HIPMoE && !traits.HIPDense {
			moeOnly[traits.DType] = true
		}
	}
	wantDense := map[DType]bool{
		F32: true, F16: true, BF16: true, Q4_0: true, Q5_0: true, Q8_0: true,
		Q4_K: true, Q5_K: true, Q6_K: true, IQ4NL: true, IQ4XS: true,
	}
	for dtype := range wantDense {
		if !dense[dtype] {
			t.Errorf("%s: dense HIP capability missing", dtype)
		}
	}
	for dtype := range dense {
		if !wantDense[dtype] {
			t.Errorf("%s: unexpected dense HIP capability", dtype)
		}
	}
	wantMoEOnly := map[DType]bool{
		IQ2XXS: true, IQ2XS: true, IQ2S: true, IQ3S: true, IQ3XXS: true,
		IQ1M: true, Q2_0: true,
	}
	for dtype := range wantMoEOnly {
		if !moeOnly[dtype] {
			t.Errorf("%s: MoE-only HIP capability missing", dtype)
		}
	}
	for dtype := range moeOnly {
		if !wantMoEOnly[dtype] {
			t.Errorf("%s: unexpected MoE-only capability", dtype)
		}
	}
}
