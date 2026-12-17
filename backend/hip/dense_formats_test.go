//go:build hip && linux

package hip

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func mustHIP(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func testBuffer(t *testing.T, dev *Device, size int) *Buffer {
	t.Helper()
	b, err := dev.Alloc(uint64(size))
	mustHIP(t, err)
	t.Cleanup(func() { mustHIP(t, b.Close()) })
	return b
}

// packedTestRows uses nonuniform codes and exact binary scales so the CPU
// decoder can serve as a reference without adding FP16 rounding error.
func packedTestRows(t *testing.T, dtype tensor.DType, width, rows, salt int) ([]byte, []float32) {
	t.Helper()
	stride, err := dtype.RowBytes(int64(width))
	mustHIP(t, err)
	layout, _ := dtype.BlockLayout()
	packed := make([]byte, int(stride)*rows)
	decoded := make([]float32, width*rows)
	for r := range rows {
		row := packed[r*int(stride):][:stride]
		for b := 0; b < len(row); b += int(layout.Bytes) {
			block := row[b:][:layout.Bytes]
			if dtype == tensor.BF16 {
				value := float32((r*13+b*3+salt)%19-9) / 256
				binary.LittleEndian.PutUint16(block, uint16(math.Float32bits(value)>>16))
				continue
			}
			scale := uint16(0x1000)
			if dtype == tensor.IQ4XS {
				scale = 0x0800
			}
			binary.LittleEndian.PutUint16(block, scale)
			for i := 2; i < len(block); i++ {
				block[i] = byte(73*i + 31*(i/7) + 19*r + 11*b + salt)
			}
		}
		mustHIP(t, tensor.DequantizeRow(decoded[r*width:][:width], dtype, row))
	}
	return packed, decoded
}

func checkHIPFloats(t *testing.T, dev *Device, out *Buffer, want []float32, tolerance float64) {
	t.Helper()
	got := make([]float32, len(want))
	mustHIP(t, dev.DownloadFloats(got, out))
	for i, value := range got {
		if delta := math.Abs(float64(value - want[i])); !(delta <= tolerance) {
			t.Fatalf("element %d: got %g, want %g, delta %g exceeds %g", i, value, want[i], delta, tolerance)
		}
	}
}

func poisonHIP(t *testing.T, dev *Device, out *Buffer, size int) {
	t.Helper()
	poison := make([]float32, size)
	for i := range poison {
		poison[i] = float32(math.NaN())
	}
	mustHIP(t, dev.UploadFloats(out, poison))
}

func TestDenseFormats(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	for _, tc := range []struct {
		dtype tensor.DType
		width int
	}{
		{tensor.BF16, 320}, {tensor.BF16, 640}, {tensor.BF16, 2560},
		{tensor.IQ4NL, 640}, {tensor.IQ4XS, 2560},
	} {
		t.Run(fmt.Sprintf("%s/%d", tc.dtype, tc.width), func(t *testing.T) {
			const outputs, rows = 19, 3
			packed, decoded := packedTestRows(t, tc.dtype, tc.width, outputs, 0)
			activations := make([]float32, rows*tc.width)
			for i := range activations {
				activations[i] = float32((i*7+i/19)%23-11) / 128
			}
			ref := make([]float32, rows*outputs)
			for r := range rows {
				for n := range outputs {
					var sum float64
					for k := range tc.width {
						a := float64(activations[r*tc.width+k])
						weight := decoded[n*tc.width+k]
						sum += a * float64(weight)
					}
					ref[r*outputs+n] = float32(sum)
				}
			}
			w := testBuffer(t, dev, len(packed))
			x := testBuffer(t, dev, len(activations)*4)
			out := testBuffer(t, dev, rows*tc.width*4)
			aux := testBuffer(t, dev, len(ref)*4)
			tokens := testBuffer(t, dev, rows*4)
			mustHIP(t, dev.Upload(w, packed))
			mustHIP(t, dev.UploadFloats(x, activations))
			mustHIP(t, dev.UploadInt32(tokens, []int32{7, 2, 18}))
			k, n := int64(tc.width), int64(outputs)
			rowBytes := int64(len(packed) / outputs)
			run := func(t *testing.T, add func(*Plan) error, token int32, want []float32, tol float64) {
				t.Helper()
				plan, err := dev.NewPlan()
				mustHIP(t, err)
				defer plan.Close()
				poisonHIP(t, dev, out, len(want))
				mustHIP(t, add(plan))
				mustHIP(t, plan.Execute(stream, token, 0, true, nil))
				mustHIP(t, stream.Synchronize())
				checkHIPFloats(t, dev, out, want, tol)
			}
			t.Run("gemv", func(t *testing.T) {
				run(t, func(p *Plan) error { return p.AddGemv(w, x, out, k, n, tc.dtype) }, 0, ref[:outputs], 1e-5)
			})
			t.Run("gemv_batch", func(t *testing.T) {
				run(t, func(p *Plan) error { return p.AddGemvBatch(w, x, out, k, n, rows, tc.dtype) }, 0, ref, 1e-5)
			})
			t.Run("lm_head", func(t *testing.T) {
				run(t, func(p *Plan) error {
					return p.AddLMHeadAt(w, 0, x, 0, out, 0, k, n, rows, tc.dtype)
				}, 0, ref, 1e-5)
			})
			t.Run("wmma", func(t *testing.T) {
				var peak float32
				for _, v := range ref {
					peak = max(peak, v, -v)
				}
				// WMMA rounds operands to FP16. Bound the maximum error
				// relative to the FP32 reference's peak, with an absolute floor.
				tolerance := max(1e-5, 2e-3*float64(peak))
				run(t, func(p *Plan) error {
					return p.AddGemmPathAt(w, 0, x, 0, out, 0, k, n, rows, tc.dtype, GemmWMMA)
				}, 0, ref, tolerance)
			})
			t.Run("residual", func(t *testing.T) {
				run(t, func(p *Plan) error {
					mustHIP(t, dev.UploadFloats(aux, make([]float32, len(ref))))
					return p.AddGemvResidualAt(w, 0, x, 0, out, 0, aux, 0, k, n, 1, tc.dtype)
				}, 0, ref[:outputs], 1e-4)
			})
			t.Run("pair", func(t *testing.T) {
				packedB, decodedB := packedTestRows(t, tc.dtype, tc.width, outputs, 17)
				weightB := testBuffer(t, dev, len(packedB))
				mustHIP(t, dev.Upload(weightB, packedB))
				refB := make([]float32, outputs)
				for i := range outputs {
					refB[i] = hostDot(activations[:tc.width], decodedB[i*tc.width:][:tc.width])
				}
				poisonHIP(t, dev, aux, outputs)
				run(t, func(p *Plan) error {
					return p.AddGemvPairAt(w, 0, weightB, 0, x, 0, out, 0, aux, 0, k, n, n, tc.dtype, tc.dtype, 0)
				}, 0, ref[:outputs], 1e-4)
				checkHIPFloats(t, dev, aux, refB, 1e-4)
			})
			t.Run("pair_rows", func(t *testing.T) {
				// The multi-row pair must be bitwise equal to the separate
				// multi-row streaming matvecs, both with and without the fused
				// SwiGLU epilogue.
				packedB, _ := packedTestRows(t, tc.dtype, tc.width, outputs, 17)
				weightB := testBuffer(t, dev, len(packedB))
				mustHIP(t, dev.Upload(weightB, packedB))
				refA := make([]float32, len(ref))
				refB := make([]float32, len(ref))
				refSwiglu := make([]float32, len(ref))
				gotA := testBuffer(t, dev, len(ref)*4)
				gotB := testBuffer(t, dev, len(ref)*4)
				gotSwiglu := testBuffer(t, dev, len(ref)*4)
				separatePlan, err := dev.NewPlan()
				mustHIP(t, err)
				mustHIP(t, separatePlan.AddLMHeadAt(w, 0, x, 0, gotA, 0, k, n, rows, tc.dtype))
				mustHIP(t, separatePlan.AddLMHeadAt(weightB, 0, x, 0, gotB, 0, k, n, rows, tc.dtype))
				mustHIP(t, separatePlan.AddSiluMul(gotA, gotB, gotSwiglu, int64(len(ref))))
				mustHIP(t, separatePlan.Execute(stream, 0, 0, true, nil))
				mustHIP(t, stream.Synchronize())
				mustHIP(t, separatePlan.Close())
				mustHIP(t, dev.DownloadFloats(refA, gotA))
				mustHIP(t, dev.DownloadFloats(refB, gotB))
				mustHIP(t, dev.DownloadFloats(refSwiglu, gotSwiglu))

				runPair := func(t *testing.T, add func(*Plan) error) {
					t.Helper()
					plan, err := dev.NewPlan()
					mustHIP(t, err)
					defer plan.Close()
					mustHIP(t, add(plan))
					mustHIP(t, plan.Execute(stream, 0, 0, true, nil))
					mustHIP(t, stream.Synchronize())
				}
				poisonHIP(t, dev, gotA, len(ref))
				poisonHIP(t, dev, gotB, len(ref))
				runPair(t, func(p *Plan) error {
					return p.AddGemvPairRowsAt(w, 0, weightB, 0, x, 0, gotA, 0, gotB, 0, k, n, n, rows, tc.dtype, tc.dtype, PairWriteBoth)
				})
				checkHIPFloats(t, dev, gotA, refA, 0)
				checkHIPFloats(t, dev, gotB, refB, 0)
				poisonHIP(t, dev, gotSwiglu, len(ref))
				runPair(t, func(p *Plan) error {
					return p.AddGemvPairRowsAt(w, 0, weightB, 0, x, 0, gotSwiglu, 0, nil, 0, k, n, n, rows, tc.dtype, tc.dtype, PairSwiglu)
				})
				checkHIPFloats(t, dev, gotSwiglu, refSwiglu, 0)
			})
			t.Run("embedding", func(t *testing.T) {
				run(t, func(p *Plan) error { return p.AddEmbedding(w, out, k, rowBytes, tc.dtype) },
					7, decoded[7*tc.width:][:tc.width], 1e-5)
			})
			t.Run("embedding_graph", func(t *testing.T) {
				dynamic := testBuffer(t, dev, 8)
				p, err := dev.NewPlan()
				mustHIP(t, err)
				defer p.Close()
				mustHIP(t, p.AddEmbedding(w, out, k, rowBytes, tc.dtype))
				g, err := p.CaptureGraph(stream, dynamic, true)
				mustHIP(t, err)
				defer g.Close()
				for _, token := range []int32{17, 5} {
					mustHIP(t, dev.SetDynamic(stream, dynamic, token, 0))
					mustHIP(t, g.Replay(stream, nil))
					mustHIP(t, stream.Synchronize())
					checkHIPFloats(t, dev, out, decoded[int(token)*tc.width:][:tc.width], 1e-5)
				}
			})
			t.Run("embedding_batch", func(t *testing.T) {
				var want []float32
				for _, token := range []int{7, 2, 18} {
					want = append(want, decoded[token*tc.width:][:tc.width]...)
				}
				run(t, func(p *Plan) error {
					return p.AddEmbeddingBatchAt(w, out, tokens, 0, rows, k, rowBytes, outputs, tc.dtype)
				}, 0, want, 1e-5)
			})
		})
	}
}
