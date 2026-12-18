//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestHCWriteNormQuantPlan pins the ABI 39 fused HC_WRITE_NORM_QUANT_Q8 plan
// marshalling: dimensions, inject dtype, stage selector, nine buffer slots,
// and offsets, plus client-side dimension and dtype rejection.
func TestHCWriteNormQuantPlan(t *testing.T) {
	dev := openTestDevice(t)
	const hidden, streams, rows = int64(128), int64(4), int64(1)
	width := hidden * streams
	rowBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	residual := testBuffer(t, dev, int(rows*width*4)+16)
	subOut := testBuffer(t, dev, int(rows*hidden*4))
	inject := testBuffer(t, dev, int(rows*streams*4))
	normWeight := testBuffer(t, dev, int(streams*hidden*4))
	injectW := testBuffer(t, dev, int(4*rowBytes))
	injectOut := testBuffer(t, dev, int(rows*streams*4)+16)
	scales := testBuffer(t, dev, int(rows*streams*4))
	qs := testBuffer(t, dev, int(rows*width))
	ds := testBuffer(t, dev, int(rows*(width/32)*8))

	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()
	offsets := [9]uint64{16, 0, 0, 0, 0, 16, 0, 0, 0}
	if err := plan.AddHCWriteNormQuantQ8Mode(residual, subOut, inject, normWeight, injectW,
		injectOut, scales, qs, ds, offsets, hidden, streams, rows, 1e-6, tensor.Q8_0, false); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddHCWriteNormQuantQ8Mode(residual, subOut, inject, normWeight, injectW,
		injectOut, scales, qs, ds, offsets, hidden, 2, rows, 1e-6, tensor.Q8_0, true); err == nil {
		t.Fatal("fused HC write/norm/quant accepted a non-four-stream shape")
	}
	if err := plan.AddHCWriteNormQuantQ8Mode(residual, subOut, inject, normWeight, injectW,
		injectOut, scales, qs, ds, offsets, hidden, streams, rows, 1e-6, tensor.F16, true); err == nil {
		t.Fatal("fused HC write/norm/quant accepted an unsupported inject dtype")
	}
	ops := plan.Ops()
	if len(ops) != 1 {
		t.Fatalf("plan holds %d operations, want 1", len(ops))
	}
	op := ops[0]
	if op.Code != OpHCWriteNormQuantQ8 || op.N[0] != hidden || op.N[1] != streams ||
		op.N[2] != rows || op.U[0] != uint32(tensor.Q8_0) || op.U[1] != 1 {
		t.Fatalf("unexpected fused HC write/norm/quant op: %+v", op)
	}
	for i, want := range offsets {
		if op.Slots[i] == 0 || op.Offsets[i] != want {
			t.Fatalf("fused HC write/norm/quant slot %d = %+v, want offset %d", i, op.Slots, want)
		}
	}
}
