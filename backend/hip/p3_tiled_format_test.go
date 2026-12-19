//go:build hip && linux

package hip

import (
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestP3TiledFormatPlan pins the ABI 42 plan helpers: tiled Q8 quantizers,
// the legacy and SILU_F16 tiled consumers, the tiled HC/MoE producers, and the
// F16 low-rank up/read-mix input. Each case checks the recorded fields, flags,
// slots, offsets, and client-side rejections.
func TestP3TiledFormatPlan(t *testing.T) {
	dev := openTestDevice(t)
	const rows, width, streams, rank, hidden = int64(64), int64(512), int64(4), int64(128), int64(128)
	tiledBytes, err := Q8TiledLayoutBytes(rows, width)
	mustHIP(t, err)
	rowBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	injectBytes, err := tensor.Q8_0.RowBytes(width)
	mustHIP(t, err)
	upBytes, err := tensor.Q8_0.RowBytes(rank)
	mustHIP(t, err)
	plan, err := dev.NewPlan()
	mustHIP(t, err)
	defer plan.Close()

	x := testBuffer(t, dev, int(rows*width*4))
	shortX := testBuffer(t, dev, int(rows*width*4-4))
	qs := testBuffer(t, dev, int(tiledBytes))
	shortTiled := testBuffer(t, dev, int(tiledBytes-1))
	ds := testBuffer(t, dev, int(rows*(width/32)*8))
	shortDS := testBuffer(t, dev, int(rows*(width/32)*8-8))
	if err := plan.AddQuantizeQ8TiledAt(x, 0, qs, ds, width, rows); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[0]; op.Code != OpQuantQ8_1 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.N[0] != width || op.N[1] != rows || op.Slots[0] != x.ID() ||
		op.Slots[1] != qs.ID() || op.Slots[2] != ds.ID() {
		t.Fatalf("unexpected tiled quantize op: %+v", op)
	}
	for name, fn := range map[string]func() error{
		"unaligned width": func() error { return plan.AddQuantizeQ8TiledAt(x, 0, qs, ds, 192, rows) },
		"misaligned source": func() error {
			return plan.AddQuantizeQ8TiledAt(x, 1, qs, ds, width, rows)
		},
		"short source": func() error { return plan.AddQuantizeQ8TiledAt(shortX, 0, qs, ds, width, rows) },
		"short tiled":  func() error { return plan.AddQuantizeQ8TiledAt(x, 0, shortTiled, ds, width, rows) },
		"short scales": func() error { return plan.AddQuantizeQ8TiledAt(x, 0, qs, shortDS, width, rows) },
	} {
		t.Run("quant "+name, func(t *testing.T) {
			if err := fn(); err == nil {
				t.Fatalf("AddQuantizeQ8TiledAt accepted %s", name)
			}
		})
	}

	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, qs, ds, 0, width, rows); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[1]; op.Code != OpSiluMulQuantQ8_1 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.N[0] != width || op.N[1] != rows || op.Slots[2] != qs.ID() || op.Slots[3] != ds.ID() {
		t.Fatalf("unexpected tiled SwiGLU quant op: %+v", op)
	}
	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, shortTiled, ds, 0, width, rows); err == nil {
		t.Fatal("AddSiluMulQuantQ8TiledAt accepted a short tiled output")
	}
	if err := plan.AddSiluMulQuantQ8TiledAt(x, 0, x, 0, qs, ds, 8, width, rows); err == nil {
		t.Fatal("AddSiluMulQuantQ8TiledAt accepted a misaligned tiled offset")
	}

	w := testBuffer(t, dev, int(uint64(rowBytes)*uint64(hidden)))
	out := testBuffer(t, dev, int(rows*hidden*4))
	tiledBig, err := Q8TiledLayoutBytes(128, width)
	mustHIP(t, err)
	qsBig := testBuffer(t, dev, int(tiledBig))
	outF16 := testBuffer(t, dev, int(128*hidden*2+16))
	if err := plan.AddGemmMmqTiledLegacyAt(w, 0, qs, 0, out, 0, width, hidden, rows, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[2]; op.Code != OpGemm || op.Flags&GemmFlagMMQTiledAct == 0 ||
		op.Flags&GemmFlagMMQTiledLegacy == 0 {
		t.Fatalf("unexpected legacy tiled MMQ op: %+v", op)
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 0, width, hidden, 128, 0.25); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[3]; op.Code != OpGemm || op.Flags&GemmFlagMMQTiledAct == 0 ||
		op.Flags&GemmFlagMMQSiluF16 == 0 {
		t.Fatalf("unexpected HC SILU_F16 op: %+v", op)
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 0, width, hidden, 95, 0.25); err == nil {
		t.Fatal("AddGemmMmqHcSiluF16At accepted fewer than 96 rows")
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 16, width, hidden, 128, 0.25); err != nil {
		t.Fatal(err)
	}
	if err := plan.AddGemmMmqHcSiluF16At(w, 0, qsBig, 0, outF16, 1, width, hidden, 128, 0.25); err == nil {
		t.Fatal("AddGemmMmqHcSiluF16At accepted a misaligned output")
	}

	inject := testBuffer(t, dev, int(uint64(injectBytes)*4))
	residual := testBuffer(t, dev, int(rows*width*4))
	normW := testBuffer(t, dev, int(rows*width*4))
	injectOut := testBuffer(t, dev, int(rows*streams*4))
	scales := testBuffer(t, dev, int(rows*streams*4))
	if err := plan.AddHCNormQuantQ8TiledAt(residual, w, inject, injectOut, scales, qs, ds,
		[7]uint64{}, hidden, streams, rows, 1e-6, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[5]; op.Code != OpHCNormQuantQ8 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.Slots[5] != qs.ID() {
		t.Fatalf("unexpected tiled HC norm/quant op: %+v", op)
	}
	if err := plan.AddHCNormQuantQ8TiledAt(residual, w, inject, injectOut, scales, shortTiled, ds,
		[7]uint64{}, hidden, streams, rows, 1e-6, tensor.Q8_0); err == nil {
		t.Fatal("AddHCNormQuantQ8TiledAt accepted a short tiled buffer")
	}
	subOut := testBuffer(t, dev, int(rows*hidden*4))
	if err := plan.AddHCWriteNormQuantQ8TiledMode(residual, subOut, injectOut, normW, inject,
		injectOut, scales, qs, ds, [9]uint64{}, hidden, streams, rows, 1e-6, tensor.Q8_0, true); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[6]; op.Code != OpHCWriteNormQuantQ8 || op.Flags&QuantFlagQ8TiledOut == 0 ||
		op.Slots[7] != qs.ID() {
		t.Fatalf("unexpected tiled HC write/norm/quant op: %+v", op)
	}
	up := testBuffer(t, dev, int(uint64(upBytes)*uint64(streams*hidden)))
	residualHi := testBuffer(t, dev, int(rows*width*4))
	upOut := testBuffer(t, dev, int(rows*hidden*4))
	xF16 := testBuffer(t, dev, int(rows*rank*2))
	xF16Short := testBuffer(t, dev, int(rows*rank*2-1))
	if err := plan.AddHCUpReadMixQ8F16At(upOut, xF16, up, residualHi, scales, normW,
		[6]uint64{}, rank, hidden, streams, rows, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if op := plan.Ops()[7]; op.Code != OpHCUpReadMixQ8 || op.Flags&HCFlagInputF16 == 0 ||
		op.Slots[1] != xF16.ID() {
		t.Fatalf("unexpected F16-input HC up/mix op: %+v", op)
	}
	if err := plan.AddHCUpReadMixQ8F16At(upOut, xF16Short, up, residualHi, scales, normW,
		[6]uint64{}, rank, hidden, streams, rows, tensor.Q8_0); err == nil {
		t.Fatal("AddHCUpReadMixQ8F16At accepted a short F16 input")
	}
}
