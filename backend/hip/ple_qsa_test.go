//go:build hip && linux

package hip

import (
	"encoding/binary"
	"errors"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestPLEPlan(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const hidden, streams, rows = 4, 2, 1
	packed := testFloats(t, dev, []float32{1, 2, 3, 4})
	values := testBuffer(t, dev, hidden*4)
	qk := testFloats(t, dev, make([]float32, hidden*streams))
	gated := testBuffer(t, dev, hidden*streams*4)
	residual := testFloats(t, dev, make([]float32, hidden*streams))
	weights := testFloats(t, dev, make([]float32, hidden*streams*2))
	history := testFloats(t, dev, make([]float32, hidden*streams))
	inputValues := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	input := testFloats(t, dev, inputValues)
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer p.Close()
	mustHIP(t, p.AddPLEDequantAt(packed, values, 0, 0, hidden, rows, tensor.F32))
	mustHIP(t, p.AddPLEGateMulAt(qk, qk, values, gated, 0, 0, 0, 0, hidden, streams, rows))
	mustHIP(t, p.AddPLEConvAddAt(PLEConvArgs{
		Residual: residual, Gated: gated, Input: input, History: history, Weights: weights,
		Width: hidden * streams, Rows: rows, Kernel: 2, Dilation: 1, WeightDType: tensor.F32,
	}))
	mustHIP(t, p.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	checkHIPFloats(t, dev, residual, []float32{0.5, 1, 1.5, 2, 0.5, 1, 1.5, 2}, 0)
	checkHIPFloats(t, dev, history, inputValues, 0)
}

func TestQSAPlan(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()
	const dim, rows, ratio, block = 2, 2, 2, 4
	raw := testFloats(t, dev, []float32{2, 0, 4, 0})
	norm := testFloats(t, dev, []float32{1, 1})
	tail := testBuffer(t, dev, (ratio-1)*dim*4)
	table := testInts(t, dev, []int32{0})
	indexPool := testFloats(t, dev, make([]float32, block/ratio*dim))
	p, err := dev.NewPlan()
	mustHIP(t, err)
	defer p.Close()
	paging := QSAPaging{BlockSize: block, Capacity: block, Ratio: ratio, DType: tensor.F32}
	mustHIP(t, p.AddQSAIndexerWrite(QSAIndexerWriteArgs{
		RawK: raw, Norm: norm, Tail: tail, Pool: indexPool, Table: table,
		Dim: dim, RotDim: dim, Rows: rows, Epsilon: 1e-6, RoPEBase: 1e7, Paging: paging,
	}))

	// Logical capacity may be shorter than one physical page. A selector
	// configured for that span still shares the same page with attention.
	paging.Capacity = rows
	selected := testInts(t, dev, []int32{-1, -1, -1})
	scores := testBuffer(t, dev, rows*rows/ratio*4)
	mustHIP(t, p.AddQSASelect(QSASelectArgs{
		Query: testFloats(t, dev, make([]float32, rows*dim)),
		Pool:  indexPool, Table: table, Selected: selected, Scratch: scores,
		Heads: 1, Dim: dim, Budget: 1, Rows: rows, SelectedOff: 4, Paging: paging,
	}))
	out := testBuffer(t, dev, rows*dim*4)
	mustHIP(t, p.AddQSAAttention(QSAAttentionArgs{
		Query:     testFloats(t, dev, make([]float32, rows*2*dim)),
		KeyPool:   testFloats(t, dev, make([]float32, block*dim)),
		ValuePool: testFloats(t, dev, []float32{2, 4, 6, 8, -99, -99, -99, -99}),
		Output:    out, Table: table, Selected: selected,
		KVHeads: 1, Heads: 1, Dim: dim, Budget: 1, Rows: rows,
		SelectedOff: 4, Scale: 1, Paging: paging,
	}))
	dynamic := testBuffer(t, dev, 8)
	if graph, err := p.CaptureGraph(stream, dynamic, true); !errors.Is(err, ErrUnsupported) {
		if graph != nil {
			mustHIP(t, graph.Close())
		}
		t.Fatalf("CaptureGraph error = %v, want ErrUnsupported", err)
	}
	mustHIP(t, p.Execute(stream, 0, 0, true, nil))
	mustHIP(t, stream.Synchronize())
	checkHIPFloats(t, dev, indexPool, []float32{1.4142134, 0, 0, 0}, 1e-6)
	checkHIPFloats(t, dev, out, []float32{1, 2, 2, 3}, 1e-6)
}

func TestQSAPrefillStripPreservesTies(t *testing.T) {
	dev := openTestDevice(t)
	stream, err := dev.NewStream()
	mustHIP(t, err)
	defer stream.Close()

	const rows, heads, dim, budget, position = 129, 4, 128, 5, 64
	const ratio, block, capacity = 4, 16, 256
	tableData := make([]int32, capacity/block)
	for i := range tableData {
		tableData[i] = int32(i)
	}
	table := testInts(t, dev, tableData)
	pool := testBuffer(t, dev, capacity/ratio*dim*2)
	poolData := make([]byte, capacity/ratio*dim*2)
	for i := 0; i < len(poolData); i += 2 {
		binary.LittleEndian.PutUint16(poolData[i:], 0x3c00)
	}
	mustHIP(t, dev.Upload(pool, poolData))
	queryData := make([]float32, rows*heads*dim)
	for i := 0; i < len(queryData); i += dim {
		// The FP32 accumulation loses the first 1 before cancellation.
		copy(queryData[i:], []float32{1 << 25, 1, -(1 << 25), 1})
	}
	query := testFloats(t, dev, queryData)
	for _, strip := range []uint32{16, 64, 128} {
		selected := testBuffer(t, dev, rows*budget*4)
		poison := make([]byte, rows*budget*4)
		for i := range poison {
			poison[i] = 0xff
		}
		mustHIP(t, dev.Upload(selected, poison))
		scratch := testBuffer(t, dev, int(strip)*capacity/ratio*4)
		plan, err := dev.NewPlan()
		mustHIP(t, err)
		defer plan.Close()
		mustHIP(t, plan.AddQSASelect(QSASelectArgs{
			Query: query, Pool: pool, Table: table, Selected: selected, Scratch: scratch,
			Heads: heads, Dim: dim, Budget: budget, Rows: rows, StripRows: strip,
			Paging: QSAPaging{BlockSize: block, Capacity: capacity, Ratio: ratio, DType: tensor.F16},
		}))
		mustHIP(t, plan.Execute(stream, 0, position, true, nil))
		mustHIP(t, stream.Synchronize())
		got := make([]byte, rows*budget*4)
		mustHIP(t, dev.Download(got, selected))
		for i := 0; i < rows*budget; i++ {
			if id := binary.LittleEndian.Uint32(got[i*4:]); id != uint32(i%budget) {
				t.Fatalf("strip %d row %d slot %d selected %d", strip, i/budget, i%budget, id)
			}
		}
	}
}
