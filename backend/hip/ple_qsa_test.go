//go:build hip && linux

package hip

import (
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
