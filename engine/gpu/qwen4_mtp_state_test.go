//go:build hip && linux

package gpu

import (
	"context"
	"testing"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQwen4MTPCycleStateMatchesCPU verifies that after a verification cycle
// the device draft state equals a fresh MTP prompt replay over the emitted
// continuation: the next draft tokens must match the CPU oracle for
// prompt+emitted. This pins the pending hidden row and draft position update
// that the greedy verifier alone cannot observe.
func TestQwen4MTPCycleStateMatchesCPU(t *testing.T) {
	qwen4RequireHIP(t)
	reader, model := qwen4FusedMTPFixture(t)
	prompt := []int32{5, 9, 3, 7, 11}
	rt, err := NewQwen4RuntimeWithKVType(reader, model, 64, tensor.F32)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, rt.Close()) }()
	var emitted []int32
	_, _, _, _, err = rt.session.MTPDecodeEmit(context.Background(), prompt, 1, 3,
		func(tok int32) (bool, error) {
			emitted = append(emitted, tok)
			return false, nil
		})
	qwen4OK(t, err)
	if len(emitted) != 1 {
		t.Fatalf("emitted %d tokens, want 1", len(emitted))
	}

	all := append(append([]int32(nil), prompt...), emitted...)
	cpuState, err := qwen4exp.NewStateWithFormat(model.Config, 64, memory.KVF32)
	qwen4OK(t, err)
	hNextn := make([][]float32, len(all))
	trace := qwen4exp.Trace{Layer: func(pos, layer int, residual []float32) {
		if layer == len(model.Layers)-1 && pos >= 0 && pos < len(hNextn) {
			hNextn[pos] = append([]float32(nil), residual...)
		}
	}}
	_, err = model.ForwardTrace(all[:len(all)-1], cpuState, trace)
	qwen4OK(t, err)
	zeros := make([]float32, model.Config.HCCount*model.Config.HiddenSize)
	for k := 0; k < len(all)-1; k++ {
		prev := zeros
		if k > 0 {
			prev = hNextn[k-1]
		}
		if _, _, err := model.MTPForward(cpuState, all[k], prev, false); err != nil {
			t.Fatalf("cpu MTP replay %d: %v", k, err)
		}
	}
	token := all[len(all)-1]
	h := append([]float32(nil), hNextn[len(all)-2]...)
	want := make([]int32, 0, 2)
	for range 2 {
		logits, nextn, err := model.MTPForward(cpuState, token, h, true)
		qwen4OK(t, err)
		tok := int32(qwen4Argmax(logits))
		want = append(want, tok)
		token = tok
		h = append(h[:0], nextn...)
	}
	got, err := rt.session.MTPDraft(2)
	qwen4OK(t, err)
	if len(got) != len(want) {
		t.Fatalf("draft len %d vs %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("draft %d: gpu %d, cpu %d (emitted %v)", i, got[i], want[i], emitted)
		}
	}
}
