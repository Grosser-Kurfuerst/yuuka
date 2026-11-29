//go:build hip && linux

package serving

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

func TestQwen4GPUServing(t *testing.T) {
	device, err := hip.Open(0)
	if err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	qwen4ServeOK(t, device.Close())
	reader, model, tok := qwen4ServingFixture(t)
	testQwen4Serving(t, tok, func(t *testing.T) (Backend, func() int) {
		b, err := NewQwen4ExpGPUBackend(reader, model, "qwen4-gpu-fixture",
			qwen4ServingBlocks, qwen4ServingPage, qwen4ServingChunk, true)
		qwen4ServeOK(t, err)
		return b, b.GPUModel().Allocations
	})
}
