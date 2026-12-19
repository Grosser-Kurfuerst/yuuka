//go:build hip && linux

package gpu

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

// TestQwen4PrefillQSAVariant pins the P5.3 QSA route selector: the production
// fast route uses the software-pipelined packed tiles and
// DisablePrefillQSAPipeline keeps the pre-P5.3 route for A/B measurement.
func TestQwen4PrefillQSAVariant(t *testing.T) {
	if got := qwen4QSAVariant(false); got != hip.QSADefault {
		t.Fatalf("default QSA variant = %v, want default", got)
	}
	if got := qwen4QSAVariant(true); got != hip.QSALegacy {
		t.Fatalf("opted-out QSA variant = %v, want legacy", got)
	}
}
