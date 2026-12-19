//go:build hip && linux

package gpu

import (
	"testing"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// TestQwen4PrefillGDNRowSplit pins the P5.4 recurrent route selector and its
// fast-route admission: the default selects the fused row-split kernel, the
// opt-out keeps the prepared route, and outside the fast gfx1151 128-state
// geometry the prepared/chunk routes stay in place.
func TestQwen4PrefillGDNRowSplit(t *testing.T) {
	if got := qwen4GDNVariant(false); got != hip.GDNRowSplit {
		t.Fatalf("default GDN variant = %v, want row-split", got)
	}
	if got := qwen4GDNVariant(true); got != hip.GDNDefault {
		t.Fatalf("opted-out GDN variant = %v, want default", got)
	}
	qwen4RequireHIP(t)
	device, err := hip.Open(0)
	qwen4OK(t, err)
	t.Cleanup(func() { qwen4OK(t, device.Close()) })
	if arch := device.Info().GCNArch; arch != "gfx1151" {
		t.Skipf("qwen4exp fast GDN row-split admission is gfx1151-only, got %s", arch)
	}
	c := &qwen4exp.Config{SSMStateSize: 128, SSMConvKernel: 4}
	m := func(opts Options, q4 Qwen4ExpOptions, cfg *qwen4exp.Config) *Qwen4Model {
		return &Qwen4Model{device: device, config: cfg, opts: qwen4ModelOpts(opts, q4)}
	}
	fast := m(Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, c)
	for _, test := range []struct {
		name string
		m    *Qwen4Model
		rows int64
		want bool
	}{
		{"fast floor", fast, qwen4FastPrefillMinRows, true},
		{"fast cap", fast, qwen4FastPrefillRowCap, true},
		{"below fast floor", fast, qwen4FastPrefillMinRows - 1, false},
		{"opted out", m(Options{}, Qwen4ExpOptions{PrefillFastNumerics: true, DisablePrefillGDNRowSplit: true}, c), 512, false},
		{"legacy delta net", m(Options{LegacyDeltaNet: true}, Qwen4ExpOptions{PrefillFastNumerics: true}, c), 512, false},
		{"not fast", m(Options{}, Qwen4ExpOptions{}, c), 512, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := test.m.qwen4PrefillGDNRowSplitEligible(test.rows); got != test.want {
				t.Fatalf("qwen4PrefillGDNRowSplitEligible(%d) = %t, want %t",
					test.rows, got, test.want)
			}
		})
	}
	other := *c
	other.SSMStateSize = 64
	if m(Options{}, Qwen4ExpOptions{PrefillFastNumerics: true}, &other).
		qwen4PrefillGDNRowSplitEligible(512) {
		t.Fatal("row-split recurrent route selected for a 64-wide state")
	}
}
