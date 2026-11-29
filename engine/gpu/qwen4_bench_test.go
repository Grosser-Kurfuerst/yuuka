//go:build hip && linux

package gpu

import (
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func BenchmarkRealQwen4GPUAttribution(b *testing.B) {
	b.StopTimer()
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		b.Fatal("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	require := func(err error) {
		b.Helper()
		if err != nil {
			b.Fatal(err)
		}
	}
	reader, err := gguf.Open(path)
	require(err)
	defer func() { require(reader.Close()) }()
	model, err := qwen4exp.Load(reader)
	require(err)
	tok, err := tokenizer.NewFromGGUF(reader)
	require(err)
	const chunk = 512
	tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", chunk))
	require(err)
	r, err := NewQwen4RuntimeWithOptions(reader, model, chunk+64, Options{PrefillChunk: chunk})
	require(err)
	defer func() { require(r.Close()) }()

	logProfile := func(label string, ops []hip.OpTime, plan *hip.Plan, wall time.Duration) {
		info := plan.Ops()
		if len(info) != len(ops) {
			b.Fatalf("%s returned %d timings for %d operations", label, len(ops), len(info))
		}
		var total uint64
		bins := make(map[string]uint64)
		for i, op := range ops {
			name := hip.OpName(op.Code)
			switch {
			case strings.HasPrefix(name, "hc_"):
				name = "hc"
			case strings.HasPrefix(name, "ple_"):
				name = "ple"
			case name == "gemm" || name == "gemm_swiglu":
				name = "dense_gemm"
			case name == "lm_head" && info[i].N[1] != model.Config.VocabSize:
				name = "streaming_gemv"
			}
			bins[name] += op.Nanos
			total += op.Nanos
		}
		if total == 0 {
			b.Fatalf("%s returned no instrumented time", label)
		}
		names := make([]string, 0, len(bins))
		for name := range bins {
			names = append(names, name)
		}
		slices.Sort(names)
		b.Logf("%s ops=%d wall_ms=%.4f total_ms=%.4f", label, len(ops), float64(wall)/1e6, float64(total)/1e6)
		for _, name := range names {
			b.Logf("%s %s ms=%.4f share=%.4f%%", label, name, float64(bins[name])/1e6,
				100*float64(bins[name])/float64(total))
		}
	}
	b.StartTimer()
	for range b.N {
		for _, rows := range []int{128, chunk} {
			input := tokens[:rows]
			require(r.session.Reset())
			warm, err := r.Forward(input)
			require(err)
			next := qwen4Argmax(warm)
			require(r.session.Reset())
			start := time.Now()
			ops, err := r.ProfileChunk(input, true)
			require(err)
			label := "prefill128"
			if rows == chunk {
				label = "prefill512"
			}
			logProfile(label, ops, r.session.prefillPlans[rows], time.Since(start))
			if rows == chunk {
				start = time.Now()
				ops, err = r.ProfileStep(next)
				require(err)
				logProfile("decode512", ops, r.session.plan, time.Since(start))
			}
		}
		for _, disabled := range []bool{false, true} {
			r.model.disableLastLayerCrop = disabled
			require(r.session.closePrefillPlans())
			var samples [3]time.Duration
			for i := -1; i < len(samples); i++ {
				require(r.session.Reset())
				start := time.Now()
				_, err := r.Forward(tokens[:chunk])
				require(err)
				if i >= 0 {
					samples[i] = time.Since(start)
				}
			}
			slices.Sort(samples[:])
			b.Logf("crop=%t rows=512 prefill_p50_ms=%.4f samples=%v", !disabled, float64(samples[1])/1e6, samples)
		}
	}
}
