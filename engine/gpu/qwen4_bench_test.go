//go:build hip && linux

package gpu

import (
	"fmt"
	"os"
	"slices"
	"strconv"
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
	prefix := 0
	if value := os.Getenv("YUUKA_QWEN4_PROFILE_PREFIX"); value != "" {
		prefix, err = strconv.Atoi(value)
		require(err)
		if prefix < 0 || int64(prefix) > model.Config.ContextLength-chunk-64 {
			b.Fatalf("profile prefix %d exceeds the model capacity", prefix)
		}
	}
	tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", prefix+chunk))
	require(err)
	r, err := NewQwen4RuntimeWithOptions(reader, model, prefix+chunk+64, Options{PrefillChunk: chunk})
	require(err)
	defer func() { require(r.Close()) }()

	weightNames := make(map[uintptr]string, len(r.model.weights))
	for name, w := range r.model.weights {
		weightNames[w.buf.ID()] = name
	}
	hcNames := strings.NewReplacer("hc_attn_", "hc_", "hc_ffn_", "hc_")
	type shapeTiming struct {
		count int
		nanos uint64
	}
	logProfile := func(label string, ops []hip.OpTime, plan *hip.Plan, wall time.Duration) {
		info := plan.Ops()
		if len(info) != len(ops) {
			b.Fatalf("%s returned %d timings for %d operations", label, len(ops), len(info))
		}
		var total uint64
		bins := make(map[string]uint64)
		shapes := make(map[string]shapeTiming)
		for i, op := range ops {
			name := hip.OpName(op.Code)
			switch {
			case strings.HasPrefix(name, "hc_") && name != "hc_up_read_mix":
				name = "hc"
			case strings.HasPrefix(name, "ple_"):
				name = "ple"
			case name == "gemm" || name == "gemm_swiglu":
				tensorName := weightNames[info[i].Bufs[0]]
				if strings.HasPrefix(tensorName, "blk.") {
					_, tensorName, _ = strings.Cut(strings.TrimPrefix(tensorName, "blk."), ".")
				}
				projection := hcNames.Replace(strings.TrimSuffix(tensorName, ".weight"))
				key := fmt.Sprintf("%s %s %d->%d dtype=%d", name, projection,
					info[i].N[0], info[i].N[1], info[i].U[0])
				if op.Code == hip.OpGemm {
					key += fmt.Sprintf(" route=%d", info[i].U[1])
				}
				name = "dense_gemm"
				t := shapes[key]
				t.count++
				t.nanos += op.Nanos
				shapes[key] = t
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
		names = names[:0]
		for name := range shapes {
			names = append(names, name)
		}
		slices.Sort(names)
		for _, name := range names {
			t := shapes[name]
			b.Logf("%s projection %s ops=%d ms=%.4f", label, name, t.count, float64(t.nanos)/1e6)
		}
	}
	resetPrefix := func() {
		require(r.session.Reset())
		if prefix > 0 {
			_, err := r.session.Prefill(tokens[:prefix], false)
			require(err)
		}
	}
	profileRows := []int{128, chunk}
	if prefix > 0 {
		profileRows = []int{chunk}
	}
	b.StartTimer()
	for range b.N {
		for _, rows := range profileRows {
			input := tokens[prefix : prefix+rows]
			resetPrefix()
			warm, err := r.Forward(input)
			require(err)
			next := qwen4Argmax(warm)
			resetPrefix()
			start := time.Now()
			ops, err := r.ProfileChunk(input, true)
			require(err)
			label := "prefill128"
			if rows == chunk {
				label = "prefill512"
			}
			if prefix > 0 {
				label = fmt.Sprintf("%s_at_%d", label, prefix)
			}
			logProfile(label, ops, r.session.prefillPlans[rows], time.Since(start))
			if rows == chunk {
				start = time.Now()
				ops, err = r.ProfileStep(next)
				require(err)
				logProfile(fmt.Sprintf("decode%d", prefix+rows), ops, r.session.plan, time.Since(start))
			}
		}
		if prefix > 0 {
			continue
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
