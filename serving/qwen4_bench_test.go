//go:build hip && linux

package serving

import (
	"cmp"
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func BenchmarkRealQwen4GPUPrefixTTFT(b *testing.B) {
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
	const chunk, shared, suffix, output = 512, 512, 64, 16
	tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", shared+suffix))
	require(err)
	prompt := tokens[:shared+suffix]
	backend, err := NewQwen4ExpGPUBackend(reader, model, "qwen4-prefix-ttft", 128, 16, chunk, true)
	require(err)
	m, err := NewManager(backend, tok, Options{
		ContextSize: 640, PrefixEnabled: true, PrefixEntries: 8, PrefixCapacityBlocks: 64,
		Scheduler: scheduler.Config{
			MaxActive: 3, MaxQueue: 4, MaxBatch: 3, PrefillChunk: chunk, PrefillPerCycle: 1,
			DecodePerCycle: 3, RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		b.Fatal(errors.Join(err, backend.Close()))
	}
	defer func() { require(m.Close()) }()
	require(m.Start(b.Context()))
	type observation struct {
		queue, ttft, prefill, decode time.Duration
		peakPages, retainedPages     int
	}
	run := func(ctx context.Context, ids []int32, count int, cached bool) observation {
		b.Helper()
		peak := 0
		result, err := m.Generate(ctx, Request{
			Prompt: ids, MaxTokens: count, IgnoreEOS: true,
			Sink: func(_ int32, _ string) error {
				peak = max(peak, m.Metrics().KV.Used)
				return nil
			},
		})
		require(err)
		if result.PrefixCacheHit != cached || (cached && result.PrefixTokens != shared) || result.OutputTokens != count {
			b.Fatalf("unexpected cache state or output length: %+v", result)
		}
		return observation{
			queue: result.QueueWait, ttft: result.TimeToFirst, prefill: result.PrefillTime, decode: result.DecodeTime,
			peakPages: peak, retainedPages: m.Metrics().KV.Used,
		}
	}
	b.StartTimer()
	for range b.N {
		var cold, cached [3]observation
		for i := -1; i < len(cold); i++ {
			// Both timed requests run with the same model and pool.
			m.cache.Purge()
			a := run(b.Context(), prompt, output, false)
			m.cache.Purge()
			run(b.Context(), prompt[:shared], 1, false)
			c := run(b.Context(), prompt, output, true)
			if i >= 0 {
				cold[i], cached[i] = a, c
			}
		}
		for _, trial := range []struct {
			name string
			rows []observation
		}{{"cold", cold[:]}, {"cached", cached[:]}} {
			slices.SortFunc(trial.rows, func(a, c observation) int { return cmp.Compare(a.ttft, c.ttft) })
			p50 := trial.rows[1]
			b.Logf("%s p50_ttft=%s queue=%s prefill=%s decode=%s peak_pages=%d retained_pages=%d samples=%v",
				trial.name, p50.ttft, p50.queue, p50.prefill, p50.decode, p50.peakPages, p50.retainedPages, trial.rows)
		}
		b.Logf("model_device_bytes=%d prefix_entries=%d prefix_hits=%d",
			backend.GPUModel().MemoryUsage().TotalDeviceBytes, m.Metrics().Prefix.Entries, m.Metrics().Prefix.Hits)
	}
}
