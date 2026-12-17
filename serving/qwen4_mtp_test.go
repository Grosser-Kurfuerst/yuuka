//go:build hip && linux

package serving

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/engine"
	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/scheduler"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

func qwen4MTPFixture(t *testing.T) (*gguf.Reader, *qwen4exp.Model, *tokenizer.Tokenizer) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen4-mtp-serving.gguf")
	if err := fixture.WriteTinyQwen4ExpFusedMTP(path); err != nil {
		t.Fatal(err)
	}
	reader, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = reader.Close() })
	model, err := qwen4exp.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	return reader, model, tok
}

func qwen4MTPBackend(t *testing.T, reader *gguf.Reader, model *qwen4exp.Model) *Qwen4ExpGPUBackend {
	t.Helper()
	backend, err := NewQwen4ExpGPUBackendWithOptions(reader, model, "qwen4-mtp-serving", gpu.Options{
		Blocks: 48, BlockSize: 16, PrefillChunk: 3,
		KVType: tensor.F32, KVTypeSet: true,
	}, gpu.Qwen4ExpOptions{})
	if err != nil {
		t.Skipf("HIP qwen4exp backend unavailable: %v", err)
	}
	return backend
}

func qwen4MTPManager(t *testing.T, tok *tokenizer.Tokenizer, backend Backend, budget uint64, prefix bool) *Manager {
	t.Helper()
	m, err := NewManager(backend, tok, Options{
		ContextSize: 96, PrefixEnabled: prefix, PrefixEntries: 8,
		MTPCheckpointBudgetBytes: budget,
		Scheduler: scheduler.Config{
			MaxActive: 2, MaxQueue: 4, MaxBatch: 2,
			PrefillChunk: 3, PrefillPerCycle: 1, DecodePerCycle: 2,
			RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(errors.Join(err, backend.Close()))
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// TestRealQwen4MTPGPUServingMatchesPlain is the opt-in real-checkpoint gate:
// it compares a plain serving request against an MTP request on the same
// prompt and greedy sampler.
func TestRealQwen4MTPGPUServingMatchesPlain(t *testing.T) {
	if testing.Short() {
		t.Skip("real-model serving test skipped in short mode")
	}
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	var shards []string
	if shard := os.Getenv("YUUKA_TEST_QWEN4_SHARD"); shard != "" {
		shards = append(shards, shard)
	}
	reader, err := gguf.OpenWithShards(path, shards)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reader.Close() }()
	model, err := qwen4exp.Load(reader)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.NewFromGGUF(reader)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 20)
	ids, err := tok.Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) > 128 {
		ids = ids[:128]
	}
	backend, err := NewQwen4ExpGPUBackendWithOptions(reader, model, "qwen4-real-mtp-serving", gpu.Options{
		Blocks: 128, BlockSize: 16, PrefillChunk: 128,
		KVType: tensor.F16, KVTypeSet: true,
	}, gpu.Qwen4ExpOptions{PrefillFastNumerics: true})
	if err != nil {
		t.Fatal(err)
	}
	if !backend.MTPAvailable() || backend.MTPSessionBytes() == 0 {
		_ = backend.Close()
		t.Skip("checkpoint has no MTP draft block")
	}
	manager, err := NewManager(backend, tok, Options{
		ContextSize: 512, MTPCheckpointBudgetBytes: backend.MTPSessionBytes() * 2,
		Scheduler: scheduler.Config{
			MaxActive: 1, MaxQueue: 4, MaxBatch: 1,
			PrefillChunk: 128, PrefillPerCycle: 1, DecodePerCycle: 1,
			RequestTimeout: time.Minute,
		},
	})
	if err != nil {
		t.Fatal(errors.Join(err, backend.Close()))
	}
	t.Cleanup(func() { _ = manager.Close() })
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	plain, err := manager.Generate(t.Context(), Request{
		Prompt: ids, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	mtp, err := manager.Generate(t.Context(), Request{
		Prompt: ids, MaxTokens: 8, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mtp.Tokens, plain.Tokens) {
		t.Fatalf("real MTP serving tokens %v, want plain %v", mtp.Tokens, plain.Tokens)
	}
	t.Logf("real MTP serving plain=%d/%d tokens match, plain_decode=%v mtp_decode=%v",
		len(mtp.Tokens), len(plain.Tokens), plain.DecodeTime, mtp.DecodeTime)
	qwen4ServingReleased(t, manager)
}

func TestQwen4MTPGPUServingMatchesPlain(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	if !backend.MTPAvailable() {
		t.Fatal("fixture backend reports no MTP draft block")
	}
	if backend.MTPSessionBytes() == 0 {
		t.Fatal("MTP session byte budget is zero")
	}
	manager := qwen4MTPManager(t, tok, backend, 1<<30, false)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	plain, err := manager.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(plain.Tokens) != 6 || plain.FinishReason != "length" {
		t.Fatalf("plain tokens=%v finish=%q", plain.Tokens, plain.FinishReason)
	}
	for _, tc := range []struct {
		name string
		mtp  *MTPOptions
	}{
		{"mtp-depth-1", &MTPOptions{MaxDraft: 1}},
		{"mtp-depth-3", &MTPOptions{MaxDraft: 3}},
		{"mtp-default", &MTPOptions{}},
	} {
		result, err := manager.Generate(t.Context(), Request{
			ID: tc.name, Prompt: prompt, MaxTokens: 6, Sampler: samplerFor(t, tok.VocabSize()),
			IgnoreEOS: true, MTP: tc.mtp,
		})
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if len(result.Tokens) != 6 || result.FinishReason != "length" {
			t.Fatalf("%s: tokens=%v finish=%q", tc.name, result.Tokens, result.FinishReason)
		}
		if !slices.Equal(result.Tokens, plain.Tokens) {
			t.Fatalf("%s tokens %v, want plain %v", tc.name, result.Tokens, plain.Tokens)
		}
	}
	qwen4ServingReleased(t, manager)
}

func TestQwen4MTPGPUServingPrefixAndBudget(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	budget := backend.MTPSessionBytes()
	if budget == 0 {
		t.Fatal("MTP session byte budget is zero")
	}
	manager := qwen4MTPManager(t, tok, backend, budget, true)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	plain, err := manager.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	// MTP requests prefill fresh so the draft KV matches the prompt boundary;
	// the resulting snapshot is still usable by later plain requests.
	mtp, err := manager.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if mtp.PrefixCacheHit || !slices.Equal(mtp.Tokens, plain.Tokens) {
		t.Fatalf("MTP result %+v, plain %+v", mtp, plain)
	}
	cached, err := manager.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 5, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !cached.PrefixCacheHit || !slices.Equal(cached.Tokens, plain.Tokens) {
		t.Fatalf("cached plain result %+v, want prefix hit and %v", cached, plain.Tokens)
	}

	// One session fits exactly; a smaller budget rejects before allocation and
	// sequential requests reuse the reservation after completion.
	small := qwen4MTPBackend(t, reader, model)
	reject := qwen4MTPManager(t, tok, small, budget-1, false)
	if err := reject.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	_, err = reject.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	})
	if !errors.Is(err, ErrMTPCapacity) {
		t.Fatalf("small MTP budget error = %v, want ErrMTPCapacity", err)
	}
	qwen4ServingReleased(t, reject)
	_ = reject.Close()

	// Zero budget is rejected explicitly instead of allocating on demand.
	zero := qwen4MTPBackend(t, reader, model)
	unbudgeted := qwen4MTPManager(t, tok, zero, 0, false)
	if err := unbudgeted.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := unbudgeted.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); err == nil {
		t.Fatal("MTP request without a checkpoint budget was accepted")
	}
	qwen4ServingReleased(t, unbudgeted)
	_ = unbudgeted.Close()
}

func TestQwen4MTPGPUServingCancellationAndSampler(t *testing.T) {
	if _, err := hip.Open(0); err != nil {
		t.Skipf("HIP device unavailable: %v", err)
	}
	reader, model, tok := qwen4MTPFixture(t)
	backend := qwen4MTPBackend(t, reader, model)
	manager := qwen4MTPManager(t, tok, backend, 1<<30, false)
	if err := manager.Start(t.Context()); err != nil {
		t.Fatal(err)
	}
	prompt := []int32{5, 9, 3, 7, 11, 13, 17}
	// A non-greedy sampler is rejected rather than silently decoded greedily.
	nonGreedy, err := engine.NewSampler(engine.SamplerConfig{Temperature: 0.7, TopK: 40, Seed: 1}, tok.VocabSize())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := manager.Generate(t.Context(), Request{
		Prompt: prompt, MaxTokens: 4, Sampler: nonGreedy, IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 2},
	}); err == nil {
		t.Fatal("non-greedy MTP request was accepted")
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err = manager.Generate(ctx, Request{
		Prompt: prompt, MaxTokens: 20, Sampler: samplerFor(t, tok.VocabSize()), IgnoreEOS: true,
		MTP: &MTPOptions{MaxDraft: 3},
		Sink: func(int32, string) error {
			cancel()
			return nil
		},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled MTP request error = %v, want context.Canceled", err)
	}
	qwen4ServingReleased(t, manager)
}
