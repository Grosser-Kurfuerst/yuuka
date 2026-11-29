package serving

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
)

// Qwen4ExpBackend serves CPU requests over shared main and indexer KV pages.
type Qwen4ExpBackend struct {
	model *qwen4exp.Model
	pool  *qwen4exp.KVPool
	alloc *memory.Allocator
	key   string
}

// NewQwen4ExpBackend creates a CPU backend with the default F16 main KV pool.
func NewQwen4ExpBackend(model *qwen4exp.Model, key string, blocks, blockSize int) (*Qwen4ExpBackend, error) {
	return NewQwen4ExpBackendWithFormat(model, key, blocks, blockSize, memory.DefaultKVFormat)
}

// NewQwen4ExpBackendWithFormat creates a CPU backend with explicit main KV
// storage. The key identifies the model, tokenizer, and KV format.
func NewQwen4ExpBackendWithFormat(model *qwen4exp.Model, key string, blocks, blockSize int, format memory.KVFormat) (*Qwen4ExpBackend, error) {
	if model == nil || model.Config == nil {
		return nil, fmt.Errorf("serving: qwen4exp model is required")
	}
	alloc, err := memory.NewAllocator(blocks, blockSize)
	if err != nil {
		return nil, err
	}
	pool, err := qwen4exp.NewKVPool(model.Config, blocks, blockSize, format)
	if err != nil {
		return nil, err
	}
	return &Qwen4ExpBackend{model: model, pool: pool, alloc: alloc, key: key}, nil
}

// KVFormat returns the main KV storage format.
func (b *Qwen4ExpBackend) KVFormat() memory.KVFormat { return b.pool.Format() }

// ModelKey returns the prefix-cache identity.
func (b *Qwen4ExpBackend) ModelKey() string { return b.key }

// VocabSize returns the model vocabulary size.
func (b *Qwen4ExpBackend) VocabSize() int { return int(b.model.Config.VocabSize) }

// BlockSize returns the shared page size in tokens.
func (b *Qwen4ExpBackend) BlockSize() int { return b.alloc.BlockSize() }

// Allocator returns the allocator for both cache tracks.
func (b *Qwen4ExpBackend) Allocator() *memory.Allocator { return b.alloc }

// NewSession binds a table from this backend and optionally restores a YQ4S
// snapshot. A nonzero position requires a matching snapshot and paged history.
func (b *Qwen4ExpBackend) NewSession(table *memory.Table, capacity, position int, state []byte) (Sequence, error) {
	if table == nil || table.Allocator() != b.alloc || (position != 0 && len(state) == 0) {
		return nil, fmt.Errorf("serving: qwen4exp needs a local block table and a snapshot at nonzero position")
	}
	st, err := qwen4exp.NewPagedState(b.model.Config, b.pool, table, capacity)
	if err != nil {
		return nil, err
	}
	if len(state) != 0 {
		if err := st.RestoreAt(state, position); err != nil {
			return nil, err
		}
	}
	return &qwen4ExpSequence{b.model, st}, nil
}

// CopyBlock duplicates main K/V rows and compressed indexer keys for a page.
func (b *Qwen4ExpBackend) CopyBlock(dst, src int) error { return b.pool.CopyBlock(dst, src) }

// Close completes CPU backend use. The caller owns the model and GGUF reader.
func (b *Qwen4ExpBackend) Close() error { return nil }

type qwen4ExpSequence struct {
	model *qwen4exp.Model
	state *qwen4exp.State
}

func (s *qwen4ExpSequence) Prefill(tokens []int32, final bool) ([]float32, error) {
	return s.model.Prefill(tokens, s.state, final)
}

func (s *qwen4ExpSequence) Decode(token int32) ([]float32, error) {
	return s.model.Step(token, s.state)
}

func (s *qwen4ExpSequence) Snapshot() ([]byte, error) { return s.state.Snapshot(), nil }

func (s *qwen4ExpSequence) Close() error { return nil }

var (
	_ Backend  = (*Qwen4ExpBackend)(nil)
	_ Sequence = (*qwen4ExpSequence)(nil)
)
