//go:build hip && linux

// prefill-compare measures HIP prefill and an optional sequential one-token
// decode through the final host logit rows.
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"strings"
	"time"

	"github.com/yuuka-ai/yuuka/engine/gpu"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen35"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

type config struct {
	model, tokens, logits, kvType       string
	prompt, chunk, warmups, repetitions int
	decode, greedySteps                 int
	writeTokens, forceTiled, hcNormBF16 bool
	graph, decodeGreedy                 bool
}

func main() {
	var cfg config
	flag.StringVar(&cfg.model, "model", "", "GGUF model path")
	flag.StringVar(&cfg.tokens, "tokens", "", "little-endian int32 token file")
	flag.StringVar(&cfg.logits, "logits", "", "write final logits as little-endian float32")
	flag.IntVar(&cfg.prompt, "prompt", 8192, "number of input tokens")
	flag.IntVar(&cfg.chunk, "chunk", 512, "maximum prefill rows")
	flag.IntVar(&cfg.warmups, "warmup", 2, "untimed repetitions")
	flag.IntVar(&cfg.repetitions, "reps", 5, "timed repetitions")
	flag.IntVar(&cfg.decode, "decode", 0, "continuation tokens decoded one at a time after prefill")
	flag.IntVar(&cfg.greedySteps, "greedy-steps", 0, "report this many decode top-1 tokens after the prefill top-1")
	flag.BoolVar(&cfg.writeTokens, "write-tokens", false, "tokenize the fixed benchmark prompt into the token file")
	flag.StringVar(&cfg.kvType, "kv-type", "f16", "KV storage format: f32, f16, or q8_0")
	flag.BoolVar(&cfg.graph, "graph", false, "replay the HIP decode graph")
	flag.BoolVar(&cfg.decodeGreedy, "decode-greedy", false, "sample decode inputs by argmax instead of reading them from the token file")
	flag.BoolVar(&cfg.forceTiled, "tiled-attention", false, "force the tiled paged attention reference")
	flag.BoolVar(&cfg.hcNormBF16, "hc-norm-bf16", false, "read the hyper-connection norm from the BF16 buffer")
	flag.Parse()
	if err := run(cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(cfg config) (runErr error) {
	if cfg.model == "" || cfg.tokens == "" || cfg.prompt <= 0 || cfg.prompt > math.MaxInt32-64 ||
		cfg.decode < 0 || cfg.decode > math.MaxInt32-cfg.prompt ||
		cfg.chunk <= 0 || cfg.chunk > 4096 || cfg.warmups < 0 || cfg.repetitions <= 0 ||
		cfg.greedySteps < 0 || cfg.greedySteps > 64 || (cfg.decodeGreedy && cfg.decode == 0) {
		return errors.New("invalid benchmark arguments")
	}
	reader, err := gguf.Open(cfg.model)
	if err != nil {
		return err
	}
	defer func() { runErr = errors.Join(runErr, reader.Close()) }()
	if cfg.writeTokens {
		tok, err := tokenizer.NewFromGGUF(reader)
		if err != nil {
			return err
		}
		tokens, err := tok.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog. ", cfg.prompt))
		if err != nil {
			return err
		}
		if len(tokens) < cfg.prompt {
			return fmt.Errorf("fixed prompt has %d tokens, need %d", len(tokens), cfg.prompt)
		}
		return writeBinary(cfg.tokens, tokens[:cfg.prompt])
	}
	data, err := os.ReadFile(cfg.tokens)
	if err != nil {
		return err
	}
	needTokens := cfg.prompt
	if !cfg.decodeGreedy {
		needTokens += cfg.decode
	}
	if len(data)%4 != 0 || len(data)/4 < needTokens {
		return fmt.Errorf("token file has %d bytes, need at least %d aligned bytes", len(data), 4*needTokens)
	}
	tokens := make([]int32, needTokens)
	if err := binary.Read(bytes.NewReader(data[:4*needTokens]), binary.LittleEndian, tokens); err != nil {
		return err
	}
	arch, err := reader.String("general.architecture")
	if err != nil {
		return err
	}
	const blockSize = 16
	capacity := cfg.prompt + max(64, cfg.decode, cfg.greedySteps)
	chunk := min(cfg.chunk, cfg.prompt)
	format, err := memory.ParseKVFormat(cfg.kvType)
	if err != nil {
		return err
	}
	opts := gpu.Options{
		Blocks: (capacity + blockSize - 1) / blockSize, BlockSize: blockSize,
		PrefillChunk: chunk, KVType: format.DType(), KVTypeSet: true,
		ForceTiledAttention: cfg.forceTiled, EnableGraph: cfg.graph, GraphMinSteps: 1,
		HCNormBF16: cfg.hcNormBF16,
	}
	sessionOpts := gpu.SessionOptions{Capacity: capacity, EnableGraph: cfg.graph, GraphMinSteps: 1}
	var alloc *memory.Allocator
	var vocab int
	var newSession func(*memory.Table) (comparisonSession, error)
	switch arch {
	case qwen4exp.Architecture:
		if cfg.forceTiled {
			return errors.New("qwen4exp uses sparse attention and does not support -tiled-attention")
		}
		model, err := qwen4exp.Load(reader)
		if err != nil {
			return err
		}
		vocab = int(model.Config.VocabSize)
		if err := validateTokens(tokens, vocab); err != nil {
			return err
		}
		device, err := gpu.OpenQwen4(reader, model, opts)
		if err != nil {
			return err
		}
		defer func() { runErr = errors.Join(runErr, device.Close()) }()
		alloc = device.Allocator()
		newSession = func(table *memory.Table) (comparisonSession, error) {
			return device.NewSession(table, 0, nil, sessionOpts)
		}
	default:
		model, err := qwen35.Load(reader)
		if err != nil {
			return err
		}
		vocab = model.Config.VocabSize
		if err := validateTokens(tokens, vocab); err != nil {
			return err
		}
		device, err := gpu.Open(reader, model, opts)
		if err != nil {
			return err
		}
		defer func() { runErr = errors.Join(runErr, device.Close()) }()
		alloc = device.Allocator()
		newSession = func(table *memory.Table) (comparisonSession, error) {
			return device.NewSession(table, 0, nil, sessionOpts)
		}
	}
	table := memory.NewTable(alloc)
	defer table.Release()
	if err := table.Cover(capacity); err != nil {
		return err
	}
	session, err := newSession(table)
	if err != nil {
		return err
	}
	defer func() { runErr = errors.Join(runErr, session.Close()) }()

	var logits []float32
	samples := make([]int64, 0, cfg.repetitions)
	decodeSamples := make([]int64, 0, cfg.repetitions)
	ttftSamples := make([]int64, 0, cfg.repetitions)
	var decodeIDs []int32
	if cfg.decodeGreedy {
		decodeIDs = make([]int32, cfg.decode)
	}
	for i := -cfg.warmups; i < cfg.repetitions; i++ {
		if err := session.Reset(); err != nil {
			return err
		}
		start := time.Now()
		logits, err = session.Prefill(tokens[:cfg.prompt], true)
		elapsed := time.Since(start)
		if err != nil {
			return err
		}
		if i >= 0 {
			samples = append(samples, elapsed.Nanoseconds())
		}
		if cfg.decode > 0 {
			var next int
			if cfg.decodeGreedy {
				next, err = logitTop(logits)
				if err != nil {
					return err
				}
				if i >= 0 {
					ttftSamples = append(ttftSamples, time.Since(start).Nanoseconds())
				}
			}
			decodeStart := time.Now()
			for j := range cfg.decode {
				var token int32
				if cfg.decodeGreedy {
					if j > 0 {
						next, err = logitTop(logits)
						if err != nil {
							return err
						}
					}
					token = int32(next)
					decodeIDs[j] = token
				} else {
					token = tokens[cfg.prompt+j]
				}
				logits, err = session.Decode(token)
				if err != nil {
					return fmt.Errorf("decode token %d: %w", j, err)
				}
			}
			decodeElapsed := time.Since(decodeStart)
			if logits == nil {
				return fmt.Errorf("decode token %d: missing host logits", cfg.decode-1)
			}
			if i >= 0 {
				decodeSamples = append(decodeSamples, decodeElapsed.Nanoseconds())
			}
		}
	}
	if len(logits) != vocab {
		return fmt.Errorf("final host logits row has %d values, want %d", len(logits), vocab)
	}
	top, err := logitTop(logits)
	if err != nil {
		return err
	}
	if cfg.logits != "" {
		if err := writeBinary(cfg.logits, logits); err != nil {
			return err
		}
	}
	var greedy []int
	if cfg.greedySteps > 0 {
		greedy = append(greedy, top)
		for range cfg.greedySteps {
			logits, err = session.Decode(int32(greedy[len(greedy)-1]))
			if err != nil {
				return err
			}
			token, err := logitTop(logits)
			if err != nil {
				return err
			}
			greedy = append(greedy, token)
		}
	}
	if cfg.graph && !session.GraphActive() {
		return errors.New("the requested decode graph did not activate")
	}
	return json.NewEncoder(os.Stdout).Encode(struct {
		Prompt          int     `json:"prompt"`
		Chunk           int     `json:"chunk"`
		Warmups         int     `json:"warmup"`
		Top             int     `json:"top1"`
		SamplesNS       []int64 `json:"samples_ns"`
		Decode          int     `json:"decode,omitempty"`
		DecodeSamplesNS []int64 `json:"decode_samples_ns,omitempty"`
		Greedy          []int   `json:"greedy,omitempty"`
		TTFTSamplesNS   []int64 `json:"ttft_samples_ns,omitempty"`
		DecodeIDs       []int32 `json:"decode_ids,omitempty"`
		Graph           bool    `json:"graph,omitempty"`
	}{cfg.prompt, chunk, cfg.warmups, top, samples, cfg.decode, decodeSamples, greedy,
		ttftSamples, decodeIDs, session.GraphActive()})
}

type comparisonSession interface {
	Prefill([]int32, bool) ([]float32, error)
	Decode(int32) ([]float32, error)
	Reset() error
	GraphActive() bool
	Close() error
}

func validateTokens(tokens []int32, vocab int) error {
	for i, token := range tokens {
		if token < 0 || int(token) >= vocab {
			return fmt.Errorf("token %d at index %d is outside model vocabulary", token, i)
		}
	}
	return nil
}

func logitTop(logits []float32) (int, error) {
	top := 0
	for i, value := range logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, fmt.Errorf("nonfinite logit at position %d", i)
		}
		if value > logits[top] {
			top = i
		}
	}
	return top, nil
}

func writeBinary(path string, data any) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(binary.Write(file, binary.LittleEndian, data), file.Close())
}
