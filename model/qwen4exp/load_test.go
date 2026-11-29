package qwen4exp

import (
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tests/fixture"
)

func openModel(t *testing.T, path string) *gguf.Reader {
	t.Helper()
	r, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	})
	return r
}

func openTinyModel(t *testing.T, omit ...string) *gguf.Reader {
	t.Helper()
	path := filepath.Join(t.TempDir(), "tiny-qwen4exp.gguf")
	if err := fixture.WriteTinyQwen4Exp(path, omit...); err != nil {
		t.Fatal(err)
	}
	return openModel(t, path)
}

func checkMapped(t *testing.T, r *gguf.Reader, name string, m tensor.Matrix) {
	t.Helper()
	packed, err := r.TensorData(name)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Data) != len(packed) || &m.Data[0] != &packed[0] {
		t.Fatalf("%s does not borrow its GGUF mapping", name)
	}
}

func TestLoadTinyModel(t *testing.T) {
	r := openTinyModel(t)
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Layers) != 2 || m.Layers[0].Recurrent == nil || m.Layers[0].QSA != nil ||
		m.Layers[1].QSA == nil || m.Layers[1].Recurrent != nil || m.Layers[1].PLE != nil {
		t.Fatal("unexpected layer topology")
	}
	ple := m.Layers[0].PLE
	if ple == nil || len(ple.Conv) != 128 || ple.Conv[0] != -0.75 {
		t.Fatal("PLE convolution was not decoded from F16")
	}
	layer := m.Layers[0]
	if len(layer.MoE.SharedGate) != 32 || layer.MoE.SharedGate[0] != 1.5 {
		t.Fatal("shared-expert gate was not decoded from BF16")
	}
	if layer.MoE.GateExps.Rows != 64 || layer.MoE.GateExps.Cols != 32 {
		t.Fatal("expert matrices must expose contiguous per-expert rows")
	}
	if !reflect.DeepEqual(m.Config.PLE.LayerMultipliers, []uint64{23703573157769, 20109073645365}) {
		t.Fatalf("PLE multipliers: %v", m.Config.PLE.LayerMultipliers)
	}
	if m.Config.SharedFFNSize != m.Config.ExpertFFNSize || m.Config.PLE.ImageTokenID != nil {
		t.Fatal("unexpected optional metadata defaults")
	}
	checkMapped(t, r, "token_embd.weight", m.Embedding)
	checkMapped(t, r, "output.weight", m.Output)
	checkMapped(t, r, "blk.0.ffn_gate_exps.weight", layer.MoE.GateExps)
	checkMapped(t, r, pleTableName, m.PLETable)
	budget := m.MemorySummary()
	var tensorBytes uint64
	for _, info := range r.Tensors() {
		tensorBytes += info.Bytes
	}
	if m.PLETable.Rows != 5 || budget.PLETableBytes != 90 || budget.BackboneBytes != tensorBytes-90 ||
		budget.KVF16BytesPerToken != 32 || budget.IndexerF16BytesByRatio[4] != 16 ||
		budget.IndexerF16BytesPerToken != 4 {
		t.Fatalf("unexpected memory budget: %+v", budget)
	}
}

func TestLoadTiedOutput(t *testing.T) {
	r := openTinyModel(t, "output.weight")
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	checkMapped(t, r, "token_embd.weight", m.Output)
}

func TestLoadMissingTensors(t *testing.T) {
	for _, name := range []string{pleTableName, "blk.0.ple_conv1d.weight", "blk.1.indexer.k_proj.weight", "blk.1.ffn_up_exps.weight"} {
		t.Run(name, func(t *testing.T) {
			r := openTinyModel(t, name)
			_, err := Load(r)
			if !errors.Is(err, gguf.ErrInvalidModel) || !strings.Contains(err.Error(), name) {
				t.Fatalf("missing %s: got %v", name, err)
			}
		})
	}
}

func TestInvalidMetadata(t *testing.T) {
	r := openTinyModel(t)
	u := func(n uint64) gguf.Value { return gguf.Value{Type: gguf.MetaUint64, Uint: n} }
	array := func(ns ...uint64) gguf.Value {
		v := gguf.Value{Type: gguf.MetaArray, ElemType: gguf.MetaUint64}
		for _, n := range ns {
			v.Array = append(v.Array, u(n))
		}
		return v
	}
	for _, tc := range []struct {
		key   string
		value gguf.Value
		want  string
	}{
		{"block_count", u(0), "block_count"},
		{"attention.head_count_kv", u(3), "head_count"},
		{"attention.value_length", u(7), "value_length"},
		{"rope.dimension_count", u(7), "dimension_count"},
		{"rope.dimension_sections", array(2, 2, 0, 1), "dimension_sections"},
		{"rope.scaling.type", gguf.Value{Type: gguf.MetaString, String: "yarn"}, "scaling.type"},
		{"ssm.inner_size", u(15), "ssm.inner_size"},
		{"expert_used_count", u(3), "expert_used_count"},
		{"expert_feed_forward_length", array(32, 64), "expert_feed_forward_length"},
		{"attention.compress_ratios", array(0), "compress_ratios"},
		{"attention.compress_ratios", array(4, 0), "compress_ratios"},
		{"attention.compress_ratios", array(0, 3), "compress_ratios"},
		{"ple.layers", array(0, 0), "ple.layers"},
		{"ple.layers", array(2), "ple.layers"},
		{"ple.layer_multipliers", array(1), "layer_multipliers"},
		{"ple.head_offsets", array(math.MaxUint64), "PLE row range"},
		{"ple.head_vocab_sizes", array(0), "PLE row range"},
	} {
		t.Run(tc.key+"/"+tc.want, func(t *testing.T) {
			md := maps.Clone(r.Metadata())
			md[metadataPrefix+tc.key] = tc.value
			_, err := loadConfig(md)
			if !errors.Is(err, gguf.ErrInvalidModel) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("want invalid metadata error for %s, got %v", tc.want, err)
			}
		})
	}
	md := maps.Clone(r.Metadata())
	delete(md, "tokenizer.ggml.tokens")
	delete(md, metadataPrefix+"rope.dimension_sections")
	md[metadataPrefix+"vocab_size"] = u(257)
	md[metadataPrefix+"ple.image_token_id"] = u(42)
	cfg, err := loadConfig(md)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.VocabSize != 257 || cfg.RoPESections != nil || cfg.PLE.ImageTokenID == nil || *cfg.PLE.ImageTokenID != 42 {
		t.Fatalf("unexpected optional metadata: %+v", cfg)
	}
}

func TestLoadRealQwen4ExpShards(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first Qwen3.8-Flash-Next GGUF shard")
	}
	r := openModel(t, path)
	m, err := Load(r)
	if err != nil {
		t.Fatal(err)
	}
	qsa := 0
	for _, layer := range m.Layers {
		if layer.QSA != nil {
			qsa++
		}
	}
	if len(r.Tensors()) != 1224 || len(m.Layers) != 48 || qsa != 12 || m.Layers[1].PLE == nil {
		t.Fatalf("unexpected model topology: %d tensors, %d layers, %d QSA layers",
			len(r.Tensors()), len(m.Layers), qsa)
	}
	pleInfo, ok := r.Tensor(pleTableName)
	if !ok || pleInfo.Shard != 1 || m.PLETable.Rows != 320001536 || m.PLETable.DType != tensor.IQ4NL {
		t.Fatalf("unexpected PLE table: shape [%d %d], dtype %s", m.PLETable.Cols, m.PLETable.Rows, m.PLETable.DType)
	}
	checkMapped(t, r, pleTableName, m.PLETable)
	checkMapped(t, r, "output.weight", m.Output)
	b := m.MemorySummary()
	const gib = 1 << 30
	if b.BackboneBytes < 51*gib || b.BackboneBytes >= 53*gib || b.PLETableBytes != 320001536*90 ||
		b.KVF16BytesPerToken != 24576 || b.IndexerF16BytesByRatio[4] != 3072 ||
		b.IndexerF16BytesPerToken != 768 {
		t.Fatalf("unexpected memory budget: %+v", b)
	}
	t.Logf("validated %d tensors, backbone %.3f GiB, mapped PLE table %.3f GiB, KV %d B/token, indexer %d B/4 tokens",
		len(r.Tensors()), float64(b.BackboneBytes)/gib, float64(b.PLETableBytes)/gib,
		b.KVF16BytesPerToken, b.IndexerF16BytesByRatio[4])
}
