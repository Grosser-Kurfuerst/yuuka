package fixture

import (
	"encoding/binary"
	"fmt"
	"maps"
	"math"
	"slices"

	"github.com/yuuka-ai/yuuka/tensor"
)

// WriteTinyQwen4Exp writes a two-layer GGUF with recurrent, QSA, MoE, and
// PLE weights. Named tensors can be omitted to test loader errors or tying.
func WriteTinyQwen4Exp(path string, omit ...string) error {
	b := newBuilder()
	b.addMetadata("general.architecture", stringValue("qwen4exp"))
	intFields := map[string]uint64{
		"block_count": 2, "context_length": 64, "embedding_length": 32,
		"attention.head_count": 2, "attention.head_count_kv": 1,
		"attention.key_length": 8, "attention.value_length": 8,
		"full_attention_interval": 2, "rope.dimension_count": 8,
		"ssm.conv_kernel": 2, "ssm.state_size": 8, "ssm.group_count": 1,
		"ssm.time_step_rank": 2, "ssm.inner_size": 16,
		"expert_count": 2, "expert_used_count": 1,
		"hyper_connection.count": 2, "hyper_connection.low_rank": 4,
		"attention.indexer.head_count": 2, "attention.indexer.key_length": 8,
		"attention.indexer.top_k": 8,
		"ple.ngram_size":          2, "ple.heads_per_ngram": 1, "ple.conv_kernel": 2,
		"ple.eos_token_id": 256, "embedding_length_per_layer_input": 32,
	}
	for _, key := range slices.Sorted(maps.Keys(intFields)) {
		b.addMetadata("qwen4exp."+key, uintValue(intFields[key]))
	}
	b.addMetadata("qwen4exp.attention.layer_norm_rms_epsilon", floatValue(1e-6))
	b.addMetadata("qwen4exp.rope.freq_base", floatValue(10000))
	b.addMetadata("qwen4exp.rope.dimension_sections", intArrayValue([]int64{2, 2, 0, 0}))
	b.addMetadata("qwen4exp.expert_feed_forward_length", intArrayValue([]int64{32, 32}))
	b.addMetadata("qwen4exp.attention.compress_ratios", intArrayValue([]int64{0, 4}))
	b.addMetadata("qwen4exp.ple.layers", intArrayValue([]int64{0}))
	uintArrays := map[string][]uint64{
		"layer_multipliers": {23703573157769, 20109073645365},
		"head_offsets":      {1},
		"head_vocab_sizes":  {4},
	}
	for _, key := range slices.Sorted(maps.Keys(uintArrays)) {
		values := uintArrays[key]
		items := make([]metadataValue, len(values))
		for i, value := range values {
			items[i] = metadataValue{typ: 10, uint: value}
		}
		b.addMetadata("qwen4exp.ple."+key, metadataValue{typ: 9, elem: 10, array: items})
	}

	tokens := append(byteTokens(), "<|endoftext|>")
	b.addMetadata("tokenizer.ggml.model", stringValue("gpt2"))
	b.addMetadata("tokenizer.ggml.pre", stringValue("qwen35"))
	b.addMetadata("tokenizer.ggml.tokens", stringArrayValue(tokens))
	b.addMetadata("tokenizer.ggml.merges", stringArrayValue(nil))
	b.addMetadata("tokenizer.ggml.eos_token_id", uintValue(256))

	add := func(name string, dtype tensor.DType, dims ...uint64) {
		if slices.Contains(omit, name) {
			return
		}
		layout, err := dtype.BlockLayout()
		if err != nil {
			panic(err)
		}
		size := dims[0] / uint64(layout.Elements) * uint64(layout.Bytes)
		for _, dim := range dims[1:] {
			size *= dim
		}
		data := make([]byte, size)
		switch dtype {
		case tensor.BF16:
			binary.LittleEndian.PutUint16(data, 0x3fc0)
		case tensor.F16:
			binary.LittleEndian.PutUint16(data, tensor.Float32ToFloat16(-0.75))
		case tensor.F32:
			binary.LittleEndian.PutUint32(data, math.Float32bits(1))
		}
		b.addTensor(tensorSpec{name: name, dims: dims, dtype: dtype, data: data})
	}

	add("token_embd.weight", tensor.BF16, 32, uint64(len(tokens)))
	add("output.weight", tensor.F32, 32, uint64(len(tokens)))
	add("output_hc_norm.weight", tensor.F32, 64)
	add("output_hc_down.weight", tensor.BF16, 64, 4)
	add("output_hc_up.weight", tensor.BF16, 4, 64)
	add("per_layer_token_embd.weight", tensor.IQ4NL, 32, 5)

	for i := range 2 {
		p := fmt.Sprintf("blk.%d.", i)
		for _, hc := range []string{"hc_attn_", "hc_ffn_"} {
			add(p+hc+"norm.weight", tensor.F32, 64)
			add(p+hc+"down.weight", tensor.BF16, 64, 4)
			add(p+hc+"up.weight", tensor.BF16, 4, 64)
			add(p+hc+"inject.weight", tensor.BF16, 64, 2)
		}
		add(p+"ffn_gate_inp.weight", tensor.BF16, 32, 2)
		add(p+"ffn_gate_inp_shexp.weight", tensor.BF16, 32)
		add(p+"ffn_gate_shexp.weight", tensor.F32, 32, 32)
		add(p+"ffn_up_shexp.weight", tensor.F32, 32, 32)
		add(p+"ffn_down_shexp.weight", tensor.IQ4NL, 32, 32)
		add(p+"ffn_gate_exps.weight", tensor.BF16, 32, 32, 2)
		add(p+"ffn_up_exps.weight", tensor.BF16, 32, 32, 2)
		add(p+"ffn_down_exps.weight", tensor.IQ4NL, 32, 32, 2)
	}

	add("blk.0.ple_key.weight", tensor.BF16, 32, 64)
	add("blk.0.ple_value.weight", tensor.BF16, 32, 32)
	add("blk.0.ple_norm_key.weight", tensor.F32, 64)
	add("blk.0.ple_norm_query.weight", tensor.F32, 64)
	add("blk.0.ple_norm_conv.weight", tensor.F32, 64)
	add("blk.0.ple_conv1d.weight", tensor.F16, 2, 64)
	add("blk.0.attn_qkv.weight", tensor.F32, 32, 32)
	add("blk.0.attn_gate.weight", tensor.F32, 32, 16)
	add("blk.0.ssm_out.weight", tensor.F32, 16, 32)
	add("blk.0.ssm_alpha.weight", tensor.BF16, 32, 2)
	add("blk.0.ssm_beta.weight", tensor.BF16, 32, 2)
	add("blk.0.ssm_conv1d.weight", tensor.F32, 2, 32)
	add("blk.0.ssm_dt.bias", tensor.F32, 2)
	add("blk.0.ssm_a", tensor.F32, 2)
	add("blk.0.ssm_norm.weight", tensor.F32, 8)

	add("blk.1.attn_q.weight", tensor.F32, 32, 32)
	add("blk.1.attn_k.weight", tensor.F32, 32, 8)
	add("blk.1.attn_v.weight", tensor.F32, 32, 8)
	add("blk.1.attn_output.weight", tensor.F32, 16, 32)
	add("blk.1.attn_q_norm.weight", tensor.F32, 8)
	add("blk.1.attn_k_norm.weight", tensor.F32, 8)
	add("blk.1.indexer.q_proj.weight", tensor.BF16, 32, 16)
	add("blk.1.indexer.k_proj.weight", tensor.BF16, 32, 8)
	add("blk.1.indexer.q_norm.weight", tensor.F32, 8)
	add("blk.1.indexer.k_norm.weight", tensor.F32, 8)
	return b.write(path)
}
