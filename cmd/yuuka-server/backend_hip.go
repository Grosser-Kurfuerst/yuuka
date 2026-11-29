//go:build hip && linux

package main

import (
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/serving"
)

func newHIPBackend(reader *gguf.Reader, model *loadedServerModel, cfg backendConfig) (serving.Backend, error) {
	if model.qwen4 != nil {
		return serving.NewQwen4ExpGPUBackendWithKV(reader, model.qwen4, cfg.ModelKey, cfg.Blocks,
			cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
	}
	return serving.NewQwen35GPUBackendWithKV(reader, model.qwen35, cfg.ModelKey, cfg.Blocks,
		cfg.BlockSize, cfg.PrefillChunk, cfg.Graph, cfg.KVFormat.DType())
}
