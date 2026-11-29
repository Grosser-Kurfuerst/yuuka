//go:build !hip || !linux

package main

import (
	"fmt"

	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/serving"
)

func newHIPBackend(*gguf.Reader, *loadedServerModel, backendConfig) (serving.Backend, error) {
	return nil, fmt.Errorf("HIP backend is not built; use 'go build -tags hip'")
}
