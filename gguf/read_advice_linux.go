package gguf

import (
	"fmt"
	"os"
	"syscall"
)

// AdviseRandomRead marks mapped pages wholly inside the tensor for random
// access. The reader must remain open while the advice is applied.
func (t *Tensor) AdviseRandomRead() error {
	data, err := t.Data()
	if err != nil {
		return err
	}
	page := os.Getpagesize()
	// Shards are mapped from file offset zero.
	start := (page - int(t.Absolute%uint64(page))) % page
	size := (len(data) - start) / page * page
	if size <= 0 {
		return nil
	}
	if err := syscall.Madvise(data[start:start+size], syscall.MADV_RANDOM); err != nil {
		return fmt.Errorf("advise random reads for tensor %q: %w", t.Name, err)
	}
	return nil
}
