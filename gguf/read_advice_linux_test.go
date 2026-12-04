package gguf

import (
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

func TestAdviseRandomReadOwnsWholePages(t *testing.T) {
	page := os.Getpagesize()
	path := filepath.Join(t.TempDir(), "model.gguf")
	writeTestFile(t, path, testFile{
		tensors: []testTensor{
			{name: "ple", dims: []uint64{uint64(3 * page / 4)}, dtype: tensor.F32},
			{name: "neighbor", dims: []uint64{uint64(page / 4)}, dtype: tensor.F32, offset: uint64(3 * page)},
		},
		data: make([]byte, 4*page),
	})
	reader, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := reader.Close(); err != nil {
			t.Error(err)
		}
	})
	ple, ok := reader.Tensor("ple")
	if !ok || ple.Absolute%uint64(page) == 0 {
		t.Fatal("fixture needs an unaligned tensor")
	}
	neighbor, ok := reader.Tensor("neighbor")
	if !ok {
		t.Fatal("fixture needs an adjacent tensor")
	}
	if err := neighbor.AdviseRandomRead(); err != nil {
		t.Fatal(err)
	}
	if got := randomReadMappingPages(t, reader.Path()); !slices.Equal(got, []int{-5}) {
		t.Fatalf("tensor without full pages produced mapping spans %v, want [-5]", got)
	}
	if err := ple.AdviseRandomRead(); err != nil {
		t.Fatal(err)
	}
	if got := randomReadMappingPages(t, reader.Path()); !slices.Equal(got, []int{-1, 2, -2}) {
		t.Fatalf("tensor with unaligned boundaries produced mapping spans %v, want [-1 2 -2]", got)
	}
}

// Negative lengths denote mapped pages without MADV_RANDOM.
func randomReadMappingPages(t *testing.T, path string) []int {
	t.Helper()
	data, err := os.ReadFile("/proc/self/smaps")
	if err != nil {
		t.Skipf("cannot inspect mapping advice: %v", err)
	}
	var spans []int
	pages := 0
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 && strings.Join(fields[5:], " ") == path {
			start, end, _ := strings.Cut(fields[0], "-")
			lo, loErr := strconv.ParseUint(start, 16, 64)
			hi, hiErr := strconv.ParseUint(end, 16, 64)
			if loErr != nil || hiErr != nil {
				t.Fatalf("invalid mapping header %q", line)
			}
			pages = int(hi-lo) / os.Getpagesize()
		}
		if pages > 0 && strings.HasPrefix(line, "VmFlags:") {
			if !slices.Contains(fields[1:], "rr") {
				pages = -pages
			}
			spans = append(spans, pages)
			pages = 0
		}
	}
	return spans
}
