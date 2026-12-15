package opbindings

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
)

// TestQuantTraitsMatchNative compares the Go quantization descriptor with the
// native table's single source list. A drift between tensor/traits.go and
// backend/hip/bridge/quant_traits.def would make the bridge accept shapes the
// planner refuses (or the reverse), so the two are checked field for field.
func TestQuantTraitsMatchNative(t *testing.T) {
	path := filepath.Join("..", "..", "backend", "hip", "bridge", "quant_traits.def")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	goTraits := map[string]tensor.QuantTraits{}
	for _, traits := range tensor.AllQuantTraits() {
		name := strings.ToUpper(traits.DType.String())
		goTraits[name] = traits
	}
	decodeNames := []string{
		"UNSUP", "DENSE", "Q4", "Q5", "Q8", "KQUANT", "Q2", "IQ4", "IQCODE",
	}
	checked := 0
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		const prefix = "YUUKA_QUANT_TRAIT("
		if !strings.HasPrefix(line, prefix) || !strings.HasSuffix(line, ")") {
			t.Fatalf("malformed native trait line %q", line)
		}
		record := strings.Split(line[len(prefix):len(line)-1], ",")
		if len(record) != 31 {
			t.Fatalf("native trait line has %d fields, want 31: %q", len(record), line)
		}
		for i := range record {
			record[i] = strings.Trim(strings.TrimSpace(record[i]), `"`)
		}
		want, ok := goTraits[record[0]]
		if !ok {
			t.Fatalf("native trait %q has no Go descriptor", record[0])
		}
		boolField := func(index int) bool { return record[index] == "1" }
		intField := func(index int) int64 {
			n, err := strconv.ParseInt(record[index], 10, 64)
			if err != nil {
				t.Fatalf("native trait %q field %d: %v", record[0], index, err)
			}
			return n
		}
		get := tensor.QuantTraits{
			DType: want.DType,
			Block: tensor.Block{Elements: intField(10), Bytes: intField(11)},
			Decode: tensor.DecodeKind(func() int {
				for i, name := range decodeNames {
					if name == record[12] {
						return i
					}
				}
				t.Fatalf("native trait %q has unknown decode %q", record[0], record[12])
				return 0
			}()),
			Codebook:         record[13],
			CPUSupported:     boolField(1),
			HIPDense:         boolField(2),
			HIPMoE:           boolField(3),
			Int8Matvec:       boolField(4),
			Int8Digits:       boolField(5),
			MoEInt8Digits:    boolField(6),
			MoEDP4A:          boolField(7),
			F16Dense:         boolField(8),
			F16Expert:        boolField(9),
			DenseKAlign:      intField(14),
			StreamKAlign:     intField(15),
			MMQKAlign:        intField(16),
			MMQNAlign:        intField(17),
			F16DenseKAlign:   intField(18),
			F16DenseNAlign:   intField(19),
			F16DenseMinRows:  intField(20),
			F16DenseMaxRows:  intField(21),
			LMHeadMinOutputs: intField(22),
			MoEKAlign:        intField(23),
			MoEMMQKAlign:     intField(24),
			MoEMMQNAlign:     intField(25),
			MoEF16KAlign:     intField(26),
			MoEF16NAlign:     intField(27),
			MoEF16MinRows:    intField(28),
			MoEDP4AKAlign:    intField(29),
			MoEDP4ANAlign:    intField(30),
		}
		if get != want {
			t.Errorf("native trait %s = %+v, Go descriptor = %+v", record[0], get, want)
		}
		checked++
	}
	if checked != len(goTraits) {
		t.Fatalf("native traits cover %d dtypes, Go descriptors cover %d", checked, len(goTraits))
	}
}
