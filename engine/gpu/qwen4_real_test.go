//go:build hip && linux

package gpu

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yuuka-ai/yuuka/backend/hip"
	"github.com/yuuka-ai/yuuka/gguf"
	"github.com/yuuka-ai/yuuka/memory"
	"github.com/yuuka-ai/yuuka/model/qwen4exp"
	"github.com/yuuka-ai/yuuka/tokenizer"
)

const (
	qwen4RealSteps      = 16
	qwen4SharedCapacity = 2080
)

func TestRealQwen4ExpGPUPackedHCDown(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if testing.Short() || path == "" || os.Getenv("YUUKA_TEST_QWEN4_PACKED_HC_DOWN") != "1" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL and YUUKA_TEST_QWEN4_PACKED_HC_DOWN=1 for packed HC down parity")
	}
	qwen4RequireHIP(t)
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
	defer func() { qwen4OK(t, reader.Close()) }()
	spec, err := qwen4exp.Load(reader)
	qwen4OK(t, err)
	const capacity = 1071
	openStart := time.Now()
	r, err := NewQwen4RuntimeWithOptions(reader, spec, capacity, Options{PrefillChunk: 512})
	qwen4OK(t, err)
	defer func() { qwen4OK(t, r.Close()) }()
	m := r.model
	usage := m.MemoryUsage()
	allocs := m.Allocations()
	packedIDs := make(map[uintptr]bool, len(m.packedHCDown))
	for _, packed := range m.packedHCDown {
		packedIDs[packed.ID()] = true
	}
	wantBytes := uint64(len(packedIDs) * packedHCDownInput * packedHCDownOutput * 2)
	if !m.opts.PackedHCDown || wantBytes == 0 || usage.PackedHCDownBytes != wantBytes {
		t.Fatalf("packed HC down resident bytes %d, want %d", usage.PackedHCDownBytes, wantBytes)
	}
	t.Logf("packed HC down opened in %s, %d weights, %d packed bytes", time.Since(openStart).Round(time.Millisecond), len(packedIDs), wantBytes)
	forward := func(tokens []int32, enabled bool) []float32 {
		t.Helper()
		qwen4OK(t, m.SetPackedHCDown(enabled))
		qwen4OK(t, r.session.Reset())
		logits, err := r.Forward(tokens)
		qwen4OK(t, err)
		selected := false
		for rows, plan := range r.session.prefillPlans {
			for _, op := range plan.Ops() {
				if op.Code == hip.OpGemm && packedIDs[op.Bufs[0]] {
					if rows < 32 {
						t.Fatalf("packed HC down selected for a %d-row plan", rows)
					}
					selected = true
				}
			}
		}
		if selected != enabled {
			t.Fatalf("packed HC down plan selection %t, want %t", selected, enabled)
		}
		return slices.Clone(logits)
	}
	input := qwen4Tokens(1007)
	if tokenPath := os.Getenv("YUUKA_QWEN4_PROFILE_TOKENS"); tokenPath != "" {
		input, err = loadProfileTokens(tokenPath, len(input))
		qwen4OK(t, err)
	}
	for _, length := range []int{73, 543, 721, 1007} {
		want := forward(input[:length], false)
		got := forward(input[:length], true)
		if !slices.EqualFunc(want, got, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Fatalf("packed HC down changed final logits at %d tokens", length)
		}
	}
	if m.Allocations() != allocs || m.MemoryUsage() != usage {
		t.Fatal("switching packed HC down changed persistent residency")
	}
}

type qwen4SharedRealModel struct {
	mu         sync.Mutex
	path       string
	hcNormBF16 bool
	capacity   int
	reader     *gguf.Reader
	spec       *qwen4exp.Model
	model      *Qwen4Model
}

var sharedQwen4Real qwen4SharedRealModel

func TestMain(m *testing.M) {
	code := m.Run()
	if err := sharedQwen4Real.close(); err != nil {
		fmt.Fprintf(os.Stderr, "close shared qwen4exp GPU model: %v\n", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}

func (s *qwen4SharedRealModel) close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	var err error
	if s.model != nil {
		err = errors.Join(err, s.model.Close())
		s.model = nil
	}
	if s.reader != nil {
		err = errors.Join(err, s.reader.Close())
		s.reader = nil
	}
	s.spec = nil
	s.path = ""
	s.capacity = 0
	s.hcNormBF16 = false
	return err
}

func (s *qwen4SharedRealModel) acquire(
	t *testing.T,
	path string,
	minCapacity int,
	initChunk int,
	hcNormBF16 bool,
) (*gguf.Reader, *qwen4exp.Model, *Qwen4Model, bool) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.model != nil && s.path == path && s.hcNormBF16 == hcNormBF16 && s.capacity >= minCapacity {
		s.model.disableLastLayerCrop = false
		qwen4OK(t, s.model.SetPrefillChunk(min(initChunk, s.capacity)))
		return s.reader, s.spec, s.model, true
	}
	if s.model != nil {
		qwen4OK(t, s.model.Close())
		s.model = nil
	}
	if s.reader != nil {
		qwen4OK(t, s.reader.Close())
		s.reader = nil
	}
	s.spec = nil
	reader, err := gguf.Open(path)
	qwen4OK(t, err)
	spec, err := qwen4exp.Load(reader)
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	capTokens := max(minCapacity, qwen4SharedCapacity)
	blockSize, blocks, err := qwen4KVGeometry(spec.Config, capTokens)
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	model, err := OpenQwen4(reader, spec, Options{
		Blocks:       blocks,
		BlockSize:    blockSize,
		PrefillChunk: min(initChunk, capTokens),
		HCNormBF16:   hcNormBF16,
	})
	if err != nil {
		_ = reader.Close()
		t.Fatal(err)
	}
	s.path = path
	s.hcNormBF16 = hcNormBF16
	s.capacity = capTokens
	s.reader = reader
	s.spec = spec
	s.model = model
	return reader, spec, model, false
}

// acquireSharedQwen4Runtime borrows the package-scoped Qwen4Model (avoiding a
// second 52 GiB weight upload across decode and prefill tests) while giving
// each test an isolated page table and session.
func acquireSharedQwen4Runtime(
	t *testing.T,
	path string,
	capacity int,
	initChunk int,
	hcNormBF16 bool,
) (*gguf.Reader, *qwen4exp.Model, *Qwen4Runtime, bool, func()) {
	t.Helper()
	reader, spec, m, reused := sharedQwen4Real.acquire(t, path, capacity, initChunk, hcNormBF16)
	table := memory.NewTable(m.alloc)
	qwen4OK(t, table.Cover(capacity))
	session, err := m.NewSession(table, 0, nil, SessionOptions{Capacity: capacity, Trace: true})
	if err != nil {
		table.Release()
		t.Fatal(err)
	}
	rt := &Qwen4Runtime{model: m, session: session, table: table}
	release := func() {
		if rt.session != nil {
			qwen4OK(t, rt.session.Close())
			rt.session = nil
		}
		if rt.table != nil {
			rt.table.Release()
			rt.table = nil
		}
		m.disableLastLayerCrop = false
		qwen4OK(t, m.SetPrefillChunk(1))
	}
	return reader, spec, rt, reused, release
}

func qwen4ReferenceGreedy(t *testing.T, path string, tokens []int32) []int32 {
	t.Helper()
	root := os.Getenv("YUUKA_TEST_LLAMA_ROOT")
	if root == "" {
		home, err := os.UserHomeDir()
		qwen4OK(t, err)
		root = filepath.Join(home, "strix-llama.cpp")
	}
	lib := filepath.Join(root, "build", "bin")
	driver := filepath.Join(t.TempDir(), "qwen4_reference")
	build := exec.CommandContext(t.Context(), "c++", "-std=c++17", "-O3", "-fopenmp", "-ffp-contract=off",
		"-I"+filepath.Join(root, "include"), "-I"+filepath.Join(root, "ggml", "include"),
		"../../model/qwen4exp/testdata/llama_reference.cpp", filepath.Join(lib, "libllama.so"),
		filepath.Join(lib, "libggml-base.so"), "-Wl,-rpath,"+lib, "-o", driver)
	if output, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile strix-llama.cpp oracle: %v\n%s", err, output)
	}
	args := []string{path, strconv.Itoa(min(runtime.GOMAXPROCS(0), 16)), "1", "greedy"}
	for _, token := range tokens {
		args = append(args, strconv.FormatInt(int64(token), 10))
	}
	call := exec.CommandContext(t.Context(), driver, args...)
	var stderr bytes.Buffer
	call.Stderr = &stderr
	data, err := call.Output()
	if err != nil {
		t.Fatalf("strix-llama.cpp greedy oracle: %v\n%s", err, stderr.String())
	}
	if len(data) != qwen4RealSteps*4 {
		t.Fatalf("oracle returned %d bytes, want %d", len(data), qwen4RealSteps*4)
	}
	want := make([]int32, qwen4RealSteps)
	_, err = binary.Decode(data, binary.LittleEndian, want)
	qwen4OK(t, err)
	return want
}

func qwen4PeakRSS(t *testing.T) uint64 {
	t.Helper()
	raw, err := os.ReadFile("/proc/self/status")
	qwen4OK(t, err)
	for _, line := range strings.Split(string(raw), "\n") {
		if value, ok := strings.CutPrefix(line, "VmHWM:"); ok {
			var kib uint64
			_, err := fmt.Sscanf(value, "%d kB", &kib)
			qwen4OK(t, err)
			return kib * 1024
		}
	}
	t.Fatal("VmHWM missing from /proc/self/status")
	return 0
}

func qwen4RelativeRMS(t *testing.T, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) || len(got) == 0 {
		t.Fatalf("logit or trace length %d, want %d", len(got), len(want))
	}
	var delta, power float64
	for i, value := range want {
		d := float64(got[i]) - float64(value)
		delta += d * d
		power += float64(value) * float64(value)
	}
	result := math.Sqrt(delta / power)
	if math.IsNaN(result) || math.IsInf(result, 0) {
		t.Fatal("nonfinite relative RMS")
	}
	return result
}

func TestRealQwen4ExpGPUDecode(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU decode test in -short mode")
	}
	prompt := []int32{248044, 9707, 1917}
	wantTokens := qwen4ReferenceGreedy(t, path, prompt)
	t.Logf("strix-llama.cpp native CPU greedy tokens: %v", wantTokens)
	const capacity = 256
	openStart := time.Now()
	_, model, r, reused, release := acquireSharedQwen4Runtime(t, path, capacity, 1, false)
	defer release()
	t.Logf("HIP model open (reused=%t) completed in %v", reused, time.Since(openStart).Round(time.Millisecond))

	cpu, err := qwen4exp.NewStateWithFormat(model.Config, capacity, memory.KVF16)
	qwen4OK(t, err)
	cpuStart := time.Now()
	cpuLogits, cpuLayers := qwen4CPUTrace(t, model, cpu, prompt)
	t.Logf("CPU prompt trace completed in %v", time.Since(cpuStart).Round(time.Millisecond))
	u := r.MemoryUsage()
	available, err := qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("device %s HIP %s, F16 KV, capacity %d, residency %+v, MemAvailable %.2f GiB, VmHWM %.2f GiB",
		r.model.device.Info().GCNArch, r.model.device.Info().HIPVersion, capacity, u,
		float64(available)/(1<<30), float64(qwen4PeakRSS(t))/(1<<30))
	if u.PLEHostMmapBytes <= 25<<30 || u.BackboneDeviceBytes >= 55<<30 || u.TotalDeviceBytes >= 60<<30 || available <= 30<<30 {
		t.Fatal("real-model memory placement or UMA headroom exceeds the acceptance bounds")
	}
	logits, layers, err := r.ForwardTrace(prompt)
	qwen4OK(t, err)
	maxLogit := qwen4Compare(t, logits, cpuLogits, 1e-3)
	var maxLayer float64
	for i := range layers {
		maxLayer = max(maxLayer, qwen4RelativeRMS(t, layers[i], cpuLayers[i]))
	}
	logitRMS := qwen4RelativeRMS(t, logits, cpuLogits)
	t.Logf("prompt %v: GPU/CPU top-1 %d/%d, max logit abs %.6g, logit rel RMS %.6g, max layer rel RMS %.6g",
		prompt, qwen4Argmax(logits), qwen4Argmax(cpuLogits), maxLogit, logitRMS, maxLayer)
	if qwen4Argmax(logits) != 220 || qwen4Argmax(cpuLogits) != 220 || maxLayer > 3e-4 || logitRMS > 1e-4 {
		t.Fatal("real-model first logits or residual streams exceed the CPU parity bounds")
	}

	direct := make([][]float32, qwen4RealSteps+1)
	direct[0] = slices.Clone(logits)
	start := time.Now()
	for i, want := range wantTokens {
		if got := qwen4Argmax(logits); got != want {
			t.Fatalf("native reference greedy token %d: GPU %d, strix-llama.cpp %d", i, got, want)
		}
		logits, err = r.Step(want)
		qwen4OK(t, err)
		direct[i+1] = slices.Clone(logits)
	}
	t.Logf("direct decode over %d timed single-token steps: %.3f tok/s", qwen4RealSteps, qwen4RealSteps/time.Since(start).Seconds())

	// Reuse the backbone and page table. A fresh session rewrites the prompt's
	// visible paged rows and owns new recurrent and PLE state.
	qwen4OK(t, r.session.Close())
	graph, err := r.model.NewSession(r.table, 0, nil, SessionOptions{
		Capacity: capacity, EnableGraph: true, GraphMinSteps: 1,
	})
	qwen4OK(t, err)
	r.session = graph
	logits, err = r.Forward(prompt)
	qwen4OK(t, err)
	if !r.session.GraphActive() {
		t.Fatal("real-model graph did not capture")
	}
	qwen4Bitwise(t, logits, direct[0])
	start = time.Now()
	for i, token := range wantTokens {
		logits, err = r.Step(token)
		qwen4OK(t, err)
		qwen4Bitwise(t, logits, direct[i+1])
	}
	t.Logf("graph decode over %d timed single-token steps: %.3f tok/s", qwen4RealSteps, qwen4RealSteps/time.Since(start).Seconds())
	available, err = qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("%d/%d exact greedy tokens and bitwise graph logits; final MemAvailable %.2f GiB, peak VmHWM %.2f GiB",
		qwen4RealSteps, qwen4RealSteps, float64(available)/(1<<30), float64(qwen4PeakRSS(t))/(1<<30))
	if available <= 30<<30 {
		t.Fatal("final UMA headroom is below 30 GiB")
	}
}

func TestRealQwen4ExpGPUPrefill(t *testing.T) {
	path := os.Getenv("YUUKA_TEST_QWEN4_MODEL")
	if path == "" {
		t.Skip("set YUUKA_TEST_QWEN4_MODEL to the first model shard")
	}
	if testing.Short() {
		t.Skip("skipping real-model GPU prefill test in -short mode")
	}
	hcNormBF16 := os.Getenv("YUUKA_TEST_QWEN4_HC_NORM_BF16") == "1"
	openStart := time.Now()
	reader, _, r, reused, release := acquireSharedQwen4Runtime(t, path, 2080, 512, hcNormBF16)
	defer release()
	t.Logf("HIP model open (reused=%t) completed in %v", reused, time.Since(openStart).Round(time.Millisecond))
	tok, err := tokenizer.NewFromGGUF(reader)
	qwen4OK(t, err)
	passage, err := tok.Encode("Paris is the capital of France. France is a country in Europe. The Seine flows through Paris. ")
	qwen4OK(t, err)
	tail, err := tok.Encode("\nQuestion: What is the capital of France?\nAnswer:")
	qwen4OK(t, err)
	prompt := func(n int) []int32 {
		tokens := make([]int32, n)
		for i := range n - len(tail) {
			tokens[i] = passage[i%len(passage)]
		}
		copy(tokens[n-len(tail):], tail)
		tokens[0], tokens[16], tokens[33] = 248044, 248044, 248044
		return tokens
	}
	run := func(input []int32, chunk int, crop bool) ([]float32, []int32) {
		t.Helper()
		qwen4OK(t, r.SetPrefillChunk(chunk))
		if r.model.disableLastLayerCrop == crop {
			r.model.disableLastLayerCrop = !crop
			qwen4OK(t, r.session.closePrefillPlans())
		}
		qwen4OK(t, r.session.Reset())
		start := time.Now()
		logits, err := r.Forward(input)
		qwen4OK(t, err)
		elapsed := time.Since(start)
		first := slices.Clone(logits)
		next := make([]int32, 4)
		for i := range next {
			next[i] = qwen4Argmax(logits)
			logits, err = r.Step(next[i])
			qwen4OK(t, err)
		}
		for _, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatal("nonfinite logits after prefill and decode")
			}
		}
		t.Logf("prompt=%d chunk=%d crop=%t prefill=%s greedy=%v workspace=%d bytes",
			len(input), chunk, crop, elapsed.Round(time.Millisecond), next, r.MemoryUsage().PrefillBytes)
		return first, next
	}
	same := func(name string, got, want []int32) {
		t.Helper()
		if !slices.Equal(got, want) {
			t.Errorf("%s: greedy tokens %v, want %v", name, got, want)
		}
	}
	short := prompt(79)
	_, baseline := run(short, 1, true)
	for _, chunk := range []int{17, 128, 512} {
		_, got := run(short, chunk, true)
		same(fmt.Sprint(chunk), got, baseline)
	}
	wide := prompt(1055)
	_, wideBaseline := run(wide, 1, true)
	_, medium := run(wide, 512, true)
	_, large := run(wide, 1024, true)
	same("512-row wide prefill", medium, wideBaseline)
	same("1024-row prefill", large, wideBaseline)
	long := prompt(2060)
	_, small := run(long, 256, true)
	_, large = run(long, 512, true)
	same("first sparse eviction", large, small)
	cropped, _ := run(short, 128, true)
	uncropped, _ := run(short, 128, false)
	t.Logf("final-layer crop logit max delta %.8g", qwen4Compare(t, cropped, uncropped, 1e-4))
	available, err := qwen4MemAvailable()
	qwen4OK(t, err)
	t.Logf("final MemAvailable %.2f GiB", float64(available)/(1<<30))
	if available <= 30<<30 {
		t.Fatal("final UMA headroom is below 30 GiB")
	}
}
