//go:build !hip || !linux

package main

import (
	"strings"
	"testing"
)

func TestQwen4HIPRequiresHIPBuild(t *testing.T) {
	path := writeFlashNextFixture(t)
	for _, tc := range []struct {
		run  func([]string) error
		args []string
	}{{runGenerate, []string{"--prompt", "hello"}}, {runBench, nil}} {
		err := tc.run(append([]string{"--model", path, "--backend", "hip", "--ctx", "256"}, tc.args...))
		if err == nil || !strings.Contains(err.Error(), "HIP backend is not built") {
			t.Fatalf("want missing HIP build error, got %v", err)
		}
	}
}
