//go:build !hip || !linux

package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "prefill-compare requires -tags hip on Linux")
	os.Exit(2)
}
