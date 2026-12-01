package main

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func TestParseServeRequest(t *testing.T) {
	if _, ok, err := parseServeRequest("   ", 8192, 512, 64); err != nil || ok {
		t.Fatalf("blank line: got ok=%v err=%v", ok, err)
	}
	if _, ok, err := parseServeRequest("# comment", 8192, 512, 64); err != nil || ok {
		t.Fatalf("comment line: got ok=%v err=%v", ok, err)
	}

	req, ok, err := parseServeRequest("/tmp/tok.bin 2048 512 1 3 64 greedy-once -", 8192, 512, 64)
	if err != nil || !ok {
		t.Fatalf("valid greedy-once line: ok=%v err=%v", ok, err)
	}
	if req.tokens != "/tmp/tok.bin" || req.prompt != 2048 || req.chunk != 512 ||
		req.warmups != 1 || req.repetitions != 3 || req.decode != 64 ||
		!req.decodeGreedy || !req.decodeOnce || req.logits != "" {
		t.Fatalf("unexpected parsed request: %+v", req)
	}

	req, ok, err = parseServeRequest("/tmp/tok.bin 128 128 0 1 0 none /tmp/out.bin", 8192, 512, 64)
	if err != nil || !ok {
		t.Fatalf("valid none line: ok=%v err=%v", ok, err)
	}
	if req.decodeGreedy || req.decodeOnce || req.logits != "/tmp/out.bin" {
		t.Fatalf("unexpected none request: %+v", req)
	}

	invalid := []string{
		"only three fields",
		"/tmp/tok.bin 9000 512 1 3 64 greedy-once -",
		"/tmp/tok.bin 512 1024 1 3 64 greedy-once -",
		"/tmp/tok.bin 512 512 1 3 128 greedy-once -",
		"/tmp/tok.bin 512 512 1 3 0 greedy -",
		"/tmp/tok.bin 512 512 1 3 64 none -",
		"/tmp/tok.bin 512 512 1 3 64 bogus -",
		"/tmp/tok.bin 512 512 -1 3 0 none -",
		"/tmp/tok.bin 512 512 1 0 0 none -",
	}
	for _, line := range invalid {
		if _, _, err := parseServeRequest(line, 8192, 512, 64); err == nil {
			t.Errorf("expected error for %q, got nil", line)
		}
	}
}

func TestLoadTokenPrefix(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.bin")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	want := []int32{10, 20, 30, 40, 50}
	if err := binary.Write(file, binary.LittleEndian, want); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}

	got, err := loadTokenPrefix(path, 3, 2, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0] != 10 || got[2] != 30 {
		t.Fatalf("greedy prefix mismatch: %v", got)
	}
	got, err = loadTokenPrefix(path, 3, 2, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 5 || got[4] != 50 {
		t.Fatalf("fixed prefix mismatch: %v", got)
	}
	if _, err := loadTokenPrefix(path, 4, 2, false); err == nil {
		t.Fatal("expected error for short token file")
	}
}
