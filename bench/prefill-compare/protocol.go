package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

type serveRequest struct {
	tokens       string
	prompt       int
	chunk        int
	warmups      int
	repetitions  int
	decode       int
	decodeGreedy bool
	decodeOnce   bool
	logits       string
}

// parseServeRequest parses one non-empty line of the stdin protocol shared by
// yuuka-compare -serve and strix-compare --serve:
//
//	<token_path> <prompt> <chunk> <warmup> <reps> <decode> <decode_mode> <logits_path>
//
// Blank lines and lines starting with '#' return (req, false, nil).
func parseServeRequest(line string, maxPrompt, maxChunk, maxDecode int) (serveRequest, bool, error) {
	trimmed := strings.TrimSpace(line)
	if trimmed == "" || strings.HasPrefix(trimmed, "#") {
		return serveRequest{}, false, nil
	}
	fields := strings.Fields(trimmed)
	if len(fields) != 8 {
		return serveRequest{}, false, fmt.Errorf("serve request expects 8 fields, got %d", len(fields))
	}
	prompt, err := strconv.Atoi(fields[1])
	if err != nil {
		return serveRequest{}, false, fmt.Errorf("invalid prompt %q: %w", fields[1], err)
	}
	chunk, err := strconv.Atoi(fields[2])
	if err != nil {
		return serveRequest{}, false, fmt.Errorf("invalid chunk %q: %w", fields[2], err)
	}
	warmups, err := strconv.Atoi(fields[3])
	if err != nil {
		return serveRequest{}, false, fmt.Errorf("invalid warmup %q: %w", fields[3], err)
	}
	reps, err := strconv.Atoi(fields[4])
	if err != nil {
		return serveRequest{}, false, fmt.Errorf("invalid reps %q: %w", fields[4], err)
	}
	decode, err := strconv.Atoi(fields[5])
	if err != nil {
		return serveRequest{}, false, fmt.Errorf("invalid decode %q: %w", fields[5], err)
	}
	var decodeGreedy, decodeOnce bool
	switch fields[6] {
	case "none":
		if decode != 0 {
			return serveRequest{}, false, errors.New("decode_mode none requires decode == 0")
		}
	case "fixed":
		if decode <= 0 {
			return serveRequest{}, false, errors.New("decode_mode fixed requires decode > 0")
		}
	case "fixed-once":
		if decode <= 0 {
			return serveRequest{}, false, errors.New("decode_mode fixed-once requires decode > 0")
		}
		decodeOnce = true
	case "greedy":
		if decode <= 0 {
			return serveRequest{}, false, errors.New("decode_mode greedy requires decode > 0")
		}
		decodeGreedy = true
	case "greedy-once":
		if decode <= 0 {
			return serveRequest{}, false, errors.New("decode_mode greedy-once requires decode > 0")
		}
		decodeGreedy = true
		decodeOnce = true
	default:
		return serveRequest{}, false, fmt.Errorf("unsupported decode_mode %q", fields[6])
	}
	if prompt <= 0 || prompt > maxPrompt || prompt > math.MaxInt32-64 {
		return serveRequest{}, false, fmt.Errorf("prompt %d out of range [1, %d]", prompt, maxPrompt)
	}
	if chunk <= 0 || chunk > maxChunk {
		return serveRequest{}, false, fmt.Errorf("chunk %d out of range [1, %d]", chunk, maxChunk)
	}
	if warmups < 0 || reps <= 0 {
		return serveRequest{}, false, fmt.Errorf("invalid warmup=%d reps=%d", warmups, reps)
	}
	if decode < 0 || decode > maxDecode || decode > math.MaxInt32-prompt {
		return serveRequest{}, false, fmt.Errorf("decode %d out of range [0, %d]", decode, maxDecode)
	}
	logits := fields[7]
	if logits == "-" {
		logits = ""
	}
	return serveRequest{
		tokens:       fields[0],
		prompt:       prompt,
		chunk:        chunk,
		warmups:      warmups,
		repetitions:  reps,
		decode:       decode,
		decodeGreedy: decodeGreedy,
		decodeOnce:   decodeOnce,
		logits:       logits,
	}, true, nil
}

func loadTokenPrefix(path string, prompt, decode int, decodeGreedy bool) ([]int32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	needTokens := prompt
	if !decodeGreedy {
		needTokens += decode
	}
	if len(data)%4 != 0 || len(data)/4 < needTokens {
		return nil, fmt.Errorf("token file has %d bytes, need at least %d aligned bytes", len(data), 4*needTokens)
	}
	tokens := make([]int32, needTokens)
	if err := binary.Read(bytes.NewReader(data[:4*needTokens]), binary.LittleEndian, tokens); err != nil {
		return nil, err
	}
	return tokens, nil
}
