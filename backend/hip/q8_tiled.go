//go:build hip && linux

package hip

import (
	"errors"
	"fmt"
)

// Tiled Q8 activation layout constants shared with the C ABI. One tile covers
// 16 tokens and one 32-value K block: two 256-byte WMMA-fragment halves for
// the 16 tokens followed by 16 FP32 token scales.
const (
	Q8TiledTokens      = 16
	Q8TiledBytes       = 576
	Q8TiledScaleOffset = 512
)

// Q8TiledLayoutBytes returns the byte size of a [rows, width] tiled Q8
// activation buffer. width must be a positive multiple of 32.
func Q8TiledLayoutBytes(rows, width int64) (uint64, error) {
	if rows <= 0 || width <= 0 {
		return 0, errors.New("hip: tiled Q8 dimensions must be positive")
	}
	if width%32 != 0 {
		return 0, fmt.Errorf("hip: tiled Q8 width %d is not a multiple of 32", width)
	}
	tiles := uint64(rows) / Q8TiledTokens
	if uint64(rows)%Q8TiledTokens != 0 {
		tiles++
	}
	return tiles * uint64(width/32) * Q8TiledBytes, nil
}
