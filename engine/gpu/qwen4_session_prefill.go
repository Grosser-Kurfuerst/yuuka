//go:build hip && linux

package gpu

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/yuuka-ai/yuuka/backend/hip"
)

const (
	qwen4PLEParallelMinRows = 128
	qwen4PLEWorkers         = 8
)

type qwen4PLEGatherScratch struct {
	prev   []int32
	rowIDs []uint64
	err    error
}

func (s *Qwen4Session) closePrefillPlans() error {
	var err error
	for _, plan := range s.prefillPlans {
		err = errors.Join(err, plan.Close())
	}
	s.prefillPlans = nil
	err = errors.Join(err, s.logitsPlan.Close())
	s.logitsPlan, s.logitsRows = nil, 0
	return err
}

func (s *Qwen4Session) syncPrefillPlans() error {
	if s.prefillGen == s.model.prefillGen {
		return nil
	}
	s.prefillGen = s.model.prefillGen
	return s.closePrefillPlans()
}

func (s *Qwen4Session) prefillPlan(n int, mode prefillOutput) (*hip.Plan, error) {
	if mode == prefillAllLogits && n == s.logitsRows {
		return s.logitsPlan, nil
	}
	if mode == prefillLastLogit && s.prefillPlans[n] != nil {
		return s.prefillPlans[n], nil
	}
	p, err := s.model.buildPrefillPlan(s, n, mode)
	if err != nil {
		return nil, fmt.Errorf("gpu: build qwen4exp prefill plan for %d rows: %w", n, err)
	}
	if mode == prefillAllLogits {
		if err := s.logitsPlan.Close(); err != nil {
			return nil, errors.Join(err, p.Close())
		}
		s.logitsPlan, s.logitsRows = p, n
	} else {
		if s.prefillPlans == nil {
			s.prefillPlans = make(map[int]*hip.Plan)
		}
		s.prefillPlans[n] = p
	}
	return p, nil
}

func (s *Qwen4Session) stagePLEBatch(tokens []int32) ([]int32, error) {
	if len(s.pleRowIDs) == 0 {
		return nil, nil
	}
	m := s.model
	rowSize := len(s.pleRowIDs) * int(m.pleRowBytes)
	size := len(tokens) * rowSize
	if len(s.pleStageHost) < size {
		s.pleStageHost = make([]byte, size)
	}
	dst := s.pleStageHost[:size]
	prev, err := s.gatherPLEBatch(dst, tokens, rowSize)
	if err != nil {
		return nil, err
	}
	return prev, m.device.Upload(m.prefill.pleStaged, dst)
}

func (m *Qwen4Model) gatherPLERange(dst []byte, tokens []int32, rowSize int, prev []int32, rowIDs []uint64) error {
	for row, token := range tokens {
		if err := m.packPLERows(dst[row*rowSize:(row+1)*rowSize], token, prev, rowIDs); err != nil {
			return err
		}
		copy(prev, prev[1:])
		prev[len(prev)-1] = token
	}
	return nil
}

// gatherPLEBatch requires the model lock. The returned history remains valid
// until the next gather. Only runChunk commits it to the session.
func (s *Qwen4Session) gatherPLEBatch(dst []byte, tokens []int32, rowSize int) ([]int32, error) {
	m := s.model
	if len(tokens) < qwen4PLEParallelMinRows {
		prev := slices.Clone(s.plePrev)
		if err := m.gatherPLERange(dst, tokens, rowSize, prev, s.pleRowIDs); err != nil {
			return nil, err
		}
		return prev, nil
	}
	if m.pleReadAdvice != nil {
		if err := m.pleReadAdvice.AdviseRandomRead(); err != nil {
			return nil, err
		}
		m.pleReadAdvice = nil
	}
	if s.pleGatherScratch == nil {
		s.pleGatherScratch = make([]qwen4PLEGatherScratch, qwen4PLEWorkers)
		for i := range s.pleGatherScratch {
			s.pleGatherScratch[i].prev = make([]int32, len(s.plePrev))
			s.pleGatherScratch[i].rowIDs = make([]uint64, len(s.pleRowIDs))
		}
	}

	var wg sync.WaitGroup
	wg.Add(qwen4PLEWorkers)
	for i := range s.pleGatherScratch {
		worker := &s.pleGatherScratch[i]
		go func() {
			defer wg.Done()
			begin := i * len(tokens) / qwen4PLEWorkers
			end := (i + 1) * len(tokens) / qwen4PLEWorkers
			// HashRows handles EOS and sequence start from the raw history.
			take := min(begin, len(worker.prev))
			cut := len(worker.prev) - take
			copy(worker.prev[:cut], s.plePrev[take:])
			copy(worker.prev[cut:], tokens[begin-take:begin])
			worker.err = m.gatherPLERange(dst[begin*rowSize:end*rowSize], tokens[begin:end], rowSize,
				worker.prev, worker.rowIDs)
		}()
	}
	wg.Wait()
	for i := range s.pleGatherScratch {
		if err := s.pleGatherScratch[i].err; err != nil {
			return nil, err
		}
	}
	return s.pleGatherScratch[qwen4PLEWorkers-1].prev, nil
}

// runChunk requires the model lock and validated tokens. Recurrent and paged
// state can change once the plan is submitted, so a failed step needs recovery.
func (s *Qwen4Session) runChunk(tokens []int32, mode prefillOutput, final, profile bool) ([]hip.OpTime, error) {
	if len(tokens) == 1 {
		return s.runStep(tokens[0], s.plan, final, profile)
	}
	m := s.model
	p, err := s.prefillPlan(len(tokens), mode)
	if err != nil {
		return nil, err
	}
	prev, err := s.stagePLEBatch(tokens)
	if err != nil {
		return nil, err
	}
	if err := m.device.UploadInt32(m.prefill.tokens, tokens); err != nil {
		return nil, err
	}
	var times []hip.OpTime
	if profile {
		times, err = p.ExecuteProfiled(m.stream, 0, uint32(s.position), final, m.event)
	} else {
		err = p.Execute(m.stream, 0, uint32(s.position), final, m.event)
	}
	if err == nil {
		err = m.event.Wait()
	}
	if err != nil {
		s.failed = errors.Join(err, m.stream.Synchronize())
		return nil, s.failed
	}
	s.position += len(tokens)
	copy(s.plePrev, prev)
	return times, nil
}

// Prefill processes prompt chunks. When final is false it advances state and
// returns no logits. A final call returns the session-owned last-token logits.
func (s *Qwen4Session) Prefill(tokens []int32, final bool) ([]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	for len(tokens) > 0 {
		n := min(m.prefillRows, len(tokens))
		last := final && n == len(tokens)
		if _, err := s.runChunk(tokens[:n], prefillLastLogit, last, false); err != nil {
			return nil, err
		}
		if last && n > 1 {
			if err := m.device.DownloadFloats(s.logits, m.act.logits); err != nil {
				s.failed = err
				return nil, err
			}
		}
		tokens = tokens[n:]
	}
	if !final {
		return nil, nil
	}
	return s.logits, nil
}

// PrefillLogits processes the tokens in bounded batches and returns independent
// logit rows for each position.
func (s *Qwen4Session) PrefillLogits(tokens []int32) ([][]float32, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	result := make([][]float32, len(tokens))
	width := int(m.config.VocabSize)
	for i := 0; i < len(tokens); {
		n := min(m.prefillRows, maxSpecDraft, len(tokens)-i)
		if _, err := s.runChunk(tokens[i:i+n], prefillAllLogits, true, false); err != nil {
			return nil, err
		}
		if n == 1 {
			result[i] = slices.Clone(s.logits)
		} else {
			for j := range n {
				row := make([]float32, width)
				if err := m.device.DownloadFloatsAt(row, m.specLogits, uint64(j*width)*4); err != nil {
					s.failed = err
					return nil, err
				}
				result[i+j] = row
			}
		}
		i += n
	}
	return result, nil
}

// ProfileChunk advances one prompt chunk and returns device operation timings.
func (s *Qwen4Session) ProfileChunk(tokens []int32, final bool) ([]hip.OpTime, error) {
	m := s.model
	m.stepMu.Lock()
	defer m.stepMu.Unlock()
	if err := s.checkTokens(tokens); err != nil {
		return nil, err
	}
	if len(tokens) > m.prefillRows {
		return nil, fmt.Errorf("gpu: qwen4exp profile requires at most %d prompt rows", m.prefillRows)
	}
	if err := s.syncPrefillPlans(); err != nil {
		return nil, err
	}
	return s.runChunk(tokens, prefillLastLogit, final, true)
}
