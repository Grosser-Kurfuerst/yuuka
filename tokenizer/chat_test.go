package tokenizer

import "testing"

func TestFlashNextChatThinking(t *testing.T) {
	tok := &Tokenizer{template: "<|im_start|> preserve_thinking reasoning_effort"}
	messages := []Message{
		{Role: "system", Content: "System prompt"},
		{Role: "user", Content: "First"},
		{Role: "assistant", Content: "<think>Old reasoning</think>\n\nOld answer"},
		{Role: "user", Content: "Second"},
		{Role: "assistant", Content: "New answer", Reasoning: "New reasoning"},
	}
	const turns = "<|im_start|>user\nFirst<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\nOld reasoning\n</think>\n\nOld answer<|im_end|>\n" +
		"<|im_start|>user\nSecond<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\nNew reasoning\n</think>\n\nNew answer<|im_end|>\n"
	const instruction = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
	const systemStart = "<|im_start|>system\n"
	const assistantStart = "<|im_start|>assistant\n<think>\n"
	for _, tc := range []struct {
		name     string
		thinking bool
		want     string
	}{
		{"enabled", true, systemStart + instruction + "\n\nSystem prompt<|im_end|>\n" + turns + assistantStart},
		{"disabled", false, systemStart + "System prompt<|im_end|>\n" + turns + assistantStart + "\n</think>\n\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tok.RenderChat(messages, ChatOptions{AddGenerationPrompt: true, EnableThinking: tc.thinking})
			if err != nil || got != tc.want {
				t.Fatalf("got %q, want %q, error %v", got, tc.want, err)
			}
		})
	}

	got, err := tok.RenderChat(messages[1:], ChatOptions{EnableThinking: true})
	want := systemStart + instruction + "<|im_end|>\n" + turns
	if err != nil || got != want {
		t.Fatalf("without system message: got %q, want %q, error %v", got, want, err)
	}

	got, err = tok.RenderChat(messages[1:], ChatOptions{})
	if err != nil || got != turns {
		t.Fatalf("without system message or thinking: got %q, want %q, error %v", got, turns, err)
	}
}

func TestQwen35ChatKeepsExistingThinkingRules(t *testing.T) {
	tok := &Tokenizer{template: "<|im_start|>"}
	messages := []Message{
		{Role: "user", Content: "First"},
		{Role: "assistant", Content: "Old answer", Reasoning: "Old reasoning"},
		{Role: "user", Content: "Second"},
		{Role: "assistant", Content: "New answer", Reasoning: "New reasoning"},
	}
	const want = "<|im_start|>user\nFirst<|im_end|>\n" +
		"<|im_start|>assistant\nOld answer<|im_end|>\n" +
		"<|im_start|>user\nSecond<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\nNew reasoning\n</think>\n\nNew answer<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n"
	got, err := tok.RenderChat(messages, ChatOptions{AddGenerationPrompt: true, EnableThinking: true})
	if err != nil || got != want {
		t.Fatalf("got %q, want %q, error %v", got, want, err)
	}
}
