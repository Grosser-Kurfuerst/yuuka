package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/yuuka-ai/yuuka/tokenizer"
)

// Freeze the complete source files that accompanied each user message.
const chatRevision = "4de81da80e9ecbf313b24ac3ccc117595b1350d4"

type chatTurn struct {
	text  string
	files []string
}

var chats = []struct {
	filename    string
	tokens      int
	hash        string
	first, last chatTurn
}{
	{filename: "chat-serving.i32", tokens: 39150, hash: "7961b3541a2681e1391cd4db1cecafd88e85d85885e18a39b33d1dcf71b75f46",
		first: chatTurn{text: "我们要排查长请求取消后 GPU 页是否能够归还。我先发服务端的实现，请等我补齐测试。", files: []string{
			"serving/manager.go",
			"serving/task.go",
			"serving/qwen4_test.go",
		}},
		last: chatTurn{text: "结合下面的测试，请沿着从 HTTP handler 到会话资源释放的路径，指出哪些行为已经有覆盖、哪些只能从代码推断。", files: []string{
			"cmd/yuuka-server/main.go",
			"serving/manager_test.go",
			"cmd/yuuka-server/main_test.go",
			"scheduler/scheduler_test.go",
			"serving/gpu_test.go",
			"memory/prefix_test.go",
		}},
	},
	{filename: "chat-handoff.i32", tokens: 85281, hash: "731c2a6b678a994c5109d93ce5644d2a904e9b9e80bf0fcf6777975e59cace93",
		first: chatTurn{text: "我在准备 Qwen prefill 的性能交接。我先给你之前的设计和测量，等我发完再整理。", files: []string{
			"docs/qwen3.8flash/prefill-optimization/roadmap.md",
			"docs/qwen3.8flash/prefill-optimization/p6a.md",
			"docs/qwen3.8flash/prefill-optimization/p6c.md",
		}},
		last: chatTurn{text: "补充最后一批实测记录和相关算子源码。请从中选出对长 prompt 最值得复测的改动，并给出与基线配对的测试方法。", files: []string{
			"docs/qwen3.8flash/prefill-optimization/p7.md",
			"kernels/hip/gemm/gemm_bf16_wmma.hip",
			"kernels/hip/gemm/mmq_gemm.hip",
		}},
	},
}

func (turn chatTurn) message() (tokenizer.Message, error) {
	var content strings.Builder
	content.WriteString(turn.text)
	for _, name := range turn.files {
		blob, err := readBlob(chatRevision, name)
		if err != nil {
			return tokenizer.Message{}, err
		}
		fmt.Fprintf(&content, "\n\n%s\n", name)
		content.Write(blob)
	}
	return tokenizer.Message{Role: "user", Content: content.String()}, nil
}

func generateChats(tok *tokenizer.Tokenizer, dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, chat := range chats {
		first, err := chat.first.message()
		if err != nil {
			return err
		}
		last, err := chat.last.message()
		if err != nil {
			return err
		}
		messages := []tokenizer.Message{first, {Role: "assistant", Content: "收到。请继续发对应的测试和记录。"}, last}
		rendered, err := tok.RenderChat(messages, tokenizer.ChatOptions{AddGenerationPrompt: true})
		if err != nil {
			return err
		}
		ids, err := tok.EncodePrompt(rendered)
		if err != nil {
			return err
		}
		if len(ids) != chat.tokens {
			return fmt.Errorf("%s has %d tokens, want %d", chat.filename, len(ids), chat.tokens)
		}
		raw, err := binary.Append(nil, binary.LittleEndian, ids)
		if err != nil {
			return err
		}
		if err := verifyHash(chat.filename, raw, chat.hash); err != nil {
			return err
		}
		path := filepath.Join(dir, chat.filename)
		if err := os.WriteFile(path, raw, 0o644); err != nil {
			return err
		}
		fmt.Printf("%s  %s\n", chat.hash, path)
	}
	return nil
}
