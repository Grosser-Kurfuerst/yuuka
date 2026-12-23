# Qwen hybrid cache operations for segmented prefill

**Status — proposed experimental Go interface.** This plan covers phase two of direct-session cache experiments on Linux HIP. It adds no runtime behavior. Keep the original `8d76d5e2` checkout, HIP ABI 34 library and verification tools intact.

**Phase-two baseline.** Use the runtime code at `6297d41` ([HIP ABI 50](../../backend/hip/bridge/yuuka_hip.h#L15)). Start in a separate worktree containing this plan revision and verify that only documentation differs from the baseline before implementation. Use a separate build directory and Go workspace. Rebuild the matching HIP library, check the loaded path and runtime ABI against the header and run the ABI smoke test. Record the actual revision, binary and library hashes, build options and device. Before testing assembly on hardware, repeat exact prefill, segmented continuation, checkpoint and prefix-cache checks on the new build. Start at 256 and 4,096 input tokens on 4B and repeat the applicable checks before expanding coverage.

The current contracts live in [architecture](../architecture.md#73-kv-cache-summary), [serving](../serving.md#7-paged-kv-cache) and [testing](../testing.md). Update the owning documents and tests when implementing an API or changing ownership rules. This proposal does not change the serving scheduler, prefix matching, HTTP API, model format, or C ABI.

## 1. Scope and existing behavior

A caller may have a trusted prefix, a contiguous block computed under a different prefix, and a short leading window it wants to compute again. The experiment needs to keep the newly computed window KV, copy the remaining KV into its target positions, and resume from the **source block's** recurrent and convolution state. That combination can change the answer even when the block tokens are identical. It is an approximate operation.

Start with text-only `qwen35` and `qwen35moe`, F16 KV, FP32 recurrent and convolution state, a single direct request at a time and graph capture disabled. Test Qwen3.5-4B Q4_K_M first, then Qwen3.6-35B-A3B Q4_K_M. Reject unsupported architectures, KV types, position schemes, speculative execution and graph sessions explicitly. Do not expose approximate state to the serving prefix cache. No new HIP kernel is required to start.

Check both graph enablement and an installed graph before capture or append. Checking `GraphActive()` alone misses the period before the first replay. Keep speculative verification and cache operations mutually exclusive within a session. Reject capture and append after speculative verification, and reject `PrefillLogits` after entering the cache path. Enforce both call orders before submitting work. Do not use the current cursor alone as proof of compatibility.

| Required operation | Existing building block | Proposed addition |
| --- | --- | --- |
| Read, copy and splice logical KV spans | [Model.CopyBlock](../../engine/gpu/model.go) copies one complete physical page for every full-attention layer | A checked row-range planner, an internal reader/writer and an owned tail handle |
| Relocate stored keys | [Prefill](../../engine/gpu/plan_prefill.go) rotates K before it enters the pool. [Session.SetPosition](../../engine/gpu/session.go) only changes the cursor | Apply signed relative RoPE to the copied part of K |
| Retain an exact checkpoint or independent block | [memory.Table](../../memory/memory.go), `Model.NewSession` and `Session.Snapshot` | Preserve the exact checkpoint path. Capture an immutable block ending at the current cursor |
| Combine KV and terminal state | `Session.Restore` writes convolution and recurrent buffers only | Append an unrecomputed tail and install its source state as one checked operation |

The caller owns token identity, source selection, permissions, expiry, reuse policy, window choice, response scoring and fallback. The engine owns page addressing, numeric operations, validation of physical compatibility and resource release. Raw page IDs and device pointers do not cross the new interface.

## 2. Proposed Go surface

The following signatures describe new methods in [engine/gpu](../../engine/gpu/). `CacheTail` is opaque, pointer-only and bound to a single live model instance. `CacheUsage` reports resident storage. `CopyStats` reports completed work and scratch use, including partial work on error.

```go
type CacheUsage struct {
    Tokens, Pages int
    KVBytes, StateBytes uint64
}

type CopyStats struct {
    Rows, Shift int
    Copies, Synchronizations uint64
    DeviceBytes, DownloadBytes, UploadBytes uint64
    HostScratchPeak, DeviceScratchPeak uint64
}

func (s *Session) CaptureTail(ctx context.Context, start int) (*CacheTail, CopyStats, error)
func (b *CacheTail) Usage() (CacheUsage, error)
func (b *CacheTail) Close() error
func (s *Session) AppendTail(ctx context.Context, b *CacheTail, skip int) (CopyStats, error)
```

Use the existing `Session.Prefill` to compute or replace the leading window in a fresh destination. A single append writes only the remaining range. Keep raw F16 range reads and writes internal for the copy path and package tests. The first iteration has no public arbitrary overwrite, partial recurrent-state import, global handle registry or per-token checkpoint API.

### 2.1 Exact checkpoint and independent capture

An exact checkpoint remains a caller-owned tuple of matching KV pages, absolute cursor, and the byte string from `Snapshot` taken at that cursor. The caller also binds model identity and exact token prefix. Retain completed pages, copy a partial last page privately before further writes and keep the matching state immutable. For each restore, retain the full pages again and make a private partial page, reserve the rest of the request, then call `NewSession` at the saved position. `Table.Share` **consumes previously retained references**. It does not retain them. Close the session before releasing its table. Never use `Snapshot` alone to restore a prefix.

`CaptureTail(ctx, start)` captures `[start, s.Position())` and the state at that exact end, before any query or generation. The caller must stop the source at that boundary. A later state cannot be rewound to an arbitrary earlier end. An independently computed block starts at position zero. A source with preceding context retains its original absolute start even after the copy.

- Require a usable session, the model's own allocator and a valid nonempty range. Capture from an already assembled session is allowed for consecutive operations. Such a capture inherits the caller's approximate lineage. An exact prefix must come from an independently trusted path.
- For the first implementation, allocate a private compact table of `ceil(length / blockSize)` pages and copy just the selected K and V rows to logical slot zero **without rotation**. Keep the original position as metadata. Copy the terminal state into owned host storage. No earlier tokens, padding or future query rows are valid input. Release the original session and its table independently.
- Allocate outside the model execution lock. Attempt capture only while the source is exclusively held and no operation can advance, reset, close or evict it. Publish the handle only after the state and all page copies have succeeded and completed. On failure return no handle and release all provisional allocations after draining queued work.
- This deliberately charges an extra KV copy and allows repeated assembly without aliases or source rewind restrictions. Measure that copy, including peak overlap with the live source. Do not quietly count it as free historical state. Consider retaining immutable whole pages later only with a proven lifetime and copy-on-write contract.

### 2.2 Append contract

Let `a` be the original absolute start of the captured block, `n` its length, `w = skip`, and `d` the destination position on entry. The caller has already computed the target prefix of length `t` and exactly the first `w` block tokens there. Thus `d = t + w`. Verify that the intended source and target token sequences match before submitting the operation.

| Quantity | Value |
| --- | --- |
| Preconditions | `0 <= w < n`, `d >= w`, `n - w <= capacity - d` |
| Source access in compact storage | `[w, n)` |
| Original positions represented by these keys | `[a + w, a + n)` |
| Destination writes | `[d, d + n - w)` |
| Signed position shift | `d - (a + w) = t - a` |
| Successful exit position | `d + n - w = t + n` |

For `w = 0` the operation copies the whole block. For a fully recomputed block or an empty block the caller keeps the exact forward state and omits the append. Reject an empty capture, a negative index or an append with `skip >= n`. No zero-byte HIP transfers are issued.

1. Validate the handle, geometry, position, table mapping, page ownership and capacity before any destination write. Reject a closed handle, a different model instance even with matching dimensions, bad context, aliasing, duplicate writable pages and any shared page touched by the write. Keep the existing prefix and the newly computed window intact.
2. Copy the planned rows for every full-attention layer. Correct only the rotating dimensions of K. Wait for completion before reusing scratch or installing state.
3. Install all source convolution and recurrent bytes, replacing the temporary state produced by the leading window. Advance the cursor only after both tracks succeed. Do not sample stale session logits. The operation returns no logits.
4. For a nonempty query, submit `Prefill(query, true)` once at the resulting cursor. The existing prefill path handles chunks. Copy the first logits before any further call can reuse the buffer. Generate with the same stopping rule as the exact reference.

**Worked example.** With a 16-token page, take a block of 38 tokens captured at absolute position 23. Recompute its first 16 tokens after a 10-token target prefix. Copy compact slots `[16,38)`, originally `[39,61)`, to `[26,48)`. Rotate by −13 and resume at 48. With an independently built source at zero the shift is +10, the destination and query positions are unchanged. Neither calculation adds the window twice.

## 3. Implementation details and failure boundaries

### Page planning and ownership

Build a pure Go range planner with no HIP dependency and test it under ordinary `go test`. Use the model block size, never a hard-coded row count. Resolve both logical positions through their tables. Each run is bounded by the remaining count and the rows left in both pages. Coalesce adjacent runs only when both physical byte ranges are contiguous. For F16, one K or V row occupies `KVHeadCount * HeadDim * 2` bytes. Offset within each layer pool is `(blockID * blockSize + inPage) * rowBytes`. Check integer overflow, pool bounds and mapped lengths before converting to unsigned device offsets. Report logical rows once, physical bytes across all layers and both pools.

The destination table is fully reserved before `NewSession` uploads it. Retain the uploaded block IDs on the host and check the mapped range against them before capture or append. A checkpoint may share read-only full prefix pages. Its writable boundary and suffix must be private before binding. If a shared page would be written, prepare a fresh private table and recreate the session from a trusted checkpoint. Never patch the host table behind the live device table. Both K and V use the same page map. A moved K cannot share just the V page. Do not use `SplitPrefix` to mutate a live session mapping.

A handle owns its compact table and state until `Close`. No session owns the caller's request table. Serialize handle usage and release. `Close` is idempotent, invalidates the handle and releases each owned reference exactly once. Extend the model's existing close guard to reject close while captures are live, including a capture whose source session is already closed. Track handle lifetime separately from session counts. `Usage` after release fails. Charge full allocated pages, including tail slack, plus the actual snapshot byte length. Do not add these resident bytes twice to the already reserved device pool when computing physical peak memory.

Size `Options.Blocks` for the peak number of distinct physical pages held concurrently. During capture the entire source reservation remains live while the compact copy needs `ceil(n / blockSize)` additional free pages. Include other live handles, checkpoints, private boundary pages and destination reservations where their lifetimes overlap. Count shared pages once. Recalculate capacity-dependent scratch with the selected pool size. Keep the caller's resident-cache limit separate from pool size and total process memory.

### Signed RoPE and transfers

Use [the CPU text rotation](../../backend/cpu/math.go) as a reference for split-half ordering. For each KV head and `0 <= i < RoPEDim/2` use the pair `(i, i + RoPEDim/2)` and the angle `shift * base^(-2*i/RoPEDim)`. Read the model's actual rotation dimension and frequency base. The input K is already rotated. A shift of zero copies all bytes unchanged. Otherwise convert only the affected F16 pairs to FP32, rotate, then convert back once. Preserve every V bit and every unrotated K bit. Reject non-finite rotation results including F16 overflow. Cache sine and cosine values per geometry and displacement within a call.

The initial path uses [Device.CopyBuffer, Download and Upload](../../backend/hip/hip_device.go). Range copies use byte offsets. Host byte transfers start at offset zero. Gather a bounded tile of K into device scratch, drain the stream, download, rotate on the host, upload and scatter. Copy V and unshifted K directly on the device. Reuse scratch only after the prior consumer has completed. Bound scratch by the configured tile size, record its byte peak and keep Go memory out of asynchronous HIP operations. No per-token cgo dispatch or host read of the entire pool.

### Serialization and errors

Use one exclusive owner per session, handle and table during a call. Serialize model stream operations with `stepMu`. Keep allocator eviction callbacks outside that lock. Change the currently unlocked [Restore](../../engine/gpu/session.go#L492) to acquire `stepMu` and call a private `restoreLocked` helper. [NewSession](../../engine/gpu/session.go#L135) already holds the lock. Call the helper directly there and in the locked part of `AppendTail`. Apply the same rule to private snapshot and copy helpers. Never call a locking `Snapshot`, `CopyBlock` or `Close` from inside that critical section.

Check cancellation before allocating, before writing and between bounded tiles or layers. Drain submitted work even when cancelled. Classify errors by what may have reached the device.

| Condition | Required behavior |
| --- | --- |
| Rejected before a destination write, with no work pending | Keep the destination usable. A failed capture publishes no handle. After a successful drain, release its provisional resources and leave the source intact |
| A write to the destination session may have started and the drain succeeded | Store a permanent session error separate from `graphFailure`, which [Reset clears](../../engine/gpu/session.go#L550). This includes partial state uploads. Allow cleanup only. Close the session before releasing its table and recover in a new session |
| Drain failed, including during capture or cancellation | Completion is unknown. Mark the model failed before releasing `stepMu`. Reject new sessions, all further execution on existing sessions, copies and cache operations across the model. Stop the worker. Keep potentially in-flight pages and buffers out of normal cleanup and allocator reuse until device teardown |

Model failure takes precedence over any session error, even if no destination write was attempted. Check the stored errors at every execution and mutation entry point, including `Reset`, `Restore`, `SetPosition`, `PrefillLogits`, `Snapshot`, capture, append, trace and profiling. A model failure also rules out ordinary handle or session cleanup that would free in-flight storage. Use the worker termination path in that case. Join safe cleanup errors with the original error. Record the operation, layer, range, shift, submitted bytes and failure stage without prompt text. Never classify an execution failure as a cache miss.

## 4. Delivery and verification

| Step | Proposed changes | Required evidence |
| --- | --- | --- |
| 1. Addressing and rotation | Untagged helpers and tests for run planning and signed text rotation | Table-driven tests and a flat independent oracle, including discontiguous pages and unchanged guard bytes |
| 2. Capture and assembly | HIP-only methods in `engine/gpu`, allocator-backed handle, private transfer helpers and model close guard | Repeated capture, append and release, exact checkpoint regressions, failure injection and pre/post allocator counts |
| 3. Model checks | Opt-in tests for both architectures with the same GGUF and F16 format on CPU and HIP | One deletion and one independent insertion first, then all boundary cases below. Record unsupported cases and skips |
| 4. Cost diagnostics | Caller-side timed runs and a separate diagnostic pass reporting transfers | Record the baseline and decide on the implementation before the formal paired run |

Estimated size is several hundred lines for the engine primitives and a comparable test suite. Re-estimate after the two model examples. The estimate excludes new HIP kernels and service integration.

**Independent CPU reference.** Implement a test-only helper in `_test.go` using [qwen35.State](../../model/qwen35/state.go), its KV pool and [cpu.ApplyRoPE](../../backend/cpu/math.go#L45). Build the source and window by CPU forward passes. Copy rows one logical position at a time, rotate only K, restore the source terminal state and set the final cursor. Keep this reference independent of the GPU range planner and rotation helper. No public CPU capture API is needed.

**Required fixtures**

- Exercise page sizes 4 and 16, offsets at `0, 1, B-1, B, B+1` for page size `B`, both signs and zero shift, unequal source and destination alignment, a one-row copy, exact capacity and one-row overflow. Test windows 0, 16, 38, 64, a full window bypass and an empty block bypass. Compare independent source and destination page permutations. Check reads and writes across page boundaries and layer indices that skip recurrent layers.
- Use the same previously rotated F16 rows on both sides of the operator comparison. Test analytic basis vectors, signed round trips and an independent FP32 reference. Freeze the error bound on held-out calibration rows before the paired workload. Check unchanged bytes exactly, including the target window, source rows and guard regions. Never infer assembly correctness from matching generated tokens alone.
- Capture before the query, close the source, reuse the same handle twice, change the temporary window state and verify the final snapshot still equals the captured terminal state byte for byte. Check the exit position, subsequent KV and state, first-step finite logits, greedy output, stop reason and candidate ordering. Compare assembled runs with the **same assembly** on CPU. Report any difference from full recomputation as an experimental outcome. Keep the operator tolerance fixed.
- For exact recovery compare against two fresh continuations with identical segment and chunk boundaries. Check a separate fresh full prompt. Replay a divergent full prompt independently before classifying a native segmentation difference. Calibrate CPU/GPU tolerances per model and configuration. Stop on unexplained differences, failed recovery or changed decisions. Preserve the existing [test requirements](../testing.md).
- Test exact page availability and one page short, pre-write cancellation, closed and foreign handles, shared destination pages, unsupported dtypes, graph enablement before first capture and both speculative call orders. Check reference counts and the model close guard after recoverable failures.
- Inject partial writes with a successful drain. Verify that reset, restore and cursor changes cannot revive the session and a fresh session still works. Inject a failed drain in both capture and append. Verify rejection on a second live session and on new session creation, no further submissions, no reuse of affected allocations and worker termination. Exercise restoration during session construction under a timeout to catch lock recursion.

Run the applicable CPU tests and HIP-tagged tests separately, including existing session, snapshot, prefix and serving regressions. Report the exact commands, model revision, runtime, hardware and skips.

**Performance decision.** Use 4,096, 8,192 and 16,384 block tokens, reporting total input length separately. Warm up and time three matched rounds per case. Measure elapsed copy and rotation time divided by the same round's exact restore and recomputation time up to the end of the block. Exclude the query and generation from both. Include synchronization and report the median ratio. Separately report capture cost, reuse count, copy calls, transferred bytes, host conversion, device waits and peak scratch. The diagnostic ratio includes only copy and rotation within `AppendTail` in its numerator. Charge each `CaptureTail` once to its build in the end-to-end batch, even when the handle is never used. Do not sum overlapping timers or subtract estimated overhead from real request cost.

At a median ratio of 20% or above, or if measured transfer cost can reverse the savings decision, first measure coalescing, table reuse for rotation and host parallelism. Retest the same cases. If the problem persists, review a dedicated paged copy and rotation kernel separately. This trigger authorizes no ABI or kernel change. Freeze the selected path and repeat correctness and affected timings after any implementation change.
