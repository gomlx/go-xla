## Next

- 2026-12-31:
  - `pjrt`:
    - Fixed `Buffer.UnsafePointer` and `Buffer.Data` returning before the buffer is ready (e.g., right after `Buffer.CopyToDevice`): they now wait for `PJRT_Buffer_ReadyEvent`, and return the error of the operation that produced the buffer, if any.

## v0.4.50 - 2026-12-31

## v0.4.49 - 2026-12-30

## Next

- 2026-12-30:
  - `pjrt`:
    - Fixed C heap memory leaks in `NamedValuesMap` conversion (`mallocArrayPJRT_NamedValue`, `destroyPJRT_NamedValue`) and `newClient`: assign `C.PJRT_NamedValue_STRUCT_SIZE` directly instead of allocating an unfreed placeholder struct, allocate `cValue.name` only after the value type switch succeeds, free `cValue.name` in `destroyPJRT_NamedValue`, and defer `destroyPJRT_NamedValue` on `create_options` in `newClient`.

## v0.4.48 - 2026-12-29

## v0.4.47 - 2026-12-28

## v0.4.46 - 2026-12-26

## Next

- 2026-12-23:
  - `stablehlo`, `compute/xla`:
    - Added `(*stablehlo.Function).CustomCall` and `stablehlo.CustomCall` (with `CustomCallConfig`, and the `CustomCallAPIVersionOriginal`, `CustomCallAPIVersionStatusReturningUnified` and `CustomCallAPIVersionTypedFFI` constants) supporting API versions 1–4, zero-operand calls (via `(*Function).CustomCall`), string or MLIR dictionary `backend_config`, operand/result layouts, `output_operand_aliases`, `has_side_effect`, and extra MLIR attributes.
    - Custom calls are validated when built: nil operands, invalid output shapes, layouts set for only one of the operands and the results or that are not permutations of the axes, and aliases with different shapes or sharing an output now return an error (most of these used to panic, or to emit StableHLO that fails to compile).
    - `stablehlo.CustomCallV2` now delegates to `stablehlo.CustomCall`: it emits the same StableHLO, with the validation above.
    - Added `(*Function).CustomCall` (with `CustomCallSpec` and the `CustomCallAPIVersion*` constants; dynamic output shapes are rejected) and `(*Backend).PlatformName` to `compute/xla`.

- 2026-12-18:
  - `stablehlo`, `compute/xla`:
    - Fixed parent-scope SSA capture inside closures (`While`, `If`, `Sort`, `Reduce`, `Scatter`, `AllReduce`, and dynamic ops):
      - `stablehlo`: Updated `(*Function).binaryOp`, `(*Function).unaryOp`, `(*Function).ReturnWithAttributes`, `DynamicReshape`, `DynamicBroadcastInDim`, `DynamicIota`, and closure-taking ops (`While`, `If`, `Sort`, `MultiReduce`, `MultiScatter`, `MultiReduceWindow`, `SelectAndScatter`, `AllReduce`) to accept ancestor-scope operands instead of requiring strict `fn` equality. Added `(*Value).Function()`, preserved `stmt`/`outputIndex` in `UseParentValue`, and disambiguated closure input SSA names in `NamedInputWithShardingAndAttributes` when they would shadow an ancestor input.
      - `compute/xla`: Imported ancestor-scope values into the target `Function` via `UseParentValue` inside `(*Function).verifyAndCastValues`, moved `broadcastForBinaryOps` onto `*Function` (and regenerated `gen_binary_ops.go`) so parent-only ops and broadcasts emit inside the closure rather than hoisting into the parent, and enabled `OpTypeCall`, `OpTypeIf`, `OpTypeSort`, and `OpTypeWhile` in `Capabilities`.

## v0.4.45 - 2026-12-17

## v0.4.44 - 2026-12-15

## v0.4.43 - 2026-12-14

## Unreleased

- 2026-12-14:
  - `stablehlo`, `compute/xla`:
    - Added optional MLIR `loc("...")` emission on `stablehlo.Statement` (`Builder.SetLocation`/`Location`).
    - Implemented experimental `Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}` (forwarding annotations as StableHLO `loc("...")`) and `profile.BackendProfiler` (`Capabilities.Profiling`: `Annotations`, `RuntimeToggle`, `OpTimers`, `Timeline`), recording execution spans and compiled temporary device memory stats. Verified with `backendtest.TestProfiling`.

## v0.4.42 - 2026-12-13

## v0.4.41 - 2026-12-07

## v0.4.40 - 2026-12-06

## Unreleased

- 2026-12-06:
  - `compute/xla`:
    - Scoped `cacheReductions`, `cacheSelections`, and `cacheArgMinMax` keys by `*stablehlo.Function` (`builder.go`, `ops_reduce.go`) so reductions and argmin/argmax inside non-main functions or closures create closures owned by their enclosing StableHLO function instead of reusing `main`'s cached closures.

## v0.4.39 - 2026-12-05

## v0.4.38 - 2026-12-04

## v0.4.37 - 2026-12-01

- 2026/12/01
  - Updated `FusedLayerNorm` stub to the `compute.FusedLayerNormConfig` signature (`compute/xla/fused_ops.go`) and bumped `github.com/gomlx/compute` dependency.

## v0.4.36 - 2026-11-29

## v0.4.35 - 2026/11/28

## v0.4.34 - 2026/11/24

## v0.4.33 - 2026/11/21

- 2026/11/20
  - Implemented safe concurrent backend finalization and deterministic pre-client native teardown across `pjrt` and `compute/xla`:
    - `pjrt` (`clients.go`, `devices.go`, `buffers*.go`, `executables.go`, `loadedexecutables.go`, `compile.go`): Added `xsync.Lifecycle` on `clientC` so `Client.Destroy()` waits for all in-flight compilations, executions, and host/device transfers, tracks live detached `*loadedExecutableC` wrappers and `*bufferWrapper` instances (via a 32-shard zero-alloc intrusive doubly-linked list without preventing Go GC of `*Buffer`/`*LoadedExecutable`), destroys all tracked executables and buffers **before** `PJRT_Client_Destroy`, defers `AlignedFree` of shared host memory to `Buffer.Destroy()`/GC cleanup, and returns `compute.ErrBackendFinalized` on post-destroy calls.
    - `compute/xla` (`backend.go`, `executable.go`, `xla_test.go`): Added `xsync.Lifecycle` on `Backend` and `Executable`, made `Buffer.Finalize()` and `Executable.Finalize()` idempotent/safe after `Backend.Finalize()`, and added `backendtest.TestFinalize` + `pjrt.TestClientDestroyDrainsBuffersAndExecutables` tests.

## v0.4.32 - 2026/11/19

## v0.4.31 - 2026/11/17

- 2026/11/17
  - Updated `RNGBitGenerator(state, shape, algorithm)` (`compute/xla/ops.go`, `compute/xla/capabilities.go`) for the redesigned `compute.RNGAlgorithm` API: supports `RNGDefault` (resolved to `RNGPhilox`), `RNGPhilox` (`[3]uint64`), and `RNGThreeFry` (`[2]uint64`), validates shapes via `shapeinference.RNGBitGenerator`, and returns `compute.ErrNotImplemented` for unsupported algorithms.
  - Updated `FusedOps.QuantizedEmbeddingLookup` stub to `QuantizedGather(x, indices, xQuantization)` (`compute/xla/fused_ops.go`), updated `Slice`/`Gather` comments (`compute/xla/ops.go`), and bumped `github.com/gomlx/compute` dependency.

- 2026/11/16
  - Fixed `broadcastShapeForBinaryOps` (`compute/xla/builder.go`) when broadcasting a static unit dimension (`1`) with a zero-length dimension (`0`): output dimension is now `0` instead of `max(1, 0) == 1`.

## v0.4.30 - 2026/11/15

## v0.4.29 - 2026/11/14

- 2026/11/14
  - Implemented `Function.ConstantFromBuffer` (`compute/xla/function.go`) using `stablehlo.Function.ConstantFromFlatAndShape` + `ToFlatData`, finalizing donated buffers when `donate == true`.
  - Clone caller slices in `stablehlo.Function.ConstantFromFlatAndShape` (and validate non-slice/nil inputs in `ConstantFromFlatAndDimensions`) so mutating a slice after `Function.Constant(...)` does not corrupt constants rendered at `Compile()`/`Build()` time.

- 2026/11/12
  - Updated `FusedQuantizedDense` signature and added `FusedQuantizedDenseVJP` stub in `compute/xla` to match `compute.FusedOps`.

## v0.4.28 - 2026/11/11

## v0.4.27, v0.4.26 - 2026/11/10

## v0.4.25 - 2026/11/08

## v0.4.24 - 2026/11/06

## v0.4.23 - 2026/11/04

## v0.4.22, v0.4.21 - 2026/11/02

## v0.4.20 - 2026/11/01

## v0.4.19, v0.4.18 - 2026/10/31

## v0.4.17 - 2026/10/30

## v0.4.16 - 2026/10/29

## v0.4.15 - 2026/10/25

## v0.4.14 - 2026/10/06

## v0.4.13, v0.4.12 - 2026/09/13

## v0.4.11 - 2026/09/12

## v0.4.10, v0.4.9 - 2026/09/10

## v0.4.8 - 2026/09/08

## v0.4.7 - 2026/09/06

## v0.4.6 - 2026/09/03

## v0.4.5 - 2026/08/31

## v0.4.4 - 2026/08/29

## v0.4.3 - 2026/08/23

## v0.4.2 - 2026/08/16

## v0.4.1 - 2026/08/04

- 2026/08/03
  - Updated error message expectation to updates in PJRT.
  - Bumped XLA PJRT version to v0.114.0
  - Exposed `pjrt.IsCUDAName`
  - Set default "preallocate" option only for CUDA backends.

## v0.4.0 - 2026/07/28

# v0.3.0: API changes for GoMLX v0.28.0 and gomlx/compute v0.1.0; Added flash-attention for CUDA.

- Moved packages out of `pkg/` (that was only used before `/internal` had a special meaning).
- New `github.com/gomlx/compute/dtypes` repo will host `dtypes`.
- Package `compute/xla`:
  - XLA backend implementation for github.com/gomlx/compute, moved out of github.com/gomlx/gomlx.
  - Improved options handler, and added the `help` option/pluginName (prints out documentation),
    and among others the `preallocate=false` and `memory_fraction=<float>` options to control pre-allocation
    of memory (for CUDA) and the memory fraction to preallocate.
  - Preallocation disabled by default.
- Package `shapes` for go-xla diverged enough (having quantization, dimension bounds, etc.) that it 
  stays a fork local to `go-xla`.
- Updated to XLA/PJRT v0.104
- Added `github.com/gomlx/compile/support/backendtest` compliance tests to `compute/xla` backend.
- Fixed `ReduceWindow` window and base dilation attributes: it was previously using window dilation for base 
  dilation as well.
- Implemented `FusedScaledDotProductAttention` for CUDA using cuDNN flash-attention custom call.

# v0.2.2: New `OptimizationBarrier` op, `pjrt.IsCPU()`

- StableHLO: added `OptimizationBarrier()` op.
- For `Value.OpName()`: return "InputParameter" (`stablehlo.InputParameterName`) for input parameters instead of "nil".
- Added pjrt.Plugin.IsCPU() method.
- Internal: fixed order of implemented ops in OpType enum.

# v0.2.1: CUDA plugin fixes

- Fixed CUDA library paths -- it was hardcoded to a test directory.

# v0.2.0: Dynamic Shapes (thx @ajroetker); added `Call()`; Quantized shapes;

- `go.mod`: updated to Go 1.25: needed for `synctest`.
- Fixed sub-byte types Int4, Int2, Uint4, Uint2 to assume packed storage; Added byte (`Uint8`) to `Int4` bitcast test.

## StableHLO

- Added `Call()` op (thx @ajroetker).
- Added `Value.OpName()` for introspection.
- Dynamic Shapes (thx @ajroetker) -- with and without dynamic bounds.
  - Added `DimensionBounds` and `EncodeBounds` fields to `Shape` struct
  - Added ops: `DynamicReshape`, `DynamicBroadcastInDim`, `DynamicIota`, `DynamicGather`,
    `DynamicPad`, `DynamicConv`.
- Quantization:
  - Add Quantization field to shapes.Shape.
  - Add i2, i4, ui2 and ui4 DTypes.
  - Add UniformQuantize() and UniformDequantize() ops.
  - Add Value.WithOutputElementType() to allow change of quantization parameters for operations.
- Functions:
  - Ops choose the "innermost" scope of their operands -- meaning they are added the closure functions if they are operating on a value that is local to the closure.

## PJRT

- Updated `DefaultCPUVersion` to "v0.98.0" (`pjrt-cpu-binaries` version)
- Added `Client.IsCUDA()` method.
- Installation: 
  - prevent race condition of concurrent (auto-)installations (using flock, so it works cross-processes).
- Bumped XLA's `pjrt_c_api.h` to version 0.98
- Added `Buffer.Bitcast`.

# v0.1.4

* Updated installer library/cli to support linux/arm64 and windows/amd64. 
  Generalized CPU installation.
* linux and amazonlinux now use the same PJRT binary, built on a glibc-2.35 system (Ubuntu 22.04).
* Updated dependency to `pjrt-cpu-binaries` v0.83.3.

# v0.1.3

* Replaced GenPool by the `internal/pool.Pool`: it simplifies a bit, a bit faster and one less
  dependency.

# v0.1.2

* Removed external dependency to `github.com/charmbracelet/huh/spinner` from `pkg/installer`.
* Split `cmd/pjrt_installer` into its own module (its own `go.mod`), to limit default `go-xla` "apparent" dependencies.
* Package `pkg/installer`:
  * Spinner now limited to 1 line (truncates line to fit)

# v0.1.1

* Removed left-over debug message.

# v0.1.0 Merge `stablehlo` and `pjrt` into `go-xla`.

* Merge `stablehlo` and `pjrt` into `go-xla`.
  * Changed install directory to `.../lib/go-xla` (instead of `.../lib/gomlx/pjrt`).
  * Removed deprecated `xlabuilder`.
  * Split PJRT CPU binary releases into https://github.com/gomlx/pjrt-cpu-binaries
* Installation scripts also exported as a library.
* Improvements:
  * Fixed memory leaks on plugin destruction.
  * Replaced sync.Pool by GenPool: this avoids frequent unnecessary freeing of arenas.
* Added "installer.AutoInstall".
* Align with Google style:
  * Removed `github.com/janpfeifer/must` dependencies
  * Removed `testify` despendencies
