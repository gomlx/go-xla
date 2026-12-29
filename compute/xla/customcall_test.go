// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package xla

import (
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// TestBackendPlatformName checks the platform name of a nil, of a live and of a finalized backend.
func TestBackendPlatformName(t *testing.T) {
	var nilBackend *Backend
	if got := nilBackend.PlatformName(); got != "" {
		t.Errorf("PlatformName() of a nil backend = %q, want \"\"", got)
	}

	b, err := New("cpu")
	if err != nil {
		t.Skipf("CPU plugin not available: %v", err)
	}
	defer b.Finalize()
	backend := b.(*Backend)
	if got, want := backend.PlatformName(), "cpu"; got != want {
		t.Errorf("PlatformName() = %q, want %q", got, want)
	}
	backend.Finalize()
	if got := backend.PlatformName(); got != "" {
		t.Errorf("PlatformName() of a finalized backend = %q, want \"\"", got)
	}
}

// TestFunctionCustomCall checks the StableHLO that Function.CustomCall emits: it does not compile
// the programs, because their custom-call targets are not registered in XLA.
func TestFunctionCustomCall(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Skipf("CPU plugin not available: %v", err)
	}
	defer b.Finalize()

	matrix := shapes.Make(dtypes.Float32, 2, 3)
	vector := shapes.Make(dtypes.Float32, 2)
	newMain := func(t *testing.T, name string) (*Builder, *Function) {
		t.Helper()
		builder := b.Builder(name).(*Builder)
		return builder, builder.Main().(*Function)
	}
	parameter := func(t *testing.T, f *Function, name string, shape shapes.Shape) compute.Value {
		t.Helper()
		value, err := f.Parameter(name, shape, nil)
		if err != nil {
			t.Fatalf("Parameter(%s): %v", name, err)
		}
		return value
	}
	// build returns the outputs from the main function, and builds the StableHLO program.
	build := func(t *testing.T, builder *Builder, mainFn *Function, outputs []compute.Value) string {
		t.Helper()
		if err := mainFn.Return(outputs, nil); err != nil {
			t.Fatalf("Return: %v", err)
		}
		program, err := builder.builder.Build()
		if err != nil {
			t.Fatalf("Build: %v", err)
		}
		return string(program)
	}
	checkContains := func(t *testing.T, program string, wants ...string) {
		t.Helper()
		for _, want := range wants {
			if !strings.Contains(program, want) {
				t.Errorf("StableHLO program missing %q:\n%s", want, program)
			}
		}
	}

	t.Run("operands", func(t *testing.T) {
		builder, mainFn := newMain(t, "custom_call_operands")
		x := parameter(t, mainFn, "x", matrix)
		y := parameter(t, mainFn, "y", vector)
		spec := CustomCallSpec{
			Target:         "my_kernel",
			APIVersion:     CustomCallAPIVersionTypedFFI,
			BackendConfig:  `{scale = 2 : i64}`,
			OutputShapes:   []shapes.Shape{shapes.Make(dtypes.Float32, 2, 3), shapes.Make(dtypes.Int32)},
			OperandLayouts: [][]int{{0, 1}, nil},
			OutputLayouts:  [][]int{nil, nil},
			Aliases:        map[int]int{0: 0},
			HasSideEffect:  true,
			Attributes:     map[string]string{"kernel_name": `"saxpy"`},
		}
		outputs, err := mainFn.CustomCall(spec, x, y)
		if err != nil {
			t.Fatalf("CustomCall(%+v): %v", spec, err)
		}
		if len(outputs) != len(spec.OutputShapes) {
			t.Fatalf("CustomCall(%+v) returned %d outputs, want %d", spec, len(outputs), len(spec.OutputShapes))
		}
		for i, want := range spec.OutputShapes {
			if got := outputs[i].(*Node).shape; !got.Equal(want) {
				t.Errorf("CustomCall(%+v): output #%d has shape %s, want %s", spec, i, got, want)
			}
		}
		// The outputs must not share the dimensions of the shapes of the spec.
		spec.OutputShapes[0].Dimensions[0] = 7
		if got := outputs[0].(*Node).shape; !got.Equal(matrix) {
			t.Errorf("output #0 has shape %s after changing the spec, want %s", got, matrix)
		}
		checkContains(t, build(t, builder, mainFn, outputs),
			`"stablehlo.custom_call"(%x, %y) {`,
			`api_version = 4 : i32`,
			`backend_config = {scale = 2 : i64}`,
			`call_target_name = "my_kernel"`,
			`has_side_effect = true`,
			`kernel_name = "saxpy"`,
			`operand_layouts = [dense<[0, 1]> : tensor<2xindex>, dense<0> : tensor<1xindex>]`,
			`result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[]> : tensor<0xindex>]`,
			`output_operand_aliases = [`+
				`#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>]`,
			`: (tensor<2x3xf32>, tensor<2xf32>) -> (tensor<2x3xf32>, tensor<i32>)`,
		)
	})

	t.Run("no operands", func(t *testing.T) {
		builder, mainFn := newMain(t, "custom_call_no_operands")
		spec := CustomCallSpec{
			Target:        "generator",
			APIVersion:    CustomCallAPIVersionOriginal,
			BackendConfig: "seed=1",
			OutputShapes:  []shapes.Shape{shapes.Make(dtypes.Int32, 8)},
		}
		outputs, err := mainFn.CustomCall(spec)
		if err != nil {
			t.Fatalf("CustomCall(%+v): %v", spec, err)
		}
		checkContains(t, build(t, builder, mainFn, outputs),
			`"stablehlo.custom_call"() {`,
			`api_version = 1 : i32`,
			`backend_config = "seed=1"`,
			`call_target_name = "generator"`,
			`: () -> tensor<8xi32>`,
		)
	})

	// A custom-call of a closure on values of its parent function is emitted in the closure.
	t.Run("closure", func(t *testing.T) {
		builder, mainFn := newMain(t, "custom_call_closure")
		pred := parameter(t, mainFn, "pred", shapes.Make(dtypes.Bool))
		x := parameter(t, mainFn, "x", vector)
		trueBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(true): %v", err)
		}
		spec := CustomCallSpec{
			Target:       "my_kernel",
			APIVersion:   CustomCallAPIVersionStatusReturning,
			OutputShapes: []shapes.Shape{vector},
		}
		outputs, err := trueBranch.(*Function).CustomCall(spec, x)
		if err != nil {
			t.Fatalf("trueBranch.CustomCall(%+v): %v", spec, err)
		}
		if err := trueBranch.Return(outputs, nil); err != nil {
			t.Fatalf("trueBranch.Return: %v", err)
		}
		falseBranch, err := mainFn.Closure()
		if err != nil {
			t.Fatalf("Closure(false): %v", err)
		}
		if err := falseBranch.Return([]compute.Value{x}, nil); err != nil {
			t.Fatalf("falseBranch.Return: %v", err)
		}
		results, err := mainFn.If(pred, trueBranch, falseBranch)
		if err != nil {
			t.Fatalf("mainFn.If: %v", err)
		}
		program := build(t, builder, mainFn, results)
		ifIdx := strings.Index(program, `"stablehlo.if"`)
		callIdx := strings.Index(program, `"stablehlo.custom_call"(%x)`)
		if ifIdx == -1 || callIdx == -1 {
			t.Fatalf("missing expected ops in StableHLO program:\n%s", program)
		}
		if callIdx < ifIdx {
			t.Fatalf("expected custom_call inside stablehlo.if region, not hoisted to main:\n%s", program)
		}
	})

	t.Run("errors", func(t *testing.T) {
		const v4 = CustomCallAPIVersionTypedFFI
		_, mainFn := newMain(t, "custom_call_errors")
		x := parameter(t, mainFn, "x", matrix)
		y := parameter(t, mainFn, "y", vector)
		_, otherMainFn := newMain(t, "custom_call_other_builder")
		other := parameter(t, otherMainFn, "other", vector)
		dynamic := shapes.MakeDynamic(dtypes.Float32, []int{shapes.DynamicDim, 3}, []string{"batch", ""})
		for _, tc := range []struct {
			name string
			spec CustomCallSpec
			// operands of the custom-call: x and y if nil.
			operands []compute.Value
			// wantErr is a part of the expected error message.
			wantErr string
		}{
			{
				name:     "nil operand",
				spec:     CustomCallSpec{Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector}},
				operands: []compute.Value{x, nil},
				wantErr:  "nil",
			},
			{
				name:     "operand of another builder",
				spec:     CustomCallSpec{Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector}},
				operands: []compute.Value{other},
				wantErr:  "different builder",
			},
			{
				name:    "no target",
				spec:    CustomCallSpec{APIVersion: v4, OutputShapes: []shapes.Shape{vector}},
				wantErr: "requires a target",
			},
			{
				name:    "invalid API version",
				spec:    CustomCallSpec{Target: "my_kernel", APIVersion: 5, OutputShapes: []shapes.Shape{vector}},
				wantErr: "invalid API version 5",
			},
			{
				name:    "no output shape",
				spec:    CustomCallSpec{Target: "my_kernel", APIVersion: v4},
				wantErr: "at least one output shape",
			},
			{
				name: "invalid output shape",
				spec: CustomCallSpec{
					Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector, shapes.Invalid()},
				},
				wantErr: "output shape #1 is invalid",
			},
			{
				name:    "dynamic output shape",
				spec:    CustomCallSpec{Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{dynamic}},
				wantErr: "output shape #0 is dynamic",
			},
			{
				name: "operand layouts without output layouts",
				spec: CustomCallSpec{
					Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector},
					OperandLayouts: [][]int{nil, nil},
				},
				wantErr: "both nil or both set",
			},
			{
				name: "layout that is not a permutation",
				spec: CustomCallSpec{
					Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector},
					OperandLayouts: [][]int{{1, 1}, nil}, OutputLayouts: [][]int{nil},
				},
				wantErr: "layout [1 1] of operand #0",
			},
			{
				name: "alias to an output with another shape",
				spec: CustomCallSpec{
					Target: "my_kernel", APIVersion: v4, OutputShapes: []shapes.Shape{vector},
					Aliases: map[int]int{0: 0},
				},
				wantErr: "alias of operand 0",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				operands := tc.operands
				if operands == nil {
					operands = []compute.Value{x, y}
				}
				_, err := mainFn.CustomCall(tc.spec, operands...)
				if err == nil {
					t.Fatalf("CustomCall(%+v) = nil error, want an error with %q", tc.spec, tc.wantErr)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Errorf("CustomCall(%+v) error = %q, want an error with %q", tc.spec, err, tc.wantErr)
				}
			})
		}
	})
}
