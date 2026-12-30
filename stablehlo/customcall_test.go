package stablehlo

import (
	"strings"
	"testing"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-xla/types/shapes"
)

func TestRenderLayouts(t *testing.T) {
	for _, tc := range []struct {
		name    string
		layouts [][]int
		ranks   []int
		want    string
	}{
		{
			name:    "non-nil empty layouts emits empty list",
			layouts: [][]int{},
			ranks:   []int{},
			want:    "[]",
		},
		{
			name:    "nil layouts omits attribute",
			layouts: nil,
			ranks:   []int{4, 4, 4},
			want:    "",
		},
		{
			name:    "explicit BSHD and BHSD",
			layouts: [][]int{{3, 2, 1, 0}, {3, 1, 2, 0}},
			ranks:   []int{4, 4},
			want:    "[dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 1, 2, 0]> : tensor<4xindex>]",
		},
		{
			name:    "nil entry defaults row-major for its rank",
			layouts: [][]int{nil, {2, 1, 0}, nil},
			ranks:   []int{4, 3, 1},
			want:    "[dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<0> : tensor<1xindex>]",
		},
		{
			name:    "rank-1 explicit",
			layouts: [][]int{{0}},
			ranks:   []int{1},
			want:    "[dense<0> : tensor<1xindex>]",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := renderLayouts(tc.layouts, tc.ranks)
			if got != tc.want {
				t.Errorf("renderLayouts(%v, %v):\n got %q\nwant %q", tc.layouts, tc.ranks, got, tc.want)
			}
		})
	}
}

// TestCustomCallFMHA emits the cuDNN flash-attention forward custom_call and checks
// the rendered StableHLO matches the form JAX emits (see
// docs/specs/reference/fmha_fwd.stablehlo in lmkit-go).
func TestCustomCallFMHA(t *testing.T) {
	b := New(t.Name())
	fn := b.Main()
	qkv := shapes.Make(dtypes.BFloat16, 2, 2048, 12, 64) // [B,S,H,D]
	q := must1(fn.Input(qkv))
	k := must1(fn.Input(qkv))
	v := must1(fn.Input(qkv))

	out := shapes.Make(dtypes.BFloat16, 2, 12, 2048, 64) // [B,H,S,D]
	scratch := shapes.Make(dtypes.Uint8, 0)
	const cfg = `{"cudnn_fmha_backend_config":{"fmha_scale":0.125,"mask_type":"CAUSAL","is_flash_attention":true}}`
	opLayouts := [][]int{{3, 2, 1, 0}, {3, 2, 1, 0}, {3, 2, 1, 0}}
	outLayouts := [][]int{{3, 1, 2, 0}, {0}}

	results, err := CustomCallV2("__cudnn$fmhaSoftmax", cfg, []*Value{q, k, v},
		opLayouts, []shapes.Shape{out, scratch}, outLayouts)
	if err != nil {
		t.Fatalf("CustomCall: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	if err := fn.Return(results[0]); err != nil {
		t.Fatalf("Return: %v", err)
	}

	program := string(must1(b.Build()))
	t.Logf("program:\n%s", program)
	for _, want := range []string{
		`"stablehlo.custom_call"`,
		`call_target_name = "__cudnn$fmhaSoftmax"`,
		`api_version = 2 : i32`,
		`fmha_scale`,
		`operand_layouts = [dense<[3, 2, 1, 0]>`,
		`result_layouts = [dense<[3, 1, 2, 0]>`,
		`-> (tensor<2x12x2048x64xbf16>, tensor<0xui8>)`,
	} {
		if !strings.Contains(program, want) {
			t.Errorf("rendered StableHLO missing %q", want)
		}
	}
}

func TestCustomCall(t *testing.T) {
	for _, tc := range []struct {
		name    string
		config  CustomCallConfig
		outputs []shapes.Shape
		want    []string
	}{
		{
			name: "string backend config",
			config: CustomCallConfig{
				Target:         "tpu_custom_call",
				APIVersion:     CustomCallAPIVersionOriginal,
				BackendConfig:  `{"custom_call_config": {"body": "abc"}}`,
				OperandLayouts: [][]int{nil, nil},
				OutputLayouts:  [][]int{nil},
				Attributes:     map[string]string{"kernel_name": `"mul"`},
			},
			outputs: []shapes.Shape{shapes.Make(dtypes.Float32, 1, 2)},
			want: []string{
				`call_target_name = "tpu_custom_call"`,
				`api_version = 1 : i32`,
				`backend_config = "{\"custom_call_config\": {\"body\": \"abc\"}}"`,
				`kernel_name = "mul"`,
				`operand_layouts = [dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>]`,
				`result_layouts = [dense<[1, 0]> : tensor<2xindex>]`,
				`: (tensor<1xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>`,
			},
		},
		{
			name: "dictionary backend config",
			config: CustomCallConfig{
				Target:        "cpu_kernel",
				APIVersion:    CustomCallAPIVersionTypedFFI,
				BackendConfig: `{grid = 1 : i64, module = "module {}"}`,
				Aliases:       map[int]int{1: 0},
				HasSideEffect: true,
			},
			outputs: []shapes.Shape{shapes.Make(dtypes.Float32, 1, 2)},
			want: []string{
				`call_target_name = "cpu_kernel"`,
				`api_version = 4 : i32`,
				`backend_config = {grid = 1 : i64, module = "module {}"}`,
				`has_side_effect = true`,
				`output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>]`,
			},
		},
		{
			name: "aliases of several outputs",
			config: CustomCallConfig{
				Target:     "target",
				APIVersion: CustomCallAPIVersionTypedFFI,
				Aliases:    map[int]int{1: 1, 0: 0},
			},
			outputs: []shapes.Shape{shapes.Make(dtypes.Float32, 1), shapes.Make(dtypes.Float32, 1, 2)},
			want: []string{
				`output_operand_aliases = [` +
					`#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, ` +
					`#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]`,
				`-> (tensor<1xf32>, tensor<1x2xf32>)`,
			},
		},
		{
			name: "explicit layouts",
			config: CustomCallConfig{
				Target:         "target",
				APIVersion:     CustomCallAPIVersionStatusReturningUnified,
				OperandLayouts: [][]int{{0}, {0, 1}},
				OutputLayouts:  [][]int{{1, 0}},
			},
			outputs: []shapes.Shape{shapes.Make(dtypes.Float32, 1, 2)},
			want: []string{
				`api_version = 3 : i32`,
				`operand_layouts = [dense<0> : tensor<1xindex>, dense<[0, 1]> : tensor<2xindex>]`,
				`result_layouts = [dense<[1, 0]> : tensor<2xindex>]`,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := New(t.Name())
			fn := b.Main()
			a := must1(fn.Input(shapes.Make(dtypes.Float32, 1)))
			x := must1(fn.Input(shapes.Make(dtypes.Float32, 1, 2)))
			results, err := CustomCall(tc.config, []*Value{a, x}, tc.outputs)
			if err != nil {
				t.Fatalf("CustomCall(%+v) error: %v", tc.config, err)
			}
			if len(results) != len(tc.outputs) {
				t.Fatalf("CustomCall(%+v) returned %d results, want %d", tc.config, len(results), len(tc.outputs))
			}
			if err := fn.Return(results...); err != nil {
				t.Fatalf("Return: %v", err)
			}
			program := string(must1(b.Build()))
			for _, want := range tc.want {
				if !strings.Contains(program, want) {
					t.Errorf("rendered StableHLO missing %q:\n%s", want, program)
				}
			}
		})
	}
}

// TestCustomCallAPIVersions checks the API version constants, and that only the
// backend config of the typed FFI version is emitted as an MLIR dictionary.
func TestCustomCallAPIVersions(t *testing.T) {
	for _, tc := range []struct {
		version int
		want    []string
	}{
		{CustomCallAPIVersionOriginal, []string{`api_version = 1 : i32`, `backend_config = "{a = 1 : i64}"`}},
		{CustomCallAPIVersionStatusReturning, []string{`api_version = 2 : i32`, `backend_config = "{a = 1 : i64}"`}},
		{CustomCallAPIVersionStatusReturningUnified, []string{`api_version = 3 : i32`, `backend_config = "{a = 1 : i64}"`}},
		{CustomCallAPIVersionTypedFFI, []string{`api_version = 4 : i32`, `backend_config = {a = 1 : i64}`}},
	} {
		b := New(t.Name())
		fn := b.Main()
		shape := shapes.Make(dtypes.Float32, 2)
		x := must1(fn.Input(shape))
		config := CustomCallConfig{Target: "target", APIVersion: tc.version, BackendConfig: `{a = 1 : i64}`}
		results, err := CustomCall(config, []*Value{x}, []shapes.Shape{shape})
		if err != nil {
			t.Fatalf("CustomCall(%+v) error: %v", config, err)
		}
		if err := fn.Return(results...); err != nil {
			t.Fatalf("Return: %v", err)
		}
		program := string(must1(b.Build()))
		for _, want := range tc.want {
			if !strings.Contains(program, want) {
				t.Errorf("API version %d: rendered StableHLO missing %q:\n%s", tc.version, want, program)
			}
		}
	}
}

func TestCustomCallErrors(t *testing.T) {
	const v4 = CustomCallAPIVersionTypedFFI
	vec := shapes.Make(dtypes.Float32, 2)
	matrix := shapes.Make(dtypes.Float32, 2, 3)
	valid := CustomCallConfig{Target: "target", APIVersion: v4}
	withLayouts := func(operandLayouts, outputLayouts [][]int) CustomCallConfig {
		config := valid
		config.OperandLayouts, config.OutputLayouts = operandLayouts, outputLayouts
		return config
	}
	withAliases := func(aliases map[int]int) CustomCallConfig {
		config := valid
		config.Aliases = aliases
		return config
	}
	// The operands of the custom-calls are two vectors and a matrix.
	for _, tc := range []struct {
		name   string
		config CustomCallConfig
		// outputs are the output shapes of the custom-call: a single vector if nil.
		outputs []shapes.Shape
		// wantErr is a part of the expected error message.
		wantErr string
	}{
		{name: "no target", config: CustomCallConfig{APIVersion: v4}, wantErr: "requires a target"},
		{name: "API version 0", config: CustomCallConfig{Target: "target"}, wantErr: "invalid API version 0"},
		{name: "API version 5", config: CustomCallConfig{Target: "target", APIVersion: 5}, wantErr: "invalid API version 5"},
		{name: "no output shape", config: valid, outputs: []shapes.Shape{}, wantErr: "at least one output shape"},
		{
			name:    "invalid output shape",
			config:  valid,
			outputs: []shapes.Shape{vec, shapes.Invalid()},
			wantErr: "output shape #1 is invalid",
		},
		{
			name:    "operand layouts count",
			config:  withLayouts([][]int{nil}, [][]int{nil}),
			wantErr: "1 operand layouts for 3 operands",
		},
		{
			name:    "output layouts count",
			config:  withLayouts([][]int{nil, nil, nil}, [][]int{nil, nil}),
			wantErr: "2 output layouts for 1 outputs",
		},
		{
			name:    "operand layouts without output layouts",
			config:  withLayouts([][]int{nil, nil, nil}, nil),
			wantErr: "both nil or both set",
		},
		{
			name:    "output layouts without operand layouts",
			config:  withLayouts(nil, [][]int{nil}),
			wantErr: "both nil or both set",
		},
		{
			name:    "operand layout longer than the rank",
			config:  withLayouts([][]int{{0, 1, 2}, nil, nil}, [][]int{nil}),
			wantErr: "layout [0 1 2] of operand #0",
		},
		{
			name:    "operand layout shorter than the rank",
			config:  withLayouts([][]int{nil, nil, {0}}, [][]int{nil}),
			wantErr: "layout [0] of operand #2",
		},
		{
			name:    "operand layout with a repeated axis",
			config:  withLayouts([][]int{nil, nil, {1, 1}}, [][]int{nil}),
			wantErr: "layout [1 1] of operand #2",
		},
		{
			name:    "operand layout with a negative axis",
			config:  withLayouts([][]int{nil, nil, {0, -1}}, [][]int{nil}),
			wantErr: "layout [0 -1] of operand #2",
		},
		{
			name:    "operand layout with an axis out of range",
			config:  withLayouts([][]int{nil, nil, {0, 2}}, [][]int{nil}),
			wantErr: "layout [0 2] of operand #2",
		},
		{
			name:    "output layout that is not a permutation",
			config:  withLayouts([][]int{nil, nil, nil}, [][]int{{1}}),
			wantErr: "layout [1] of output #0",
		},
		{
			name:    "alias of an operand out of range",
			config:  withAliases(map[int]int{3: 0}),
			wantErr: "alias of operand 3: operand out of range",
		},
		{
			name:    "alias of a negative operand",
			config:  withAliases(map[int]int{-1: 0}),
			wantErr: "alias of operand -1: operand out of range",
		},
		{
			name:    "alias to an output out of range",
			config:  withAliases(map[int]int{0: 1}),
			wantErr: "alias of operand 0: output 1 out of range",
		},
		{
			name:    "alias to a negative output",
			config:  withAliases(map[int]int{0: -1}),
			wantErr: "alias of operand 0: output -1 out of range",
		},
		{
			name:    "alias to an output with another shape",
			config:  withAliases(map[int]int{2: 0}),
			wantErr: "alias of operand 2: operand shape",
		},
		{
			name:    "alias to an output with another dtype",
			config:  withAliases(map[int]int{0: 0}),
			outputs: []shapes.Shape{shapes.Make(dtypes.Int32, 2)},
			wantErr: "alias of operand 0: operand shape",
		},
		{
			name:    "aliases of two operands to the same output",
			config:  withAliases(map[int]int{0: 0, 1: 0}),
			wantErr: "alias of operand 1: output 0 is already aliased to operand 0",
		},
		{
			name: "attribute set twice",
			config: CustomCallConfig{
				Target: "target", APIVersion: v4, Attributes: map[string]string{"api_version": "1 : i32"},
			},
			wantErr: `attribute "api_version" is set by the configuration`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := New(t.Name())
			fn := b.Main()
			operands := []*Value{must1(fn.Input(vec)), must1(fn.Input(vec)), must1(fn.Input(matrix))}
			outputs := tc.outputs
			if outputs == nil {
				outputs = []shapes.Shape{vec}
			}
			_, err := CustomCall(tc.config, operands, outputs)
			if err == nil {
				t.Fatalf("CustomCall(%+v) = nil error, want an error with %q", tc.config, tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("CustomCall(%+v) error = %q, want an error with %q", tc.config, err, tc.wantErr)
			}
			if len(fn.Statements) != 0 {
				t.Errorf("CustomCall(%+v) added %d statements to the function despite its error",
					tc.config, len(fn.Statements))
			}
		})
	}
}

// TestCustomCallNilOperands checks that a nil operand is an error and not a panic.
func TestCustomCallNilOperands(t *testing.T) {
	shape := shapes.Make(dtypes.Float32, 2)
	outputs := []shapes.Shape{shape}
	config := CustomCallConfig{Target: "target", APIVersion: CustomCallAPIVersionTypedFFI}
	fn := New(t.Name()).Main()
	x := must1(fn.Input(shape))
	for _, tc := range []struct {
		name     string
		operands []*Value
	}{
		{name: "only operand", operands: []*Value{nil}},
		{name: "first operand", operands: []*Value{nil, x}},
		{name: "last operand", operands: []*Value{x, nil}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			check := func(call string, err error) {
				t.Helper()
				if err == nil || !strings.Contains(err.Error(), "is nil") {
					t.Errorf("%s with a nil operand: error = %v, want an error with %q", call, err, "is nil")
				}
			}
			_, err := CustomCall(config, tc.operands, outputs)
			check("CustomCall", err)
			_, err = fn.CustomCall(config, tc.operands, outputs)
			check("fn.CustomCall", err)
			_, err = CustomCallV2("target", "", tc.operands, nil, outputs, nil)
			check("CustomCallV2", err)
		})
	}

	var nilFn *Function
	if _, err := nilFn.CustomCall(config, nil, outputs); err == nil {
		t.Errorf("CustomCall on a nil function = nil error, want an error")
	}
}

// TestCustomCallAfterReturn checks that a custom-call cannot be added to a function
// that has already returned.
func TestCustomCallAfterReturn(t *testing.T) {
	shape := shapes.Make(dtypes.Float32, 2)
	outputs := []shapes.Shape{shape}
	config := CustomCallConfig{Target: "target", APIVersion: CustomCallAPIVersionTypedFFI}
	fn := New(t.Name()).Main()
	x := must1(fn.Input(shape))
	if err := fn.Return(x); err != nil {
		t.Fatalf("Return: %v", err)
	}
	check := func(call string, err error) {
		t.Helper()
		if err == nil || !strings.Contains(err.Error(), "after returning") {
			t.Errorf("%s after Return: error = %v, want an error with %q", call, err, "after returning")
		}
	}
	_, err := CustomCall(config, []*Value{x}, outputs)
	check("CustomCall", err)
	_, err = fn.CustomCall(config, nil, outputs)
	check("fn.CustomCall", err)
	_, err = CustomCallV2("target", "", []*Value{x}, nil, outputs, nil)
	check("CustomCallV2", err)
}

func TestFunctionCustomCallZeroOperands(t *testing.T) {
	outShape := shapes.Make(dtypes.Int32, 8)
	for _, tc := range []struct {
		name   string
		config CustomCallConfig
		want   []string
	}{
		{
			name: "api v4 without layouts",
			config: CustomCallConfig{
				Target:        "cpu_kernel",
				APIVersion:    CustomCallAPIVersionTypedFFI,
				BackendConfig: `{grid = 1 : i64}`,
			},
			want: []string{
				`"stablehlo.custom_call"() {`,
				`call_target_name = "cpu_kernel"`,
				`: () -> tensor<8xi32>`,
			},
		},
		{
			name: "api v1 with empty operand layouts",
			config: CustomCallConfig{
				Target:         "tpu_custom_call",
				APIVersion:     CustomCallAPIVersionOriginal,
				BackendConfig:  `{"custom_call_config": {"body": "abc"}}`,
				OperandLayouts: [][]int{},
				OutputLayouts:  [][]int{nil},
			},
			want: []string{
				`"stablehlo.custom_call"() {`,
				`call_target_name = "tpu_custom_call"`,
				`operand_layouts = []`,
				`result_layouts = [dense<0> : tensor<1xindex>]`,
				`: () -> tensor<8xi32>`,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := New(t.Name())
			fn := b.Main()
			results, err := fn.CustomCall(tc.config, nil, []shapes.Shape{outShape})
			if err != nil {
				t.Fatalf("fn.CustomCall(%+v) error: %v", tc.config, err)
			}
			if len(results) != 1 {
				t.Fatalf("fn.CustomCall(%+v) returned %d results, want 1", tc.config, len(results))
			}
			if err := fn.Return(results...); err != nil {
				t.Fatalf("Return: %v", err)
			}
			program := string(must1(b.Build()))
			for _, want := range tc.want {
				if !strings.Contains(program, want) {
					t.Errorf("rendered StableHLO missing %q:\n%s", want, program)
				}
			}
		})
	}

	b := New(t.Name() + "_errors")
	fn := b.Main()
	if _, err := CustomCall(CustomCallConfig{Target: "target", APIVersion: 4}, nil, []shapes.Shape{outShape}); err == nil {
		t.Errorf("package-level CustomCall with 0 operands = nil error, want an error")
	}
	otherFn := New(t.Name() + "_other").Main()
	otherVal := must1(otherFn.Input(outShape))
	if _, err := fn.CustomCall(CustomCallConfig{Target: "target", APIVersion: 4}, []*Value{otherVal}, []shapes.Shape{outShape}); err == nil {
		t.Errorf("fn.CustomCall with operand from unrelated function = nil error, want an error")
	}
	// StableHLO wants the layouts of both the operands and the results, or of none: without
	// operands, the operand layouts must be an empty, non-nil slice (as in the test case above).
	unpaired := CustomCallConfig{Target: "target", APIVersion: 4, OutputLayouts: [][]int{nil}}
	if _, err := fn.CustomCall(unpaired, nil, []shapes.Shape{outShape}); err == nil {
		t.Errorf("fn.CustomCall with 0 operands and only output layouts = nil error, want an error")
	}
}
