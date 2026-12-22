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
				APIVersion:     1,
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

func TestCustomCallErrors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		config CustomCallConfig
	}{
		{name: "no target", config: CustomCallConfig{APIVersion: 4}},
		{name: "invalid API version", config: CustomCallConfig{Target: "target", APIVersion: 5}},
		{name: "alias out of range", config: CustomCallConfig{Target: "target", APIVersion: 4, Aliases: map[int]int{2: 0}}},
		{name: "attribute set twice", config: CustomCallConfig{Target: "target", APIVersion: 4, Attributes: map[string]string{"api_version": "1 : i32"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := New(t.Name())
			fn := b.Main()
			x := must1(fn.Input(shapes.Make(dtypes.Float32, 2)))
			if _, err := CustomCall(tc.config, []*Value{x}, []shapes.Shape{shapes.Make(dtypes.Float32, 2)}); err == nil {
				t.Errorf("CustomCall(%+v) = nil error, want an error", tc.config)
			}
		})
	}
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
				APIVersion:     1,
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
}
