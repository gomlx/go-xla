package stablehlo

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/gomlx/go-xla/internal/optypes"
	"github.com/gomlx/go-xla/types/shapes"
	"github.com/pkg/errors"
)

// XLA custom-call API versions: the api_version of a stablehlo.custom_call (see
// CustomCallConfig.APIVersion).
const (
	// CustomCallAPIVersionOriginal is XLA custom-call API version 1: the original
	// custom-call, which cannot report errors. It is what Mosaic TPU kernels
	// ("tpu_custom_call") use.
	CustomCallAPIVersionOriginal = 1

	// CustomCallAPIVersionStatusReturning is XLA custom-call API version 2: the
	// custom-call returns its outputs and an XLA status. It is what the cuDNN fused
	// attention custom-calls use.
	CustomCallAPIVersionStatusReturning = 2

	// CustomCallAPIVersionStatusReturningUnified is XLA custom-call API version 3:
	// like version 2, with the same signature on CPUs and GPUs (on CPUs, the
	// custom-call also receives the backend_config).
	CustomCallAPIVersionStatusReturningUnified = 3

	// CustomCallAPIVersionTypedFFI is XLA custom-call API version 4: the custom-call
	// is an XLA FFI handler, and its backend_config is a dictionary of attributes.
	CustomCallAPIVersionTypedFFI = 4
)

// renderLayouts renders the MLIR operand_layouts/result_layouts array attribute from
// minor-to-major dim orders. layouts==nil returns "" (omit the attribute). Each entry is
// paired by index with ranks; a nil/empty entry defaults to row-major (decreasing order
// over its rank), e.g. rank 4 -> [3, 2, 1, 0]. Output form:
//
//	"[dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<0> : tensor<1xindex>]"
func renderLayouts(layouts [][]int, ranks []int) string {
	if layouts == nil {
		return ""
	}
	var sb strings.Builder
	sb.WriteByte('[')
	for i, rank := range ranks {
		if i > 0 {
			sb.WriteString(", ")
		}
		order := layouts[i]
		if len(order) == 0 {
			order = make([]int, rank)
			for j := range order {
				order[j] = rank - 1 - j
			}
		}
		sb.WriteString("dense<")
		if len(order) == 1 {
			sb.WriteString(strconv.Itoa(order[0]))
		} else {
			sb.WriteByte('[')
			for j, d := range order {
				if j > 0 {
					sb.WriteString(", ")
				}
				sb.WriteString(strconv.Itoa(d))
			}
			sb.WriteByte(']')
		}
		sb.WriteString("> : tensor<")
		sb.WriteString(strconv.Itoa(rank))
		sb.WriteString("xindex>")
	}
	sb.WriteByte(']')
	return sb.String()
}

// checkLayouts checks the minor-to-major dimension orders of the operands or of the
// outputs (kind) of a custom-call, before renderLayouts renders them: there must be one
// entry per rank, and each entry must be either nil/empty (row-major) or a permutation
// of the axes [0, rank) of its operand/output. A nil layouts (omitted attribute) is valid.
func checkLayouts(kind string, layouts [][]int, ranks []int) error {
	if layouts == nil {
		return nil
	}
	if len(layouts) != len(ranks) {
		return errors.Errorf("got %d %s layouts for %d %ss", len(layouts), kind, len(ranks), kind)
	}
	for i, order := range layouts {
		if len(order) > 0 && !isPermutation(order, ranks[i]) {
			return errors.Errorf("layout %v of %s #%d is not a permutation of the axes [0, %d) of the %s",
				order, kind, i, ranks[i], kind)
		}
	}
	return nil
}

// isPermutation returns whether order is a permutation of [0, n).
func isPermutation(order []int, n int) bool {
	if len(order) != n {
		return false
	}
	seen := make([]bool, n)
	for _, axis := range order {
		if axis < 0 || axis >= n || seen[axis] {
			return false
		}
		seen[axis] = true
	}
	return true
}

// CustomCallV2 emits a stablehlo.custom_call (API version 2 = STATUS_RETURNING) to the named
// target (e.g. "__cudnn$fmhaSoftmax"). It is a shorthand for CustomCall with
// CustomCallAPIVersionStatusReturning.
//
//   - backendConfig: the raw backend_config string (serialized proto / JSON); "" omits it.
//   - operandLayouts/outputLayouts: minor-to-major dim orders, paired by index with
//     operands/outputShapes. They must be either both nil or both set.
//     Nil TOP-LEVEL slices: the layout attributes are OMITTED entirely from the op.
//     Nil/empty ENTRY within a non-nil slice: that operand/result defaults to row-major
//     (decreasing order over its rank, e.g. rank 4 -> [3, 2, 1, 0]).
//   - outputShapes: one shape per result (multi-output: e.g. attention output + scratch).
//
// Returns one output Value per outputShape, in order.
func CustomCallV2(
	target string,
	backendConfig string,
	operands []*Value,
	operandLayouts [][]int,
	outputShapes []shapes.Shape,
	outputLayouts [][]int,
) ([]*Value, error) {
	return CustomCall(CustomCallConfig{
		Target:         target,
		APIVersion:     CustomCallAPIVersionStatusReturning,
		BackendConfig:  backendConfig,
		OperandLayouts: operandLayouts,
		OutputLayouts:  outputLayouts,
	}, operands, outputShapes)
}

// CustomCallConfig configures a stablehlo.custom_call emitted by CustomCall.
type CustomCallConfig struct {
	// Target is the name of the custom-call target (call_target_name).
	Target string
	// APIVersion is the XLA custom-call API version: one of the CustomCallAPIVersion
	// constants, from 1 (original) to 4 (typed FFI).
	APIVersion int
	// BackendConfig is the backend configuration of the custom-call; "" omits it.
	// For API versions 1 to 3, it is an opaque string (often JSON or a serialized
	// proto), emitted as a string attribute. For API version 4, it is the text of
	// an MLIR dictionary attribute, emitted as is: for example
	// `{grid = 1 : i64, name = "kernel"}`.
	BackendConfig string
	// OperandLayouts and OutputLayouts are the minor-to-major dimension orders
	// of the operands and of the outputs (operand_layouts and result_layouts),
	// paired by index with them.
	//
	// They must be either both nil, which omits the two attributes, or both set:
	// StableHLO rejects a custom-call with the layouts of only one of them. A
	// custom-call without operands but with output layouts takes an empty, non-nil
	// OperandLayouts.
	//
	// Each entry is either nil/empty for row-major (decreasing order over the
	// rank, e.g. rank 4 -> [3, 2, 1, 0]), or a permutation of the axes of its
	// operand/output.
	OperandLayouts, OutputLayouts [][]int
	// Aliases maps the index of an operand to the index of the output that
	// reuses its buffer (output_operand_aliases). The operand and the output
	// must have the same shape, and an output can alias only one operand.
	Aliases map[int]int
	// HasSideEffect marks the custom-call as having side effects, so that XLA
	// neither removes nor duplicates it.
	HasSideEffect bool
	// Attributes are extra attributes of the op, as MLIR attribute text keyed by
	// attribute name: for example {"kernel_name": `"saxpy"`}.
	Attributes map[string]string
}

// CustomCall emits a stablehlo.custom_call to config.Target in the function's scope,
// and returns one output Value per output shape, in order. Unlike the package-level
// CustomCall function, operands may be empty for generator custom-calls with no inputs.
func (fn *Function) CustomCall(config CustomCallConfig, operands []*Value, outputShapes []shapes.Shape) ([]*Value, error) {
	op := optypes.CustomCall
	if fn == nil {
		return nil, errors.Errorf("%s requires a non-nil function", op)
	}
	if config.Target == "" {
		return nil, errors.Errorf("%s requires a target", op)
	}
	if len(outputShapes) == 0 {
		return nil, errors.Errorf("%s requires at least one output shape", op)
	}
	if config.APIVersion < CustomCallAPIVersionOriginal || config.APIVersion > CustomCallAPIVersionTypedFFI {
		return nil, errors.Errorf("%s: invalid API version %d", op, config.APIVersion)
	}
	if fn.Returned {
		return nil, errors.Errorf("cannot add operation %s after returning, in function %q", op, fn.Name)
	}
	operandRanks := make([]int, len(operands))
	for i, v := range operands {
		if v == nil {
			return nil, errors.Errorf("%s: operand #%d is nil", op, i)
		}
		if !isAncestor(v.fn, fn) {
			return nil, errors.Errorf("%s: operand #%d is from incompatible function %q (expected %q or ancestor)", op, i, v.fn.Name, fn.Name)
		}
		operandRanks[i] = v.shape.Rank()
	}
	outputRanks := make([]int, len(outputShapes))
	for i, s := range outputShapes {
		if !s.Ok() {
			return nil, errors.Errorf("%s: output shape #%d is invalid", op, i)
		}
		outputRanks[i] = s.Rank()
	}
	if (config.OperandLayouts == nil) != (config.OutputLayouts == nil) {
		return nil, errors.Errorf("%s: OperandLayouts and OutputLayouts must be either both nil or both set "+
			"(use an empty, non-nil OperandLayouts for a custom-call without operands)", op)
	}
	if err := checkLayouts("operand", config.OperandLayouts, operandRanks); err != nil {
		return nil, errors.WithMessagef(err, "%s", op)
	}
	if err := checkLayouts("output", config.OutputLayouts, outputRanks); err != nil {
		return nil, errors.WithMessagef(err, "%s", op)
	}

	attrs := map[string]any{
		"call_target_name": config.Target,
		"api_version":      int32(config.APIVersion),
	}
	if config.BackendConfig != "" {
		if config.APIVersion == CustomCallAPIVersionTypedFFI {
			attrs["backend_config"] = literalStr(config.BackendConfig)
		} else {
			attrs["backend_config"] = config.BackendConfig
		}
	}
	if s := renderLayouts(config.OperandLayouts, operandRanks); s != "" {
		attrs["operand_layouts"] = literalStr(s)
	}
	if s := renderLayouts(config.OutputLayouts, outputRanks); s != "" {
		attrs["result_layouts"] = literalStr(s)
	}
	if len(config.Aliases) > 0 {
		aliases, err := renderOutputOperandAliases(config.Aliases, operands, outputShapes)
		if err != nil {
			return nil, errors.WithMessagef(err, "%s", op)
		}
		attrs["output_operand_aliases"] = literalStr(aliases)
	}
	if config.HasSideEffect {
		attrs["has_side_effect"] = true
	}
	for name, value := range config.Attributes {
		if _, exists := attrs[name]; exists {
			return nil, errors.Errorf("%s: attribute %q is set by the configuration", op, name)
		}
		attrs[name] = literalStr(value)
	}
	stmt := fn.addMultiOp(op, outputShapes, operands)
	stmt.Attributes = attrs
	return stmt.Outputs, nil
}

// CustomCall emits a stablehlo.custom_call to config.Target, and returns one
// output Value per output shape, in order. The custom-call is added to the innermost
// function of its operands: use Function.CustomCall for a custom-call without operands.
func CustomCall(config CustomCallConfig, operands []*Value, outputShapes []shapes.Shape) ([]*Value, error) {
	op := optypes.CustomCall
	if len(operands) == 0 {
		return nil, errors.Errorf("%s requires at least one operand", op)
	}
	for i, v := range operands {
		if v == nil {
			return nil, errors.Errorf("%s: operand #%d is nil", op, i)
		}
	}
	fn, err := innerMostFunction(operands...)
	if err != nil {
		return nil, err
	}
	return fn.CustomCall(config, operands, outputShapes)
}

// renderOutputOperandAliases renders the output_operand_aliases attribute of a
// custom-call from its aliases (operand index to output index), after checking them:
// the indices must be in range, an output can alias only one operand, and StableHLO
// requires an operand and the output aliased to it to have the same type. Outputs are
// elements of a tuple when there are several of them.
func renderOutputOperandAliases(aliases map[int]int, operands []*Value, outputShapes []shapes.Shape) (string, error) {
	numOperands, numOutputs := len(operands), len(outputShapes)
	aliasedOperands := make(map[int]int, len(aliases)) // Output index to the index of its aliased operand.
	var sb strings.Builder
	sb.WriteByte('[')
	for i, operand := range slices.Sorted(maps.Keys(aliases)) {
		output := aliases[operand]
		if operand < 0 || operand >= numOperands {
			return "", errors.Errorf("alias of operand %d: operand out of range [0, %d)", operand, numOperands)
		}
		if output < 0 || output >= numOutputs {
			return "", errors.Errorf("alias of operand %d: output %d out of range [0, %d)", operand, output, numOutputs)
		}
		if other, found := aliasedOperands[output]; found {
			return "", errors.Errorf("alias of operand %d: output %d is already aliased to operand %d", operand, output, other)
		}
		aliasedOperands[output] = operand
		if operandShape, outputShape := operands[operand].shape, outputShapes[output]; !operandShape.Equal(outputShape) {
			return "", errors.Errorf("alias of operand %d: operand shape %s differs from the shape %s of output %d",
				operand, operandShape, outputShape, output)
		}
		if i > 0 {
			sb.WriteString(", ")
		}
		outputIndices := ""
		if numOutputs > 1 {
			outputIndices = strconv.Itoa(output)
		}
		fmt.Fprintf(&sb, "#stablehlo.output_operand_alias<output_tuple_indices = [%s], operand_index = %d, operand_tuple_indices = []>",
			outputIndices, operand)
	}
	sb.WriteByte(']')
	return sb.String(), nil
}
