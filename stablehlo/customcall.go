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

// CustomCallAPIVersionStatusReturning is XLA custom-call API version 2: the
// custom-call returns its outputs and an XLA status. It is what the cuDNN fused
// attention custom-calls use.
const CustomCallAPIVersionStatusReturning = 2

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

// CustomCallV2 emits a stablehlo.custom_call (API version 2 = STATUS_RETURNING) to the named
// target (e.g. "__cudnn$fmhaSoftmax").
//
//   - backendConfig: the raw backend_config string (serialized proto / JSON); "" omits it.
//   - operandLayouts/outputLayouts: minor-to-major dim orders, paired by index with
//     operands/outputShapes.
//     Nil/empty TOP-LEVEL slice: the layout attribute is OMITTED entirely from the op.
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
	op := optypes.CustomCall
	if len(operands) == 0 {
		return nil, errors.Errorf("%s requires at least one operand", op)
	}
	if len(outputShapes) == 0 {
		return nil, errors.Errorf("%s requires at least one output shape", op)
	}
	fn, err := innerMostFunction(operands...)
	if err != nil {
		return nil, err
	}
	if fn.Returned {
		return nil, errors.Errorf("cannot add operation %s after returning, in function %q", op, fn.Name)
	}

	operandRanks := make([]int, len(operands))
	for i, v := range operands {
		operandRanks[i] = v.shape.Rank()
	}
	outputRanks := make([]int, len(outputShapes))
	for i, s := range outputShapes {
		outputRanks[i] = s.Rank()
	}

	stmt := fn.addMultiOp(op, outputShapes, operands)
	attrs := map[string]any{
		"call_target_name": target,
		"api_version":      int32(CustomCallAPIVersionStatusReturning),
	}
	if backendConfig != "" {
		attrs["backend_config"] = backendConfig
	}
	if s := renderLayouts(operandLayouts, operandRanks); s != "" {
		attrs["operand_layouts"] = literalStr(s)
	}
	if s := renderLayouts(outputLayouts, outputRanks); s != "" {
		attrs["result_layouts"] = literalStr(s)
	}
	stmt.Attributes = attrs
	return stmt.Outputs, nil
}

// CustomCallAPIVersionTypedFFI is XLA custom-call API version 4: the custom-call
// is an XLA FFI handler, and its backend_config is a dictionary of attributes.
const CustomCallAPIVersionTypedFFI = 4

// CustomCallConfig configures a stablehlo.custom_call emitted by CustomCall.
type CustomCallConfig struct {
	// Target is the name of the custom-call target (call_target_name).
	Target string
	// APIVersion is the XLA custom-call API version: 1 (original), 2 (status
	// returning), 3 (status returning unified) or 4 (typed FFI).
	APIVersion int
	// BackendConfig is the backend configuration of the custom-call; "" omits it.
	// For API versions 1 to 3, it is an opaque string (often JSON or a serialized
	// proto), emitted as a string attribute. For API version 4, it is the text of
	// an MLIR dictionary attribute, emitted as is: for example
	// `{grid = 1 : i64, name = "kernel"}`.
	BackendConfig string
	// OperandLayouts and OutputLayouts are the minor-to-major dimension orders
	// of the operands and of the outputs (see CustomCallV2). A nil slice omits
	// the attribute.
	OperandLayouts, OutputLayouts [][]int
	// Aliases maps the index of an operand to the index of the output that
	// reuses its buffer (output_operand_aliases).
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
	if config.APIVersion < 1 || config.APIVersion > CustomCallAPIVersionTypedFFI {
		return nil, errors.Errorf("%s: invalid API version %d", op, config.APIVersion)
	}
	if fn.Returned {
		return nil, errors.Errorf("cannot add operation %s after returning, in function %q", op, fn.Name)
	}
	for i, v := range operands {
		if v == nil {
			return nil, errors.Errorf("%s: operand #%d is nil", op, i)
		}
		if !isAncestor(v.fn, fn) {
			return nil, errors.Errorf("%s: operand #%d is from incompatible function %q (expected %q or ancestor)", op, i, v.fn.Name, fn.Name)
		}
	}
	if config.OperandLayouts != nil && len(config.OperandLayouts) != len(operands) {
		return nil, errors.Errorf("%s: got %d operand layouts for %d operands", op, len(config.OperandLayouts), len(operands))
	}
	if config.OutputLayouts != nil && len(config.OutputLayouts) != len(outputShapes) {
		return nil, errors.Errorf("%s: got %d output layouts for %d outputs", op, len(config.OutputLayouts), len(outputShapes))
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
	operandRanks := make([]int, len(operands))
	for i, v := range operands {
		operandRanks[i] = v.shape.Rank()
	}
	outputRanks := make([]int, len(outputShapes))
	for i, s := range outputShapes {
		outputRanks[i] = s.Rank()
	}
	if s := renderLayouts(config.OperandLayouts, operandRanks); s != "" {
		attrs["operand_layouts"] = literalStr(s)
	}
	if s := renderLayouts(config.OutputLayouts, outputRanks); s != "" {
		attrs["result_layouts"] = literalStr(s)
	}
	if len(config.Aliases) > 0 {
		aliases, err := renderOutputOperandAliases(config.Aliases, len(operands), len(outputShapes))
		if err != nil {
			return nil, err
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
// output Value per output shape, in order.
func CustomCall(config CustomCallConfig, operands []*Value, outputShapes []shapes.Shape) ([]*Value, error) {
	op := optypes.CustomCall
	if len(operands) == 0 {
		return nil, errors.Errorf("%s requires at least one operand", op)
	}
	fn, err := innerMostFunction(operands...)
	if err != nil {
		return nil, err
	}
	return fn.CustomCall(config, operands, outputShapes)
}

// renderOutputOperandAliases renders the output_operand_aliases attribute of a
// custom-call with numOperands operands and numOutputs outputs. Outputs are
// elements of a tuple when there are several of them.
func renderOutputOperandAliases(aliases map[int]int, numOperands, numOutputs int) (string, error) {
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
