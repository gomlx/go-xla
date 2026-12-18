// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package xla

import (
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// TestClosureParentOnlyOpsStayInClosure verifies that calling ops on a closure Function with
// operands all coming from a parent Function emits those ops inside the closure (not hoisted
// into the parent), and that referencing a sibling closure's value returns an error.
func TestClosureParentOnlyOpsStayInClosure(t *testing.T) {
	b, err := New("cpu")
	if err != nil {
		t.Skipf("CPU plugin not available: %v", err)
	}
	defer b.Finalize()

	builder := b.Builder("test_closure_placement").(*Builder)
	mainFn := builder.Main()

	pred, err := mainFn.Parameter("pred", shapes.Make(dtypes.Bool), nil)
	if err != nil {
		t.Fatalf("Parameter(pred): %v", err)
	}
	x, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 3), nil)
	if err != nil {
		t.Fatalf("Parameter(x): %v", err)
	}
	y, err := mainFn.Parameter("y", shapes.Make(dtypes.Float32), nil)
	if err != nil {
		t.Fatalf("Parameter(y): %v", err)
	}

	trueBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("Closure(true): %v", err)
	}
	// Both operands come from mainFn, and y requires broadcasting.
	quot, err := trueBranch.Div(x, y)
	if err != nil {
		t.Fatalf("trueBranch.Div: %v", err)
	}
	if err := trueBranch.Return([]compute.Value{quot}, nil); err != nil {
		t.Fatalf("trueBranch.Return: %v", err)
	}

	falseBranch, err := mainFn.Closure()
	if err != nil {
		t.Fatalf("Closure(false): %v", err)
	}
	// Referencing a value from sibling trueBranch must fail.
	if _, err := falseBranch.Neg(quot); err == nil {
		t.Fatal("expected error referencing sibling closure value, got nil")
	}
	if err := falseBranch.Return([]compute.Value{x}, nil); err != nil {
		t.Fatalf("falseBranch.Return: %v", err)
	}

	outs, err := mainFn.If(pred, trueBranch, falseBranch)
	if err != nil {
		t.Fatalf("mainFn.If: %v", err)
	}
	if err := mainFn.Return(outs, nil); err != nil {
		t.Fatalf("mainFn.Return: %v", err)
	}

	programBytes, err := builder.builder.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	program := string(programBytes)

	ifIdx := strings.Index(program, `"stablehlo.if"`)
	bcastIdx := strings.Index(program, `"stablehlo.broadcast_in_dim"`)
	divIdx := strings.Index(program, `"stablehlo.divide"`)
	if ifIdx == -1 || bcastIdx == -1 || divIdx == -1 {
		t.Fatalf("missing expected ops in StableHLO program:\n%s", program)
	}
	if bcastIdx < ifIdx || divIdx < ifIdx {
		t.Fatalf("expected broadcast_in_dim and divide inside stablehlo.if region, not hoisted to main:\n%s", program)
	}
}
