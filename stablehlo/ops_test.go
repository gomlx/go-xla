package stablehlo

import (
	"strings"
	"testing"
)

func TestInnerMostFunction(t *testing.T) {
	b := New(t.Name())
	fn := b.Main()

	// Create a nested function (closure)
	closureFn := fn.Closure()

	// Create a double nested function
	doubleNestedFn := closureFn.Closure()

	// Values
	valFn := must1(fn.ConstantFromScalar(1.0))
	valClosure := must1(closureFn.ConstantFromScalar(1.0))
	valDoubleNested := must1(doubleNestedFn.ConstantFromScalar(1.0))

	// Sibling function (incompatible with closureFn)
	siblingFn := fn.Closure()
	valSibling := must1(siblingFn.ConstantFromScalar(1.0))

	t.Run("single operand", func(t *testing.T) {
		got, err := innerMostFunction(valFn)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != fn {
			t.Errorf("expected %q, got %q", fn.Name, got.Name)
		}
	})

	t.Run("same function", func(t *testing.T) {
		got, err := innerMostFunction(valFn, valFn)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != fn {
			t.Errorf("expected %q, got %q", fn.Name, got.Name)
		}
	})

	t.Run("parent and child", func(t *testing.T) {
		got, err := innerMostFunction(valFn, valClosure)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != closureFn {
			t.Errorf("expected %q (child), got %q", closureFn.Name, got.Name)
		}
	})

	t.Run("child and parent", func(t *testing.T) {
		got, err := innerMostFunction(valClosure, valFn)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != closureFn {
			t.Errorf("expected %q (child), got %q", closureFn.Name, got.Name)
		}
	})

	t.Run("nested hierarchy", func(t *testing.T) {
		got, err := innerMostFunction(valFn, valClosure, valDoubleNested)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != doubleNestedFn {
			t.Errorf("expected %q (deepest), got %q", doubleNestedFn.Name, got.Name)
		}
	})

	t.Run("incompatible siblings", func(t *testing.T) {
		_, err := innerMostFunction(valClosure, valSibling)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "incompatible functions") {
			t.Errorf("error message %q does not contain expected substring", err.Error())
		}
	})

	t.Run("incompatible parent and sibling's child", func(t *testing.T) {
		// valFn is parent of both, but if we compare valClosure and valSibling, it fails.
		// If we compare valFn and valSibling, it works (valSibling is child).
		// Comparing valDoubleNested (child of closureFn) and valSibling (child of fn).
		// Neither is ancestor.
		_, err := innerMostFunction(valDoubleNested, valSibling)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
	})
}

func TestParentScopeCapture(t *testing.T) {
	t.Run("binaryOp accepts parent and child in both orders", func(t *testing.T) {
		b := New(t.Name())
		fn := b.Main()
		parentVal := must1(fn.ConstantFromScalar(float32(10.0)))

		closure := fn.Closure()
		childVal := must1(closure.ConstantFromScalar(float32(2.0)))

		// Both (child, parent) and (parent, child) must land in closure.
		q1, err := Divide(childVal, parentVal)
		if err != nil {
			t.Fatalf("Divide(child, parent) failed: %v", err)
		}
		if q1.Function() != closure {
			t.Errorf("expected Divide(child, parent) in closure %q, got %q", closure.Name, q1.Function().Name)
		}

		q2, err := Divide(parentVal, childVal)
		if err != nil {
			t.Fatalf("Divide(parent, child) failed: %v", err)
		}
		if q2.Function() != closure {
			t.Errorf("expected Divide(parent, child) in closure %q, got %q", closure.Name, q2.Function().Name)
		}

		sum, err := Add(q1, q2)
		if err != nil {
			t.Fatalf("Add(q1, q2) failed: %v", err)
		}
		if err := closure.Return(sum); err != nil {
			t.Fatalf("closure.Return failed: %v", err)
		}
	})

	t.Run("binaryOp rejects sibling closures", func(t *testing.T) {
		b := New(t.Name())
		fn := b.Main()
		c1 := fn.Closure()
		c2 := fn.Closure()
		v1 := must1(c1.ConstantFromScalar(float32(1.0)))
		v2 := must1(c2.ConstantFromScalar(float32(2.0)))
		if _, err := Divide(v1, v2); err == nil {
			t.Fatal("expected error for Divide across sibling closures, got nil")
		}
	})

	t.Run("Return allows ancestor value and rejects sibling or child", func(t *testing.T) {
		b := New(t.Name())
		fn := b.Main()
		parentVal := must1(fn.ConstantFromScalar(float32(1.0)))

		c1 := fn.Closure()
		c1Val := must1(c1.ConstantFromScalar(float32(2.0)))
		c2 := fn.Closure()

		if err := c2.Return(c1Val); err == nil {
			t.Fatal("expected error returning sibling closure value, got nil")
		}
		if err := fn.Return(c1Val); err == nil {
			t.Fatal("expected error returning child closure value from parent, got nil")
		}
		if err := c1.Return(parentVal); err != nil {
			t.Fatalf("expected closure Return of parent value to succeed, got: %v", err)
		}
	})

	t.Run("UseParentValue preserves OpName and scopes unary ops to closure", func(t *testing.T) {
		b := New(t.Name())
		fn := b.Main()
		parentConst := must1(fn.ConstantFromScalar(float32(5.0)))

		closure := fn.Closure()
		captured, err := closure.UseParentValue(parentConst)
		if err != nil {
			t.Fatalf("UseParentValue failed: %v", err)
		}
		if captured.Function() != closure {
			t.Errorf("expected captured value in %q, got %q", closure.Name, captured.Function().Name)
		}
		if captured.OpName() != parentConst.OpName() {
			t.Errorf("expected OpName %q, got %q", parentConst.OpName(), captured.OpName())
		}
		neg, err := Negate(captured)
		if err != nil {
			t.Fatalf("Negate failed: %v", err)
		}
		if neg.Function() != closure {
			t.Errorf("expected Negate in %q, got %q", closure.Name, neg.Function().Name)
		}
	})
}
