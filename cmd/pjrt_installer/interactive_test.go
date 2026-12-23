// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"reflect"
	"runtime"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/huh"
)

// stepModel sends msg to m and drains any synchronous internal messages (like nextFieldMsg / nextGroupMsg)
// while skipping timer-based commands such as cursor blink ticks.
func stepModel(m *formModel, msg tea.Msg) bool {
	queue := []tea.Msg{msg}
	quit := false
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if _, isQuit := cur.(tea.QuitMsg); isQuit {
			quit = true
			continue
		}
		_, cmd := m.Update(cur)
		if cmd == nil {
			continue
		}
		queue = append(queue, collectSyncMsgs(cmd)...)
	}
	return quit
}

func collectSyncMsgs(cmd tea.Cmd) []tea.Msg {
	if cmd == nil {
		return nil
	}
	if fn := runtime.FuncForPC(reflect.ValueOf(cmd).Pointer()); fn != nil {
		name := fn.Name()
		// Skip timer/terminal commands that sleep or block.
		if strings.Contains(name, "Blink") || strings.Contains(name, "Tick") || strings.Contains(name, "WindowSize") {
			return nil
		}
	}
	msg := cmd()
	if msg == nil {
		return nil
	}
	switch v := msg.(type) {
	case tea.BatchMsg:
		var out []tea.Msg
		for _, sub := range v {
			out = append(out, collectSyncMsgs(sub)...)
		}
		return out
	default:
		tName := reflect.TypeOf(msg).String()
		if strings.Contains(tName, "Blink") || strings.Contains(tName, "blink") {
			return nil
		}
		return []tea.Msg{msg}
	}
}

func makePathQuestion(initial string) Question {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	fs.String("path", initial, "Installation base path.")
	return Question{
		Title:        "Path where to install",
		Flag:         fs.Lookup("path"),
		Values:       []string{"/usr/local/lib", "/home/user/.local/lib"},
		CustomValues: true,
	}
}

func initTestForm(q Question) (*formModel, *string, *string) {
	theme := huh.ThemeCharm()
	keyMap := newQuestionKeyMap()
	m, val, customVal := newQuestionForm(2, 3, q, theme, keyMap)
	m.Init()
	stepModel(m, tea.WindowSizeMsg{Width: 100, Height: 30})
	return m, val, customVal
}

func TestQuestionFormPresetSelection(t *testing.T) {
	m, val, _ := initTestForm(makePathQuestion(""))

	// Move down once to "/home/user/.local/lib" and press Enter.
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	quit := stepModel(m, tea.KeyMsg{Type: tea.KeyEnter})

	if !quit {
		t.Fatalf("expected form to quit after selecting preset option")
	}
	if m.IsEscExit {
		t.Fatalf("unexpected IsEscExit=true")
	}
	if m.form.State != huh.StateCompleted {
		t.Fatalf("expected StateCompleted, got %v", m.form.State)
	}
	if *val != "/home/user/.local/lib" {
		t.Fatalf("expected '/home/user/.local/lib', got %q", *val)
	}
}

func TestQuestionFormOtherPathInSingleForm(t *testing.T) {
	m, val, customVal := initTestForm(makePathQuestion(""))

	// Move down twice to "… other …" and press Enter -> should transition to Input group in the same form.
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	quit := stepModel(m, tea.KeyMsg{Type: tea.KeyEnter})
	if quit {
		t.Fatalf("expected form to remain open on custom Input group")
	}
	if _, ok := m.form.GetFocusedField().(*huh.Input); !ok {
		t.Fatalf("expected focused field to be *huh.Input, got %T", m.form.GetFocusedField())
	}

	// Type a path containing 'q' to ensure 'q' does not abort when typing in Input.
	for _, r := range "/opt/qux/pjrt" {
		if stepModel(m, tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{r}}) {
			t.Fatalf("form unexpectedly quit while typing %q", string(r))
		}
	}

	// Submit with Enter.
	quit = stepModel(m, tea.KeyMsg{Type: tea.KeyEnter})
	if !quit {
		t.Fatalf("expected form to quit after submitting custom path")
	}
	if m.form.State != huh.StateCompleted {
		t.Fatalf("expected StateCompleted, got %v", m.form.State)
	}
	if *val != ReservedCustomValue {
		t.Fatalf("expected value=%q, got %q", ReservedCustomValue, *val)
	}
	if *customVal != "/opt/qux/pjrt" {
		t.Fatalf("expected customValue='/opt/qux/pjrt', got %q", *customVal)
	}
}

func TestQuestionFormEscFromCustomInputReturnsToSelect(t *testing.T) {
	m, val, _ := initTestForm(makePathQuestion(""))

	// Select "… other …" and enter the Input group.
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m, tea.KeyMsg{Type: tea.KeyEnter})
	if _, ok := m.form.GetFocusedField().(*huh.Input); !ok {
		t.Fatalf("expected focused field to be *huh.Input, got %T", m.form.GetFocusedField())
	}

	// Press Esc in Input -> should go back to Select group, NOT exit the form.
	quit := stepModel(m, tea.KeyMsg{Type: tea.KeyEsc})
	if quit || m.IsEscExit {
		t.Fatalf("expected Esc on Input to return to Select group, not exit (quit=%v, IsEscExit=%v)", quit, m.IsEscExit)
	}
	if _, ok := m.form.GetFocusedField().(*huh.Select[string]); !ok {
		t.Fatalf("expected focused field to return to *huh.Select[string], got %T", m.form.GetFocusedField())
	}

	// Move up to "/home/user/.local/lib" and submit.
	stepModel(m, tea.KeyMsg{Type: tea.KeyUp})
	quit = stepModel(m, tea.KeyMsg{Type: tea.KeyEnter})
	if !quit || m.form.State != huh.StateCompleted {
		t.Fatalf("expected form to complete after choosing preset option (quit=%v, state=%v)", quit, m.form.State)
	}
	if *val != "/home/user/.local/lib" {
		t.Fatalf("expected '/home/user/.local/lib', got %q", *val)
	}
}

func TestQuestionFormEscOnSelectWhenOtherHighlighted(t *testing.T) {
	m, _, _ := initTestForm(makePathQuestion(""))

	// Highlight "… other …" and press Esc -> should exit with IsEscExit=true and empty View().
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m, tea.KeyMsg{Type: tea.KeyDown})
	quit := stepModel(m, tea.KeyMsg{Type: tea.KeyEsc})
	if !quit || !m.IsEscExit {
		t.Fatalf("expected Esc on Select to exit with IsEscExit=true (quit=%v, IsEscExit=%v)", quit, m.IsEscExit)
	}
	if v := m.View(); v != "" {
		t.Fatalf("expected empty View() on esc exit, got %q", v)
	}
}

func TestQuestionFormQuitKeys(t *testing.T) {
	// 'q' on Select aborts.
	m, _, _ := initTestForm(makePathQuestion(""))
	quit := stepModel(m, tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune{'q'}})
	if !quit || m.form.State != huh.StateAborted {
		t.Fatalf("expected 'q' on Select to abort (quit=%v, state=%v)", quit, m.form.State)
	}
	if v := m.View(); v != "" {
		t.Fatalf("expected empty View() on abort, got %q", v)
	}

	// 'ctrl+c' on Input aborts.
	m2, _, _ := initTestForm(makePathQuestion(""))
	stepModel(m2, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m2, tea.KeyMsg{Type: tea.KeyDown})
	stepModel(m2, tea.KeyMsg{Type: tea.KeyEnter})
	quit = stepModel(m2, tea.KeyMsg{Type: tea.KeyCtrlC})
	if !quit || m2.form.State != huh.StateAborted {
		t.Fatalf("expected ctrl+c on Input to abort (quit=%v, state=%v)", quit, m2.form.State)
	}
}

func TestQuestionFormPrefillsExistingCustomValue(t *testing.T) {
	m, val, customVal := initTestForm(makePathQuestion("/opt/custom/path"))

	if *val != ReservedCustomValue {
		t.Fatalf("expected initial value=%q, got %q", ReservedCustomValue, *val)
	}
	if *customVal != "/opt/custom/path" {
		t.Fatalf("expected prefilled customValue='/opt/custom/path', got %q", *customVal)
	}

	// Pressing Enter twice confirms "… other …" and then submits the prefilled custom value.
	if stepModel(m, tea.KeyMsg{Type: tea.KeyEnter}) {
		t.Fatalf("expected first Enter to advance to Input group")
	}
	if !stepModel(m, tea.KeyMsg{Type: tea.KeyEnter}) {
		t.Fatalf("expected second Enter to submit form")
	}
	if m.form.State != huh.StateCompleted || *customVal != "/opt/custom/path" {
		t.Fatalf("unexpected result: state=%v, customVal=%q", m.form.State, *customVal)
	}
}
