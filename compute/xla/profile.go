// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package xla

import (
	"github.com/gomlx/compute/profile"
	"github.com/pkg/errors"
)

var _ profile.BackendProfiler = (*Backend)(nil)

// AttachProfiler implements profile.BackendProfiler.
func (backend *Backend) AttachProfiler(session *profile.Session) error {
	if err := backend.CheckValid(); err != nil {
		return err
	}
	if !backend.profileSession.CompareAndSwap(nil, session) {
		return errors.Errorf("backend %q: AttachProfiler: another profiling session is already attached", BackendName)
	}
	return nil
}

// DetachProfiler implements profile.BackendProfiler.
func (backend *Backend) DetachProfiler(session *profile.Session) error {
	backend.profileSession.CompareAndSwap(session, nil)
	return nil
}

// HasAnnotatedExecutables implements profile.BackendProfiler.
func (backend *Backend) HasAnnotatedExecutables() (hasCompiled bool, hasAnnotations bool) {
	return backend.compiledExecCount.Load() > 0, backend.annotatedExecCount.Load() > 0
}
