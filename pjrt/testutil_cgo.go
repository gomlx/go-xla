// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package pjrt

// This file holds test helpers that need CGO: they can't be in a _test.go file, because Go doesn't support CGO there.

/*
#include <stdint.h>
#include <string.h>
#include "pjrt_c_api.h"

static PJRT_Error* createErrorBuffer(const PJRT_Api* api, PJRT_Client* client,
    PJRT_Device* device, const char* error_message, PJRT_Buffer** out_buffer) {
	PJRT_Device_DefaultMemory_Args mem_args = {0};
	mem_args.struct_size = PJRT_Device_DefaultMemory_Args_STRUCT_SIZE;
	mem_args.device = device;
	PJRT_Error* err = api->PJRT_Device_DefaultMemory(&mem_args);
	if (err) {
		return err;
	}
	int64_t dims[1] = {1};
	// Older CPU plugins (e.g. v0.114.0) abort if the shape has no layout.
	int64_t minor_to_major[1] = {0};
	PJRT_Buffer_MemoryLayout layout = {0};
	layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
	layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
	layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
	layout.tiled.minor_to_major = minor_to_major;
	layout.tiled.minor_to_major_size = 1;
	PJRT_Client_CreateErrorBuffer_Args args = {0};
	args.struct_size = PJRT_Client_CreateErrorBuffer_Args_STRUCT_SIZE;
	args.client = client;
	args.error_code = PJRT_Error_Code_INTERNAL;
	args.error_message = error_message;
	args.error_message_size = strlen(error_message);
	args.shape_dims = dims;
	args.shape_num_dims = 1;
	args.shape_element_type = PJRT_Buffer_Type_F32;
	args.shape_layout = &layout;
	args.memory = mem_args.memory;
	err = api->PJRT_Client_CreateErrorBuffer(&args);
	if (err) {
		return err;
	}
	*out_buffer = args.buffer;
	return NULL;
}
*/
import "C"

// newErrorBuffer creates a buffer on the first addressable device, whose ready event fails with errorMessage.
// Here for the purpose of testing.
func newErrorBuffer(client *Client, errorMessage string) (*Buffer, error) {
	if !client.client.lifecycle.Enter() {
		return nil, errClientDestroyed("newErrorBuffer")
	}
	defer client.client.lifecycle.Leave()

	cErrorMessage := C.CString(errorMessage)
	defer cFree(cErrorMessage)
	var cBuffer *C.PJRT_Buffer
	err := toError(client.plugin, C.createErrorBuffer(client.plugin.api, client.client.c,
		client.AddressableDevices()[0].cDevice, cErrorMessage, &cBuffer))
	if err != nil {
		return nil, err
	}
	return newBufferLocked(client, cBuffer), nil
}
