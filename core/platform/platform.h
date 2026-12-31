// platform.h — Cross-platform OS abstraction umbrella for NimbleChonk (Linux + Win32).
#pragma once

#include <cstdint>
#include <string>

#include "cpu.h"
#include "dl.h"
#include "fs.h"
#include "io.h"
#include "mem.h"

namespace nc::plat {

// Last OS error code on the calling thread (errno on Linux, GetLastError on Win32).
uint32_t last_error();

// Human-readable description for an OS error code returned by platform calls.
std::string error_string(uint32_t err);

} // namespace nc::plat
