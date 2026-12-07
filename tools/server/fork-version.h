#pragma once

// fork version (funkylang/llama.cpp)
// updated on every fork commit with the ACTUAL current time at update (strict ordering);
// printed as the first startup message of llama-server so the running build can be identified

static const char * FORK_VERSION = "2026-12-07 11:20:05 Zero external KV buffers in emplace_external to prevent NaNs from uninitialized GPU memory";
