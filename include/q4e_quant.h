#pragma once

#include <stdbool.h>
#include <stdint.h>

// decode n elements of a GGUF tensor type to float; n must be a multiple of the block size of the type
// returns false if the type is not supported
bool q4e_dequant(uint32_t type, const void * src, float * dst, uint64_t n);
