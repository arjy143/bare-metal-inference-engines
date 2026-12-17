#pragma once
#include "gguf.h"
extern "C" {
#include "tokenizer.h"
}
ik_tokenizer *tokenizer_from_gguf(const Gguf &g);
