// Byte-level BPE tokenizer compatible with the Qwen3.5 tokenizer.json.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct ik_tokenizer ik_tokenizer;

ik_tokenizer *ik_tok_load_file(const char *path);
ik_tokenizer *ik_tok_load_blob(const uint8_t *data, size_t size);
void ik_tok_free(ik_tokenizer *t);

// Encode UTF-8 text. If parse_special, added tokens (e.g. <|im_start|>) in the
// text are mapped to their ids. Returns number of tokens written (<= max).
int ik_tok_encode(const ik_tokenizer *t, const char *text, int parse_special, int *out, int max);
// Raw bytes of a token (not NUL terminated).
const char *ik_tok_piece(const ik_tokenizer *t, int id, int *len);
int ik_tok_vocab(const ik_tokenizer *t);
int ik_tok_eos(const ik_tokenizer *t);
int ik_tok_find(const ik_tokenizer *t, const char *added_token); // -1 if not found
int ik_tok_is_special(const ik_tokenizer *t, int id);
