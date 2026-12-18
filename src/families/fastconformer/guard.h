#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vocabulary.h"

namespace fastconformer {

/** An operation of difflib.SequenceMatcher.get_opcodes(): what a[i1:i2] is to b[j1:j2]. */
struct Opcode {
    enum class Tag { Equal, Replace, Delete, Insert };
    Tag tag;
    size_t i1, i2, j1, j2;
};

/**
 * The operations that turn `a` into `b` as difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() of CPython
 * 3.11 gives them: the longest run the two have in common, of equally long ones the one that ends first in `a` and then
 * in `b`, then the same on each side of it, the runs joined where they meet.
 */
std::vector<Opcode> opcodes(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b);

/**
 * `boosted`, decoded with the words of `vocabulary` boosted, where it agrees with `plain`, decoded without them, or where
 * it makes a bounded edit that holds a listed word; elsewhere `plain` (guarded() of Haas-ASR's boosting.py). The
 * operations that touch each word found in `boosted`, joined where two words share one, take the boosted text or the
 * plain one whole, so that no word mixes the two, and take the plain one where the edit crosses clause punctuation the
 * boosted text drops, inserts a whole word of more than two characters alone, grows by more than three characters
 * beyond the plain text's length by script, or swallows more than four characters beyond the boosted text's spoken
 * length. So a word the boost wrote without the audio's support goes back to what was read without it, and speech the
 * boost skipped after a word comes back. Both texts are UTF-8.
 */
std::string guarded(const std::string & plain, const std::string & boosted, const Vocabulary & vocabulary);

/**
 * Whether any frame of `frame` samples of `samples`, the last padded with zeros, has a root mean square of at least
 * `rms`, as has_speech() of boosting.py computes it with NumPy in float32: the squares of a frame summed in the order
 * NumPy sums a row, divided by the frame's length, and the square root compared with `rms`.
 */
bool has_speech(const std::vector<float> & samples, float rms, size_t frame);

}  // namespace fastconformer
