// Converts an ORB-SLAM2 text vocabulary (ORBvoc.txt) to the binary format of `Vocabulary::loadBinary`.
// Usage: vocab_convert <ORBvoc.txt> <ORBvoc.bin>
#include "bow/vocabulary.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <print>
#include <span>
#include <string>

namespace {

int convert(const std::string& input, const std::string& output) {
  const auto vocabulary = orb::Vocabulary::loadText(input);
  if (!vocabulary) {
    std::println(stderr, "error: {}", vocabulary.error().message);
    return 1;
  }
  if (const auto saved = vocabulary->saveBinary(output); !saved) {
    std::println(stderr, "error: {}", saved.error().message);
    return 1;
  }
  std::println("k={} L={} nodes={} words={} -> {}", vocabulary->branching(), vocabulary->levels(),
               vocabulary->nodeCount(), vocabulary->wordCount(), output);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::span<char*> args(argv, static_cast<std::size_t>(argc));
    if (args.size() != 3) {
      std::println(stderr, "usage: {} <ORBvoc.txt> <ORBvoc.bin>", args.empty() ? "vocab_convert" : args.front());
      return 2;
    }
    return convert(args.subspan(1).front(), args.subspan(2).front());
  } catch (const std::exception& error) {
    std::fputs(error.what(), stderr);
    return 1;
  }
}
