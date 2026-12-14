#pragma once

#include <cstdint>
#include <string>

namespace orb {

/// Category of an I/O failure. The human-readable details are in IoError::message.
enum class IoErrc : uint8_t {
  NotFound,    ///< A required file or directory does not exist.
  OpenFailed,  ///< A file exists (or should be created) but cannot be opened or written.
  Malformed,   ///< File content does not follow the expected format.
  Unmatched,   ///< Left/right timestamps do not pair up.
  ImageRead,   ///< An image file cannot be decoded.
  Invalid,     ///< An argument breaks the contract of the call (bad calibration, empty or wrong-size image).
};

/// Error type used by every `std::expected` in the io module. No exceptions are thrown for I/O failures.
struct IoError final {
  IoErrc code;
  std::string message;
};

}  // namespace orb
