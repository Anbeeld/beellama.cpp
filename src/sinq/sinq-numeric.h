#pragma once
#include <stdexcept>
namespace sinq {
inline void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
}
