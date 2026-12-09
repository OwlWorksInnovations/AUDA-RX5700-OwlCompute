// Reverse-mode autograd lives on Tensor/Node and is implemented in tensor.cpp and ops.cpp.
// This translation unit is intentionally kept as a stable place for future graph
// scheduling (topological fusion, gradient checkpointing, etc.).
#include "owl/tensor.hpp"

namespace owl {
// Reserved for graph-level optimisations.
}
