// tools/tflm_plan.cc — TensorFlow Lite Micro's own planner on a list of buffers.
//
// Links the unmodified upstream GreedyMemoryPlanner, the planner TFLM's MicroAllocator uses
// by default. Nothing of TFLM is reimplemented here: this file feeds it buffers and prints
// its answer. It places buffers only; no TFLM interpreter, kernel or scratch is involved.
// tools/plan_compare.py fetches the pinned TFLM sources and builds it.
//
//   stdin:  one buffer per line, "size first_used last_used" (bytes; steps inclusive)
//   stdout: the arena size, then one offset per buffer, in input order
#include <cstdio>
#include <vector>

#include "tensorflow/lite/micro/memory_planner/greedy_memory_planner.h"

int main() {
  std::vector<int> size, first, last;
  int s, f, l, got;
  while ((got = std::scanf("%d %d %d", &s, &f, &l)) == 3) {
    size.push_back(s);
    first.push_back(f);
    last.push_back(l);
  }
  if (got != EOF || size.empty()) {
    std::fprintf(stderr, "tflm_plan: bad input\n");
    return 1;
  }
  const int n = static_cast<int>(size.size());

  // The planner keeps its bookkeeping in caller-provided memory.
  std::vector<unsigned char> scratch(static_cast<size_t>(n + 1) *
                                     tflite::GreedyMemoryPlanner::per_buffer_size());
  tflite::GreedyMemoryPlanner planner;
  if (planner.Init(scratch.data(), static_cast<int>(scratch.size())) != kTfLiteOk) return 1;
  for (int i = 0; i < n; ++i) {
    if (planner.AddBuffer(size[i], first[i], last[i]) != kTfLiteOk) return 1;
  }
  std::printf("%zu\n", planner.GetMaximumMemorySize());
  for (int i = 0; i < n; ++i) {
    int offset = -1;
    if (planner.GetOffsetForBuffer(i, &offset) != kTfLiteOk) return 1;
    std::printf("%d\n", offset);
  }
  return 0;
}
