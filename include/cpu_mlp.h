#pragma once

#include <cstdint>

struct CpuBenchResult {
	double avg_us;
	double throughput;
	double gops;
	int32_t checksum;
};

// Plain scalar C++ reference for the 3-layer MLP (256->256->256->128)
// Used to verify GNA 2.0 hardware output logits bit-for-bit
void cpu_mlp_reference(
	const int16_t* input,
	const int8_t* w1, const int32_t* b1,
	const int8_t* w2, const int32_t* b2,
	const int8_t* w3, const int32_t* b3,
	int32_t* logits_out);

// Single-core SSE4.2 (pmaddubsw + pmaddwd) benchmark on the same weights & biases
CpuBenchResult cpu_mlp_sse42_bench(
	const int16_t* input_init,
	const int8_t* w1, const int32_t* b1,
	const int8_t* w2, const int32_t* b2,
	const int8_t* w3, const int32_t* b3,
	int iters);
