#include "cpu_mlp.h"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstring>

namespace {

constexpr int IN_DIM = 256;
constexpr int H1_DIM = 256;
constexpr int H2_DIM = 256;
constexpr int OUT_DIM = 128;

// SSE4.2 integer dot product: 16x (u8 * i8) -> 8x i16 -> 4x i32
// Note: inputs are clamped to [0, 127], so u8 and i16 values are identical
// and intermediate i16 pair-sums (max 2 * 127 * 127 = 32,258) never saturate.
static inline int32_t dot_u8_i8_sse(const uint8_t* a, const int8_t* b, int n) {
	__m128i acc = _mm_setzero_si128();
	const __m128i ones = _mm_set1_epi16(1);

	for (int i = 0; i < n; i += 16) {
		__m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
		__m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
		__m128i prod16 = _mm_maddubs_epi16(va, vb);
		__m128i prod32 = _mm_madd_epi16(prod16, ones);
		acc = _mm_add_epi32(acc, prod32);
	}

	acc = _mm_hadd_epi32(acc, acc);
	acc = _mm_hadd_epi32(acc, acc);
	return _mm_cvtsi128_si32(acc);
}

static void fc_relu_sse(const uint8_t* in, const int8_t* w, const int32_t* b,
	uint8_t* out, int in_dim, int out_dim) {
	for (int o = 0; o < out_dim; ++o) {
		int32_t sum = dot_u8_i8_sse(in, w + o * in_dim, in_dim) + b[o];
		out[o] = static_cast<uint8_t>(std::clamp(sum >> 8, 0, 127));
	}
}

static void fc_logits_sse(const uint8_t* in, const int8_t* w, const int32_t* b,
	int32_t* out, int in_dim, int out_dim) {
	for (int o = 0; o < out_dim; ++o) {
		out[o] = dot_u8_i8_sse(in, w + o * in_dim, in_dim) + b[o];
	}
}

} // namespace

void cpu_mlp_reference(
	const int16_t* input,
	const int8_t* w1, const int32_t* b1,
	const int8_t* w2, const int32_t* b2,
	const int8_t* w3, const int32_t* b3,
	int32_t* logits_out) {
	int16_t h1[H1_DIM];
	int16_t h2[H2_DIM];

	// Layer 0: 256 -> 256 + ReLU (clamp(sum >> 8, 0, 127))
	for (int o = 0; o < H1_DIM; ++o) {
		int32_t sum = b1[o];
		for (int i = 0; i < IN_DIM; ++i) {
			sum += static_cast<int32_t>(input[i]) * static_cast<int32_t>(w1[o * IN_DIM + i]);
		}
		h1[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
	}

	// Layer 1: 256 -> 256 + ReLU
	for (int o = 0; o < H2_DIM; ++o) {
		int32_t sum = b2[o];
		for (int i = 0; i < H1_DIM; ++i) {
			sum += static_cast<int32_t>(h1[i]) * static_cast<int32_t>(w2[o * H1_DIM + i]);
		}
		h2[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
	}

	// Layer 2: 256 -> 128 raw INT32 logits
	for (int o = 0; o < OUT_DIM; ++o) {
		int32_t sum = b3[o];
		for (int i = 0; i < H2_DIM; ++i) {
			sum += static_cast<int32_t>(h2[i]) * static_cast<int32_t>(w3[o * H2_DIM + i]);
		}
		logits_out[o] = sum;
	}
}

CpuBenchResult cpu_mlp_sse42_bench(
	const int16_t* input_init,
	const int8_t* w1, const int32_t* b1,
	const int8_t* w2, const int32_t* b2,
	const int8_t* w3, const int32_t* b3,
	int iters) {
	alignas(16) uint8_t in_u8[IN_DIM];
	alignas(16) uint8_t h1[H1_DIM];
	alignas(16) uint8_t h2[H2_DIM];
	alignas(16) int32_t logits[OUT_DIM];

	for (int i = 0; i < IN_DIM; ++i) {
		in_u8[i] = static_cast<uint8_t>(std::clamp<int>(input_init[i], 0, 127));
	}

	// Warmup: ramp CPU to burst clock and populate L2 cache
	volatile int32_t sink = 0;
	for (int i = 0; i < 2000; ++i) {
		fc_relu_sse(in_u8, w1, b1, h1, IN_DIM, H1_DIM);
		fc_relu_sse(h1, w2, b2, h2, H1_DIM, H2_DIM);
		fc_logits_sse(h2, w3, b3, logits, H2_DIM, OUT_DIM);
		sink += logits[0];
	}

	auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < iters; ++i) {
		in_u8[0] = static_cast<uint8_t>(i & 127);
		fc_relu_sse(in_u8, w1, b1, h1, IN_DIM, H1_DIM);
		fc_relu_sse(h1, w2, b2, h2, H1_DIM, H2_DIM);
		fc_logits_sse(h2, w3, b3, logits, H2_DIM, OUT_DIM);
		sink += logits[i & (OUT_DIM - 1)];
	}
	auto t1 = std::chrono::steady_clock::now();

	double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
	double avg_us = total_us / iters;
	double macs = (IN_DIM * H1_DIM) + (H1_DIM * H2_DIM) + (H2_DIM * OUT_DIM);

	CpuBenchResult res{};
	res.avg_us = avg_us;
	res.throughput = 1e6 / avg_us;
	res.gops = (macs * 2.0) / (avg_us * 1e3);
	res.checksum = sink;
	return res;
}
