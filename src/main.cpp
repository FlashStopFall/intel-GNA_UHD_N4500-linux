#include "cpu_mlp.h"
#include "gna_vfio.h"
#include "vulkan_mlp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

#ifndef USE_FP16
#define USE_FP16 0
#endif
static constexpr const char* VK_FLT_NAME = USE_FP16 ? "FP16" : "FP32";

int main(int argc, char** argv) {
	if (argc < 2) {
		std::fprintf(stderr, "Usage: sudo taskset -c 0 %s <iommu_group_num> [pci_bdf]\n", argv[0]);
		return 1;
	}

	try {
		std::string group = argv[1];
		std::string bdf = (argc > 2) ? argv[2] : "0000:00:08.0";
		constexpr int ITERS = 1000;
		GnaDevice gna(group, bdf);

		// Independent batch sizes (GNA 2.0 max = 8; tune VK_BATCH here for Intel UHD)
		constexpr uint8_t GNA_BATCH = 8;
		constexpr uint32_t VK_BATCH = 2048;

		// Network dimensions (256 -> 256 -> 256 -> 128)
		constexpr uint16_t IN_DIM = 256;
		constexpr uint16_t H1_DIM = 256;
		constexpr uint16_t H2_DIM = 256;
		constexpr uint16_t OUT_DIM = 128;

		// Non-overlapping virtual addresses inside the 2 MB GNA arena
		constexpr uint32_t VA_LAYERS = 0x002000;
		constexpr uint32_t VA_INPUT = 0x004000;  // 256 * 8 * 2 B = 4 KB
		constexpr uint32_t VA_H1_SUM = 0x005000; // 256 * 8 * 4 B = 8 KB
		constexpr uint32_t VA_H1_OUT = 0x007000; // 256 * 8 * 2 B = 4 KB
		constexpr uint32_t VA_H2_SUM = 0x008000; // 256 * 8 * 4 B = 8 KB
		constexpr uint32_t VA_H2_OUT = 0x00A000; // 256 * 8 * 2 B = 4 KB
		constexpr uint32_t VA_LOGITS = 0x00B000; // 128 * 8 * 4 B = 4 KB
		constexpr uint32_t VA_B1 = 0x00C000;
		constexpr uint32_t VA_B2 = 0x00D000;
		constexpr uint32_t VA_B3 = 0x00E000;
		constexpr uint32_t VA_W1 = 0x010000;
		constexpr uint32_t VA_W2 = 0x020000;
		constexpr uint32_t VA_W3 = 0x030000;
		constexpr uint32_t VA_PWL = 0x040000;

		uint8_t* mem = gna.arena();

		// 3-segment PWL ReLU: clamp(x >> 8, 0, 127)
		auto* pwl = reinterpret_cast<gna_pwl_segment*>(mem + VA_PWL);
		pwl[0] = { static_cast<int32_t>(0x80000000), 0, 0 };
		pwl[1] = { 0, 0, 1 };
		pwl[2] = { 127 << 8, 127, 0 };

		auto* layers = reinterpret_cast<gna_xnn_layer_desc*>(mem + VA_LAYERS);

		// Layer 0: 256 -> 256 + PWL ReLU
		layers[0].op = GNA_OP_AFFINE;
		layers[0].flags = GNA_FLAG_WEIGHT_INT8 | GNA_FLAG_ACT_ENABLE;
		layers[0].n_in_elems = IN_DIM;
		layers[0].n_out_elems = H1_DIM;
		layers[0].n_groups = GNA_BATCH;
		layers[0].n_iters = 1;
		layers[0].n_elems_last = IN_DIM;
		layers[0].pwl_n_segs = 3;
		layers[0].in_buffer = VA_INPUT;
		layers[0].out_buffer = VA_H1_OUT;
		layers[0].out_sum_buffer = VA_H1_SUM;
		layers[0].weight_buffer = VA_W1;
		layers[0].bias_buffer = VA_B1;
		layers[0].pwl_seg_def_buffer = VA_PWL;

		// Layer 1: 256 -> 256 + PWL ReLU
		layers[1].op = GNA_OP_AFFINE;
		layers[1].flags = GNA_FLAG_WEIGHT_INT8 | GNA_FLAG_ACT_ENABLE;
		layers[1].n_in_elems = H1_DIM;
		layers[1].n_out_elems = H2_DIM;
		layers[1].n_groups = GNA_BATCH;
		layers[1].n_iters = 1;
		layers[1].n_elems_last = H1_DIM;
		layers[1].pwl_n_segs = 3;
		layers[1].in_buffer = VA_H1_OUT;
		layers[1].out_buffer = VA_H2_OUT;
		layers[1].out_sum_buffer = VA_H2_SUM;
		layers[1].weight_buffer = VA_W2;
		layers[1].bias_buffer = VA_B2;
		layers[1].pwl_seg_def_buffer = VA_PWL;

		// Layer 2: 256 -> 128 raw INT32 logits
		layers[2].op = GNA_OP_AFFINE;
		layers[2].flags = GNA_FLAG_WEIGHT_INT8;
		layers[2].n_in_elems = H2_DIM;
		layers[2].n_out_elems = OUT_DIM;
		layers[2].n_groups = GNA_BATCH;
		layers[2].n_iters = 1;
		layers[2].n_elems_last = H2_DIM;
		layers[2].in_buffer = VA_H2_OUT;
		layers[2].out_buffer = VA_LOGITS;
		layers[2].out_sum_buffer = VA_LOGITS;
		layers[2].weight_buffer = VA_W3;
		layers[2].bias_buffer = VA_B3;

		// Populate weights, biases, and interleaved [IN_DIM][GNA_BATCH] inputs (seed 42)
		std::mt19937 rng(42);
		std::uniform_int_distribution<int> w_dist(-127, 127);
		std::uniform_int_distribution<int> x_dist(0, 127);

		auto* w1 = reinterpret_cast<int8_t*>(mem + VA_W1);
		auto* w2 = reinterpret_cast<int8_t*>(mem + VA_W2);
		auto* w3 = reinterpret_cast<int8_t*>(mem + VA_W3);
		for (int i = 0; i < H1_DIM * IN_DIM; ++i) w1[i] = static_cast<int8_t>(w_dist(rng));
		for (int i = 0; i < H2_DIM * H1_DIM; ++i) w2[i] = static_cast<int8_t>(w_dist(rng));
		for (int i = 0; i < OUT_DIM * H2_DIM; ++i) w3[i] = static_cast<int8_t>(w_dist(rng));

		std::vector<int32_t> b1_cpu(H1_DIM), b2_cpu(H2_DIM), b3_cpu(OUT_DIM);
		auto init_bias = [&](uint32_t va, std::vector<int32_t>& cpu_vec) {
			auto* b = reinterpret_cast<gna_compound_bias*>(mem + va);
			for (size_t i = 0; i < cpu_vec.size(); ++i) {
				int32_t val = w_dist(rng);
				b[i].bias = val;
				b[i].multiplier = 1;
				cpu_vec[i] = val;
			}
		};
		init_bias(VA_B1, b1_cpu);
		init_bias(VA_B2, b2_cpu);
		init_bias(VA_B3, b3_cpu);

		auto* gna_in = reinterpret_cast<int16_t*>(mem + VA_INPUT);
		auto* gna_logits = reinterpret_cast<int32_t*>(mem + VA_LOGITS);
		for (int i = 0; i < IN_DIM; ++i) {
			for (uint8_t g = 0; g < GNA_BATCH; ++g) {
				gna_in[i * GNA_BATCH + g] = static_cast<int16_t>(x_dist(rng));
			}
		}

		// Initialize INT8 Vulkan compute engine with VK_BATCH
		VulkanMlp vk("shaders/mlp_int8.spv", IN_DIM, H1_DIM, H2_DIM, OUT_DIM, VK_BATCH, false);
		vk.upload_weights_and_biases(w1, b1_cpu.data(), w2, b2_cpu.data(), w3, b3_cpu.data());
		int16_t* vk_in = vk.input_ptr();
		const int32_t* vk_logits = vk.logits_ptr();

		// Mirror lanes 0..GNA_BATCH-1 so g0..g7 match GNA 1:1; fill remaining lanes with random inputs
		for (int i = 0; i < IN_DIM; ++i) {
			for (uint32_t g = 0; g < VK_BATCH; ++g) {
				if (g < GNA_BATCH) {
					vk_in[i * VK_BATCH + g] = gna_in[i * GNA_BATCH + g];
				} else {
					vk_in[i * VK_BATCH + g] = static_cast<int16_t>(x_dist(rng));
				}
			}
		}

		// Initialize FP32/FP16 Vulkan compute engine with the exact same weights, biases, and inputs
		VulkanMlp vk_fp32("shaders/mlp_fp32.spv", IN_DIM, H1_DIM, H2_DIM, OUT_DIM, VK_BATCH, true);
		std::vector<float> w1_f(H1_DIM * IN_DIM), w2_f(H2_DIM * H1_DIM), w3_f(OUT_DIM * H2_DIM);
		std::vector<float> b1_f(H1_DIM), b2_f(H2_DIM), b3_f(OUT_DIM);
		for (size_t i = 0; i < w1_f.size(); ++i) w1_f[i] = static_cast<float>(w1[i]);
		for (size_t i = 0; i < w2_f.size(); ++i) w2_f[i] = static_cast<float>(w2[i]);
		for (size_t i = 0; i < w3_f.size(); ++i) w3_f[i] = static_cast<float>(w3[i]);
		for (size_t i = 0; i < b1_f.size(); ++i) b1_f[i] = static_cast<float>(b1_cpu[i]);
		for (size_t i = 0; i < b2_f.size(); ++i) b2_f[i] = static_cast<float>(b2_cpu[i]);
		for (size_t i = 0; i < b3_f.size(); ++i) b3_f[i] = static_cast<float>(b3_cpu[i]);
		vk_fp32.upload_weights_and_biases_fp32(
			w1_f.data(), b1_f.data(), w2_f.data(), b2_f.data(), w3_f.data(), b3_f.data());

		float* vk_fp32_in = vk_fp32.input_ptr_fp32();
		const float* vk_fp32_logits = vk_fp32.logits_ptr_fp32();
		for (size_t i = 0; i < static_cast<size_t>(IN_DIM) * VK_BATCH; ++i) {
			vk_fp32_in[i] = static_cast<float>(vk_in[i]);
		}

		// Warmup both Vulkan pipelines once before timing
		(void)vk.run();
		(void)vk_fp32.run();

		// --- 1. GNA 2.0 Benchmark + Per-Iteration Bit-Exact Verification ---
		double gna_total_us = 0.0;
		uint64_t total_ptc = 0;
		uint64_t total_psc = 0;
		int gna_failed = 0;
		int32_t last_ref_logits[OUT_DIM * GNA_BATCH]{};

		for (int iter = 0; iter < ITERS; ++iter) {
			for (uint8_t g = 0; g < GNA_BATCH; ++g) {
				gna_in[0 * GNA_BATCH + g] = static_cast<int16_t>((iter + g) & 127);
			}

			GnaRunStats gna_st = gna.run_xnn(VA_LAYERS, 3);
			if (!(gna_st.sts & GNA_STS_SCORE_COMPLETED) || (gna_st.sts & GNA_STS_ERROR_MASK)) {
				std::fprintf(stderr, "GNA iter %d failed: STS=0x%08x\n", iter, gna_st.sts);
				return 1;
			}
			gna_total_us += gna_st.wall_us;
			total_ptc += gna_st.ptc;
			total_psc += gna_st.psc;

			bool gna_ok = true;
			for (uint8_t g = 0; g < GNA_BATCH; ++g) {
				int16_t ref_h1[H1_DIM];
				int16_t ref_h2[H2_DIM];

				for (int o = 0; o < H1_DIM; ++o) {
					int32_t sum = b1_cpu[o];
					for (int i = 0; i < IN_DIM; ++i) {
						sum += static_cast<int32_t>(gna_in[i * GNA_BATCH + g]) * static_cast<int32_t>(w1[o * IN_DIM + i]);
					}
					ref_h1[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
				}
				for (int o = 0; o < H2_DIM; ++o) {
					int32_t sum = b2_cpu[o];
					for (int i = 0; i < H1_DIM; ++i) {
						sum += static_cast<int32_t>(ref_h1[i]) * static_cast<int32_t>(w2[o * H1_DIM + i]);
					}
					ref_h2[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
				}
				for (int o = 0; o < OUT_DIM; ++o) {
					int32_t sum = b3_cpu[o];
					for (int i = 0; i < H2_DIM; ++i) {
						sum += static_cast<int32_t>(ref_h2[i]) * static_cast<int32_t>(w3[o * H2_DIM + i]);
					}
					last_ref_logits[o * GNA_BATCH + g] = sum;
					if (gna_logits[o * GNA_BATCH + g] != sum) gna_ok = false;
				}
			}
			if (!gna_ok) ++gna_failed;
		}

		// --- 2a. Intel UHD Vulkan INT8 Benchmark (VK_BATCH) ---
		double vk_wall_total_us = 0.0;
		double vk_gpu_total_us = 0.0;

		for (int iter = 0; iter < ITERS; ++iter) {
			for (uint32_t g = 0; g < VK_BATCH; ++g) {
				vk_in[0 * VK_BATCH + g] = static_cast<int16_t>((iter + g) & 127);
			}
			VulkanRunStats vk_st = vk.run();
			vk_wall_total_us += vk_st.wall_us;
			vk_gpu_total_us += vk_st.gpu_us;
		}

		// --- 2b. Intel UHD Vulkan FP32/FP16 Benchmark (VK_BATCH) ---
		double vk_fp32_wall_total_us = 0.0;
		double vk_fp32_gpu_total_us = 0.0;

		for (int iter = 0; iter < ITERS; ++iter) {
			for (uint32_t g = 0; g < VK_BATCH; ++g) {
				vk_fp32_in[0 * VK_BATCH + g] = static_cast<float>((iter + g) & 127);
			}
			VulkanRunStats st = vk_fp32.run();
			vk_fp32_wall_total_us += st.wall_us;
			vk_fp32_gpu_total_us += st.gpu_us;
		}

		// Verify all VK_BATCH lanes for both INT8 and FP32/FP16 against CPU reference
		uint32_t vk_failed_lanes = 0;
		uint32_t vk_fp32_failed_lanes = 0;
		for (uint32_t g = 0; g < VK_BATCH; ++g) {
			int16_t ref_h1[H1_DIM];
			int16_t ref_h2[H2_DIM];
			bool int8_ok = true;
			bool fp32_ok = true;

			for (int o = 0; o < H1_DIM; ++o) {
				int32_t sum = b1_cpu[o];
				for (int i = 0; i < IN_DIM; ++i) {
					sum += static_cast<int32_t>(vk_in[i * VK_BATCH + g]) * static_cast<int32_t>(w1[o * IN_DIM + i]);
				}
				ref_h1[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
			}
			for (int o = 0; o < H2_DIM; ++o) {
				int32_t sum = b2_cpu[o];
				for (int i = 0; i < H1_DIM; ++i) {
					sum += static_cast<int32_t>(ref_h1[i]) * static_cast<int32_t>(w2[o * H1_DIM + i]);
				}
				ref_h2[o] = static_cast<int16_t>(std::clamp(sum >> 8, 0, 127));
			}
			for (int o = 0; o < OUT_DIM; ++o) {
				int32_t sum = b3_cpu[o];
				for (int i = 0; i < H2_DIM; ++i) {
					sum += static_cast<int32_t>(ref_h2[i]) * static_cast<int32_t>(w3[o * H2_DIM + i]);
				}
				if (vk_logits[o * VK_BATCH + g] != sum) int8_ok = false;

				float got = vk_fp32_logits[o * VK_BATCH + g];
#if USE_FP16
				float diff = std::fabs(got - static_cast<float>(sum));
				float tol = std::max(1024.0f, 0.05f * std::fabs(static_cast<float>(sum)));
				if (diff > tol) fp32_ok = false;
#else
				if (std::lround(got) != sum) fp32_ok = false;
#endif
			}
			if (!int8_ok) ++vk_failed_lanes;
			if (!fp32_ok) ++vk_fp32_failed_lanes;
		}

		double macs_per_inf = (IN_DIM * H1_DIM) + (H1_DIM * H2_DIM) + (H2_DIM * OUT_DIM);

		double gna_batch_us = gna_total_us / ITERS;
		double gna_per_inf_us = gna_batch_us / GNA_BATCH;
		double gna_gops = (macs_per_inf * GNA_BATCH * 2.0) / (gna_batch_us * 1e3);
		double avg_ptc = static_cast<double>(total_ptc) / ITERS;
		double avg_psc = static_cast<double>(total_psc) / ITERS;
		double stall_pct = (avg_ptc > 0.0) ? (100.0 * avg_psc / avg_ptc) : 0.0;

		double vk_wall_batch_us = vk_wall_total_us / ITERS;
		double vk_wall_per_inf_us = vk_wall_batch_us / VK_BATCH;
		double vk_wall_gops = (macs_per_inf * VK_BATCH * 2.0) / (vk_wall_batch_us * 1e3);

		double vk_gpu_batch_us = vk_gpu_total_us / ITERS;
		double vk_gpu_per_inf_us = vk_gpu_batch_us / VK_BATCH;
		double vk_gpu_gops = (vk_gpu_batch_us > 0.0) ? ((macs_per_inf * VK_BATCH * 2.0) / (vk_gpu_batch_us * 1e3)) : 0.0;

		double vk_f_wall_batch_us = vk_fp32_wall_total_us / ITERS;
		double vk_f_wall_per_inf_us = vk_f_wall_batch_us / VK_BATCH;
		double vk_f_wall_gflops = (macs_per_inf * VK_BATCH * 2.0) / (vk_f_wall_batch_us * 1e3);

		double vk_f_gpu_batch_us = vk_fp32_gpu_total_us / ITERS;
		double vk_f_gpu_per_inf_us = vk_f_gpu_batch_us / VK_BATCH;
		double vk_f_gpu_gflops = (vk_f_gpu_batch_us > 0.0) ? ((macs_per_inf * VK_BATCH * 2.0) / (vk_f_gpu_batch_us * 1e3)) : 0.0;

		// --- 3. Single-Core N4500 SSE4.2 Benchmark ---
		constexpr int CPU_ITERS = 10000;
		CpuBenchResult cpu = cpu_mlp_sse42_bench(
			gna_in, w1, b1_cpu.data(), w2, b2_cpu.data(), w3, b3_cpu.data(), CPU_ITERS);

		std::printf("Vulkan Device: %s\n\n", vk.device_name().c_str());

		std::printf("=== Verification ===\n");
		std::printf("GNA 2.0 failed batches (%u) : %d / %d\n", GNA_BATCH, gna_failed, ITERS);
		std::printf("Vulkan INT8 failed (%u)     : %u / %u\n", VK_BATCH, vk_failed_lanes, VK_BATCH);
		std::printf("Vulkan %s failed (%u)     : %u / %u\n", VK_FLT_NAME, VK_BATCH, vk_fp32_failed_lanes, VK_BATCH);
		std::printf("GNA  g0 logits[0..3]       : %d, %d, %d, %d\n",
			gna_logits[0 * GNA_BATCH + 0], gna_logits[1 * GNA_BATCH + 0],
			gna_logits[2 * GNA_BATCH + 0], gna_logits[3 * GNA_BATCH + 0]);
		std::printf("VK8  g0 logits[0..3]       : %d, %d, %d, %d\n",
			vk_logits[0 * VK_BATCH + 0], vk_logits[1 * VK_BATCH + 0],
			vk_logits[2 * VK_BATCH + 0], vk_logits[3 * VK_BATCH + 0]);
		std::printf("%s g0 logits[0..3]       : %.0f, %.0f, %.0f, %.0f\n", VK_FLT_NAME,
			vk_fp32_logits[0 * VK_BATCH + 0], vk_fp32_logits[1 * VK_BATCH + 0],
			vk_fp32_logits[2 * VK_BATCH + 0], vk_fp32_logits[3 * VK_BATCH + 0]);
		std::printf("CPU  g0 logits[0..3]       : %d, %d, %d, %d\n\n",
			last_ref_logits[0 * GNA_BATCH + 0], last_ref_logits[1 * GNA_BATCH + 0],
			last_ref_logits[2 * GNA_BATCH + 0], last_ref_logits[3 * GNA_BATCH + 0]);

		std::printf("=== GNA 2.0 Hardware Counters (batch %u, %d iters) ===\n", GNA_BATCH, ITERS);
		std::printf("Avg PTC       : %.1f total cycles/batch (%.1f active)\n", avg_ptc, avg_ptc - avg_psc);
		std::printf("Avg PSC       : %.1f stall cycles/batch (%.1f%% stalled)\n\n", avg_psc, stall_pct);

		std::printf("=== 1:1 Performance (256->256->256->128 MLP) ===\n");
		std::printf("N4500 SSE4.2 (1 core)          :                   %6.2f us/inf | %9.1f inf/s | %6.3f GOPS\n",
			cpu.avg_us, cpu.throughput, cpu.gops);
		std::printf("GNA 2.0      (batch %3u)       : %7.2f us/b  |  %6.2f us/inf | %9.1f inf/s | %6.3f GOPS\n",
			GNA_BATCH, gna_batch_us, gna_per_inf_us, 1e6 / gna_per_inf_us, gna_gops);
		std::printf("UHD INT8     (batch %3u, wall) : %7.2f us/b  |  %6.2f us/inf | %9.1f inf/s | %6.3f GOPS\n",
			VK_BATCH, vk_wall_batch_us, vk_wall_per_inf_us, 1e6 / vk_wall_per_inf_us, vk_wall_gops);
		if (vk_gpu_batch_us > 0.0) {
			std::printf("UHD INT8     (batch %3u, GPU)  : %7.2f us/b  |  %6.2f us/inf | %9.1f inf/s | %6.3f GOPS\n",
				VK_BATCH, vk_gpu_batch_us, vk_gpu_per_inf_us, 1e6 / vk_gpu_per_inf_us, vk_gpu_gops);
		}
		std::printf("UHD %s     (batch %3u, wall) : %7.2f us/b  |  %6.2f us/inf | %9.1f inf/s | %6.3f GFLOPS\n",
			VK_FLT_NAME, VK_BATCH, vk_f_wall_batch_us, vk_f_wall_per_inf_us, 1e6 / vk_f_wall_per_inf_us, vk_f_wall_gflops);
		if (vk_f_gpu_batch_us > 0.0) {
			std::printf("UHD %s     (batch %3u, GPU)  : %7.2f us/b  |  %6.2f us/inf | %9.1f inf/s | %6.3f GFLOPS\n",
				VK_FLT_NAME, VK_BATCH, vk_f_gpu_batch_us, vk_f_gpu_per_inf_us, 1e6 / vk_f_gpu_per_inf_us, vk_f_gpu_gflops);
		}
	} catch (const std::exception& e) {
		std::fprintf(stderr, "Error: %s\n", e.what());
		return 1;
	}

	return 0;
}
