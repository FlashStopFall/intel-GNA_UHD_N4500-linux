#pragma once

#include <cstddef>
#include <cstdint>

/*
 * Intel GNA 2.0 (Jasper Lake, PCI ID 8086:4e11) Hardware Definitions
 *
 * Sources:
 *  - MMIO registers & bitmasks: Intel upstream intel_gna Linux driver (drivers/misc/intel_gna/hw.h)
 *  - NN_OP_TYPE enum:           github.com/intel/gna (src/gna-lib/GnaConfig.h)
 *  - 128B XNN layer layout:     github.com/intel/gna (src/gna-lib/LayerDescriptor.cpp -> XnnDescriptorGNA_1)
 */

// PCI Configuration Space (Standard PCIe Header)
constexpr uint32_t PCI_CFG_COMMAND = 0x04;
constexpr uint16_t PCI_CMD_MEM_SPACE = (1u << 1); // Enable BAR0 MMIO decoding
constexpr uint16_t PCI_CMD_BUS_MASTER = (1u << 2); // Allow GNA to initiate DMA transactions

// BAR0 MMIO Register Offsets (4 KB region)
constexpr uint32_t GNA_MMIO_STS = 0x80; // Status & error flags (Write-1-to-Clear)
constexpr uint32_t GNA_MMIO_CTRL = 0x84; // Operational mode & start/abort trigger
constexpr uint32_t GNA_MMIO_PTC = 0x8C; // Performance Total Cycles counter
constexpr uint32_t GNA_MMIO_PSC = 0x90; // Performance Stall Cycles counter
constexpr uint32_t GNA_MMIO_D0I3C = 0xA8; // D0i3 low-power state control
constexpr uint32_t GNA_MMIO_DESBASE = 0xB0; // 4 KB page frame number (IOVA >> 12) of gna_hw_descriptor

// GNA_MMIO_CTRL (0x84) Bitfields
constexpr uint32_t GNA_CTRL_START_ACCEL = (1u << 0); // Kick off scoring
constexpr uint32_t GNA_CTRL_ABORT_CLR_ACCEL = (1u << 2); // Abort / clear active state & counters
constexpr uint32_t GNA_CTRL_OP_MODE_XNN = (1u << 5); // Bits [6:5] = 01 selects XNN mode (00 = GMM)
constexpr uint32_t GNA_CTRL_PERF_COUNT_EN = (1u << 12); // Bits [15:12] = 0001 enables PTC/PSC cycle counters

// GNA_MMIO_STS (0x80) Bitfields
constexpr uint32_t GNA_STS_SCORE_COMPLETED = (1u << 0); // Normal completion
constexpr uint32_t GNA_STS_STATISTICS_VALID = (1u << 3); // PTC and PSC counters hold valid data
constexpr uint32_t GNA_STS_PCI_MMU_ERR = (1u << 4); // Invalid GNA page directory/table entry
constexpr uint32_t GNA_STS_PCI_DMA_ERR = (1u << 5); // IOMMU / PCIe DMA read/write fault
constexpr uint32_t GNA_STS_PCI_UNEXCOMPL_ERR = (1u << 6); // Unexpected PCIe completion
constexpr uint32_t GNA_STS_VA_OOR = (1u << 7); // GNA virtual address exceeded vamaxaddr
constexpr uint32_t GNA_STS_PARAM_OOR = (1u << 8); // Invalid field in 128B layer descriptor
constexpr uint32_t GNA_STS_SATURATE = (1u << 17); // Accumulator saturated during compute

constexpr uint32_t GNA_STS_ERROR_MASK =
	GNA_STS_PCI_MMU_ERR |
	GNA_STS_PCI_DMA_ERR |
	GNA_STS_PCI_UNEXCOMPL_ERR |
	GNA_STS_VA_OOR |
	GNA_STS_PARAM_OOR;

// Mask of all terminal status bits (completion or fatal fault)
constexpr uint32_t GNA_STS_DONE_MASK =
	GNA_STS_SCORE_COMPLETED | GNA_STS_ERROR_MASK;

// GNA Internal 2-Level MMU Constants (4 KB pages, 1024 entries per page table = 4 MB per directory entry)
constexpr size_t GNA_PAGE_SIZE = 4096;
constexpr uint32_t GNA_PGDIR_ENTRIES = 1024;
constexpr uint32_t GNA_PGDIR_INVALID = 1; // Bit 0 set marks an unmapped page table / directory entry

// NN_OP_TYPE (src/gna-lib/GnaConfig.h)
enum GnaOpType : uint8_t {
	GNA_OP_AFFINE = 0x00, // Fully-connected (y = Wx + b)
	GNA_OP_AFFINE_AL = 0x01, // Affine with active output list
	GNA_OP_DIAG = 0x02,
	GNA_OP_RNN = 0x04,
	GNA_OP_CNN = 0x08,
	GNA_OP_COPY = 0x12,
	GNA_OP_GMM = 0x20
};

// Layer flags byte (offset 0x01 in XnnDescriptorGNA_1)
constexpr uint8_t GNA_FLAG_WEIGHT_INT16 = (0u << 0); // Bits [1:0] = 00: 16-bit weights
constexpr uint8_t GNA_FLAG_WEIGHT_INT8 = (1u << 0); // Bits [1:0] = 01: 8-bit weights (requires 8B compound bias)
constexpr uint8_t GNA_FLAG_ACT_ENABLE = (1u << 2); // Bit  [2]   = 1:  enable PWL activation LUT

// Hardware Descriptor Sub-Structs (loaded via GNA_MMIO_DESBASE)
struct __attribute__((packed)) gna_xnn_descriptor {
	uint32_t labase; // GNA virtual address of the first 128B layer descriptor
	uint16_t lacount; // Number of sequential layers to execute
	uint16_t _rsvd;
};

struct __attribute__((packed)) gna_mmu_info {
	uint32_t vamaxaddr; // Offset 0x200: highest valid GNA virtual address (e.g., DMA_SIZE - 1)
	uint8_t _res_204[12]; // Offset 0x204..0x20F: reserved
	uint32_t pagedir_n[64]; // Offset 0x210: array of 4 KB page frame numbers (pt_iova >> 12)
};

// Top-level 4 KB-aligned Hardware Descriptor
struct __attribute__((packed)) gna_hw_descriptor {
	uint8_t _res_0000[256]; // Offset 0x000..0x0FF: GMM descriptor area (unused in XNN mode)
	gna_xnn_descriptor xnn_config; // Offset 0x100: XNN layer list pointer & count
	uint8_t _unused[248]; // Offset 0x108..0x1FF: padding to MMU block
	gna_mmu_info mmu; // Offset 0x200: GNA MMU page directory
};

static_assert(offsetof(gna_hw_descriptor, xnn_config) == 0x100, "xnn_config must sit at 0x100");
static_assert(offsetof(gna_hw_descriptor, mmu) == 0x200, "mmu must sit at 0x200");
static_assert(offsetof(gna_hw_descriptor, mmu) + offsetof(gna_mmu_info, pagedir_n) == 0x210, "pagedir_n must sit at 0x210");

// GNA 2.0 XNN Layer Descriptor (XnnDescriptorGNA_1, 128 bytes)
struct __attribute__((packed)) gna_xnn_layer_desc {
	uint8_t op; // 0x00: GnaOpType
	uint8_t flags; // 0x01: weight_size [1:0], act_fn [2], pool_param [4:3]
	uint16_t n_in_elems; // 0x02: total input elements
	uint16_t n_out_elems; // 0x04: total output elements
	uint8_t n_groups; // 0x06: batch / input grouping count (1 for single vector)
	uint8_t n_iters; // 0x07: input buffer blocking iterations (1 when input fits in SRAM)
	uint16_t n_elems_last; // 0x08: input elements in final iteration (equals n_in_elems if n_iters == 1)
	uint8_t _rsvd_0a[6]; // 0x0A..0x0F: RNN/CNN fields (unused for Affine)
	uint8_t pwl_n_segs; // 0x10: number of piecewise-linear activation segments (0 if act_fn disabled)
	uint8_t _rsvd_11[15]; // 0x11..0x1F: active list / CNN fields
	uint32_t in_buffer; // 0x20: GNA VA of INT16 input vector
	uint32_t out_buffer; // 0x24: GNA VA of INT16 post-PWL output vector
	uint32_t out_sum_buffer; // 0x28: GNA VA of INT32 raw accumulator output vector
	uint32_t rnn_out_fb_buffer; // 0x2C: GNA VA of RNN feedback buffer
	uint32_t weight_buffer; // 0x30: GNA VA of INT8/INT16 weight matrix
	uint32_t bias_buffer; // 0x34: GNA VA of bias array (8B gna_compound_bias for INT8 weights)
	uint32_t act_list_buffer; // 0x38: GNA VA of active list (NN_AFF_AL only)
	uint32_t pwl_seg_def_buffer; // 0x3C: GNA VA of 8B PWL segment definitions
	uint8_t _pad[64]; // 0x40..0x7F: reserved / GNA 2.0+ extension area
};

static_assert(sizeof(gna_xnn_layer_desc) == 128, "GNA 2.0 layer descriptor must be 128 bytes");
static_assert(offsetof(gna_xnn_layer_desc, in_buffer) == 0x20, "in_buffer must sit at 0x20");
static_assert(offsetof(gna_xnn_layer_desc, weight_buffer) == 0x30, "weight_buffer must sit at 0x30");

// 8-byte Compound Bias entry required when GNA_FLAG_WEIGHT_INT8 (Rich Const format) is set
struct __attribute__((packed)) gna_compound_bias {
	int32_t bias; // Additive 32-bit bias term
	uint8_t multiplier; // Per-output weight scale factor (set to 1 for unscaled dot product)
	uint8_t _rsvd[3];
};

static_assert(sizeof(gna_compound_bias) == 8, "gna_compound_bias must be 8 bytes");

// 8-byte Piecewise-Linear (PWL) Activation Segment (github.com/intel/gna: gna2-model-impl.h)
// Hardware computes: y = yBase + (((x - (xBase & 0xFFFFFFFC)) * slope) >> (((xBase & 3) + 1) << 3))
struct __attribute__((packed)) gna_pwl_segment {
	int32_t xBase; // Lower bound of segment (bits [1:0] = slope shift selector)
	int16_t yBase; // Output value at xBase
	int16_t slope; // Linear slope for this segment
};

static_assert(sizeof(gna_pwl_segment) == 8, "gna_pwl_segment must be 8 bytes");
