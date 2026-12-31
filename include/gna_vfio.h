#pragma once

#include "gna_hw.h"
#include <cstddef>
#include <cstdint>
#include <string>

// Fixed 2 MB DMA arena mapped into the IOMMU at an arbitrary 4 KB-aligned IOVA
constexpr uint64_t GNA_DMA_IOVA = 0x10000000ULL;
constexpr size_t GNA_DMA_SIZE = 2 * 1024 * 1024;

// Arena layout offsets (0x0000..0x1FFF are reserved for HW descriptor + Page Table 0)
constexpr uint32_t GNA_ARENA_HWDESC_OFF = 0x0000;
constexpr uint32_t GNA_ARENA_PT0_OFF = 0x1000;
constexpr uint32_t GNA_ARENA_USER_BASE = 0x2000; // Safe starting GNA VA for layers & tensors

struct GnaRunStats {
	uint32_t sts;
	double wall_us;
	uint32_t ptc; // Performance Total Cycles
	uint32_t psc; // Performance Stall Cycles
};

class GnaDevice {
public:
	GnaDevice(const std::string& iommu_group, const std::string& pci_bdf = "0000:00:08.0");
	~GnaDevice();

	GnaDevice(const GnaDevice&) = delete;
	GnaDevice& operator=(const GnaDevice&) = delete;

	uint32_t read32(uint32_t reg_offset) const;
	void write32(uint32_t reg_offset, uint32_t value) const;

	uint8_t* arena() { return arena_; }
	gna_hw_descriptor* hw_desc() {
		return reinterpret_cast<gna_hw_descriptor*>(arena_ + GNA_ARENA_HWDESC_OFF);
	}

	// Submits the configured XNN layer list and spin-polls GNA_MMIO_STS until completion/error
	GnaRunStats run_xnn(uint32_t layer_va, uint16_t layer_count) const;

private:
	void init_mmu_tables();

	int container_fd_ = -1;
	int group_fd_ = -1;
	int device_fd_ = -1;
	volatile uint8_t* mmio_ = nullptr;
	size_t mmio_size_ = 0;
	uint8_t* arena_ = nullptr;
};
