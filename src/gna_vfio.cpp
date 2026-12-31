#include "gna_vfio.h"

#include <fcntl.h>
#include <linux/vfio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace {
constexpr uint32_t GNA_D0I3C_I3 = (1u << 2);
constexpr uint32_t GNA_D0I3C_RR = (1u << 3);
} // namespace

GnaDevice::GnaDevice(const std::string& iommu_group, const std::string& pci_bdf) {
	std::string group_path = "/dev/vfio/" + iommu_group;

	container_fd_ = open("/dev/vfio/vfio", O_RDWR);
	group_fd_ = open(group_path.c_str(), O_RDWR);
	if (container_fd_ < 0 || group_fd_ < 0) {
		throw std::runtime_error("Failed to open /dev/vfio (need root and vfio-pci bound)");
	}

	vfio_group_status gstatus{};
	gstatus.argsz = sizeof(gstatus);
	if (ioctl(group_fd_, VFIO_GROUP_GET_STATUS, &gstatus) < 0 ||
		!(gstatus.flags & VFIO_GROUP_FLAGS_VIABLE)) {
		throw std::runtime_error("VFIO group is not viable");
	}

	if (ioctl(group_fd_, VFIO_GROUP_SET_CONTAINER, &container_fd_) < 0) {
		throw std::runtime_error("VFIO_GROUP_SET_CONTAINER failed");
	}
	if (ioctl(container_fd_, VFIO_SET_IOMMU, VFIO_TYPE1_IOMMU) < 0) {
		throw std::runtime_error("VFIO_SET_IOMMU failed");
	}

	device_fd_ = ioctl(group_fd_, VFIO_GROUP_GET_DEVICE_FD, pci_bdf.c_str());
	if (device_fd_ < 0) {
		throw std::runtime_error("VFIO_GROUP_GET_DEVICE_FD failed for " + pci_bdf);
	}

	// Enable PCI Memory Space + Bus Master in PCI Config Space (offset 0x04)
	vfio_region_info cfg_info{};
	cfg_info.argsz = sizeof(cfg_info);
	cfg_info.index = VFIO_PCI_CONFIG_REGION_INDEX;
	if (ioctl(device_fd_, VFIO_DEVICE_GET_REGION_INFO, &cfg_info) < 0) {
		throw std::runtime_error("Failed to query PCI config region");
	}
	uint16_t pci_cmd = 0;
	if (pread(device_fd_, &pci_cmd, sizeof(pci_cmd), cfg_info.offset + PCI_CFG_COMMAND) != sizeof(pci_cmd)) {
		throw std::runtime_error("Failed to read PCI_CFG_COMMAND");
	}
	pci_cmd |= (PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER);
	if (pwrite(device_fd_, &pci_cmd, sizeof(pci_cmd), cfg_info.offset + PCI_CFG_COMMAND) != sizeof(pci_cmd)) {
		throw std::runtime_error("Failed to write PCI_CFG_COMMAND");
	}

	// Map BAR0 (4 KB MMIO register space)
	vfio_region_info bar0_info{};
	bar0_info.argsz = sizeof(bar0_info);
	bar0_info.index = VFIO_PCI_BAR0_REGION_INDEX;
	if (ioctl(device_fd_, VFIO_DEVICE_GET_REGION_INFO, &bar0_info) < 0) {
		throw std::runtime_error("Failed to query BAR0 region");
	}
	mmio_size_ = bar0_info.size;
	void* bar0_map = mmap(nullptr, mmio_size_, PROT_READ | PROT_WRITE, MAP_SHARED, device_fd_, bar0_info.offset);
	if (bar0_map == MAP_FAILED) {
		throw std::runtime_error("Failed to mmap BAR0");
	}
	mmio_ = reinterpret_cast<volatile uint8_t*>(bar0_map);

	// Wake GNA out of D0i3 and clear Restore Required (RR, W1C)
	uint32_t d0i3c = read32(GNA_MMIO_D0I3C);
	d0i3c &= ~GNA_D0I3C_I3;
	d0i3c |= GNA_D0I3C_RR;
	write32(GNA_MMIO_D0I3C, d0i3c);

	// Allocate pinned 2 MB host buffer and map it into the IOMMU at GNA_DMA_IOVA
	void* buf = mmap(nullptr, GNA_DMA_SIZE, PROT_READ | PROT_WRITE,
		MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0);
	if (buf == MAP_FAILED) {
		throw std::runtime_error("Failed to allocate locked DMA arena");
	}
	arena_ = reinterpret_cast<uint8_t*>(buf);
	std::memset(arena_, 0, GNA_DMA_SIZE);

	vfio_iommu_type1_dma_map dma_map{};
	dma_map.argsz = sizeof(dma_map);
	dma_map.flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE;
	dma_map.vaddr = reinterpret_cast<uint64_t>(arena_);
	dma_map.iova = GNA_DMA_IOVA;
	dma_map.size = GNA_DMA_SIZE;
	if (ioctl(container_fd_, VFIO_IOMMU_MAP_DMA, &dma_map) < 0) {
		throw std::runtime_error("VFIO_IOMMU_MAP_DMA failed");
	}

	init_mmu_tables();
}

GnaDevice::~GnaDevice() {
	if (mmio_) {
		munmap(const_cast<uint8_t*>(mmio_), mmio_size_);
	}
	if (arena_) {
		munmap(arena_, GNA_DMA_SIZE);
	}
	if (device_fd_ >= 0) close(device_fd_);
	if (group_fd_ >= 0) close(group_fd_);
	if (container_fd_ >= 0) close(container_fd_);
}

void GnaDevice::init_mmu_tables() {
	auto* desc = hw_desc();
	auto* pt0 = reinterpret_cast<uint32_t*>(arena_ + GNA_ARENA_PT0_OFF);

	// Map all 512 x 4 KB pages of our 2 MB arena 1:1 into Page Table 0
	const uint32_t mapped_pages = GNA_DMA_SIZE / GNA_PAGE_SIZE;
	for (uint32_t i = 0; i < GNA_PGDIR_ENTRIES; ++i) {
		if (i < mapped_pages) {
			pt0[i] = static_cast<uint32_t>((GNA_DMA_IOVA + i * GNA_PAGE_SIZE) >> 12);
		} else {
			pt0[i] = GNA_PGDIR_INVALID;
		}
	}

	desc->mmu.vamaxaddr = GNA_DMA_SIZE - 1;
	for (int i = 0; i < 64; ++i) {
		desc->mmu.pagedir_n[i] = GNA_PGDIR_INVALID;
	}
	desc->mmu.pagedir_n[0] = static_cast<uint32_t>((GNA_DMA_IOVA + GNA_ARENA_PT0_OFF) >> 12);

	// Write DESBASE once at init so we don't reload the MMU/descriptor on every run
	__sync_synchronize();
	write32(GNA_MMIO_DESBASE, static_cast<uint32_t>(GNA_DMA_IOVA >> 12));
}

uint32_t GnaDevice::read32(uint32_t reg_offset) const {
	return *reinterpret_cast<volatile uint32_t*>(mmio_ + reg_offset);
}

void GnaDevice::write32(uint32_t reg_offset, uint32_t value) const {
	*reinterpret_cast<volatile uint32_t*>(mmio_ + reg_offset) = value;
}

GnaRunStats GnaDevice::run_xnn(uint32_t layer_va, uint16_t layer_count) const {
	auto* desc = reinterpret_cast<gna_hw_descriptor*>(arena_ + GNA_ARENA_HWDESC_OFF);
	desc->xnn_config.labase = layer_va;
	desc->xnn_config.lacount = layer_count;

	// Clear any stale status bits
	write32(GNA_MMIO_STS, read32(GNA_MMIO_STS));
	__sync_synchronize();

	// Read-modify-write CTRL to preserve hardware default bits (e.g. bit 5 = 0x20)
	uint32_t ctrl = read32(GNA_MMIO_CTRL);
	ctrl &= ~GNA_CTRL_ABORT_CLR_ACCEL;
	ctrl |= (GNA_CTRL_OP_MODE_XNN | GNA_CTRL_PERF_COUNT_EN | GNA_CTRL_START_ACCEL);

	auto t0 = std::chrono::steady_clock::now();
	write32(GNA_MMIO_CTRL, ctrl);

	uint32_t sts = 0;
	constexpr int MAX_POLLS = 1000000;
	for (int p = 0; p < MAX_POLLS; ++p) {
		sts = read32(GNA_MMIO_STS);
		if (sts & GNA_STS_DONE_MASK) {
			break;
		}
	}
	auto t1 = std::chrono::steady_clock::now();

	GnaRunStats stats{};
	stats.sts = sts;
	stats.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
	stats.ptc = read32(GNA_MMIO_PTC);
	stats.psc = read32(GNA_MMIO_PSC);

	// Waited ABORT_CLR_ACCEL after every run to cleanly reset internal PWL/scoring state
	write32(GNA_MMIO_CTRL, (ctrl & ~GNA_CTRL_START_ACCEL) | GNA_CTRL_ABORT_CLR_ACCEL);
	for (int i = 0; i < 100000; ++i) {
		if (!(read32(GNA_MMIO_CTRL) & GNA_CTRL_ABORT_CLR_ACCEL)) {
			break;
		}
	}
	write32(GNA_MMIO_STS, sts);
	return stats;
}
