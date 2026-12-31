#include "vulkan_mlp.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#ifndef USE_FP16
#define USE_FP16 0
#endif

namespace {

struct PushConstants {
	uint32_t in_dim;
	uint32_t out_dim;
	uint32_t batch;
	uint32_t apply_relu;
	uint32_t input_is_i16;
};

void vk_check(VkResult res, const char* what) {
	if (res != VK_SUCCESS) {
		throw std::runtime_error(std::string(what) + " failed (VkResult=" + std::to_string(res) + ")");
	}
}

std::vector<uint32_t> read_spv(const std::string& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file.is_open()) {
		throw std::runtime_error("Failed to open SPIR-V shader: " + path);
	}
	size_t file_size = static_cast<size_t>(file.tellg());
	if (file_size == 0 || (file_size % 4) != 0) {
		throw std::runtime_error("Invalid SPIR-V file size: " + path);
	}
	std::vector<uint32_t> code(file_size / 4);
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(file_size));
	return code;
}

#if USE_FP16
uint16_t float_to_fp16(float f) {
	uint32_t x = 0;
	std::memcpy(&x, &f, sizeof(x));
	uint32_t sign = (x >> 16) & 0x8000u;
	int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = x & 0x007FFFFFu;
	if (exp <= 0) {
		if (exp < -10) return static_cast<uint16_t>(sign);
		mant = (mant | 0x00800000u) >> (1 - exp);
		return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
	}
	if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

std::vector<uint16_t> transpose_fp16_scaled(const float* src, uint16_t out_dim, uint16_t in_dim, float scale) {
	std::vector<uint16_t> dst(static_cast<size_t>(in_dim) * out_dim);
	for (uint16_t o = 0; o < out_dim; ++o) {
		for (uint16_t k = 0; k < in_dim; ++k) {
			dst[static_cast<size_t>(k) * out_dim + o] =
				float_to_fp16(src[static_cast<size_t>(o) * in_dim + k] * scale);
		}
	}
	return dst;
}
#else
std::vector<float> transpose_fp32(const float* src, uint16_t out_dim, uint16_t in_dim) {
	std::vector<float> dst(static_cast<size_t>(in_dim) * out_dim);
	for (uint16_t o = 0; o < out_dim; ++o) {
		for (uint16_t k = 0; k < in_dim; ++k) {
			dst[static_cast<size_t>(k) * out_dim + o] = src[static_cast<size_t>(o) * in_dim + k];
		}
	}
	return dst;
}
#endif

} // namespace

VulkanMlp::VulkanMlp(const std::string& spv_path,
	uint16_t in_dim, uint16_t h1_dim, uint16_t h2_dim, uint16_t out_dim,
	uint32_t batch, bool fp32_mode)
	: in_dim_(in_dim), h1_dim_(h1_dim), h2_dim_(h2_dim), out_dim_(out_dim),
	  batch_(batch), fp32_mode_(fp32_mode) {

	VkApplicationInfo app_info{};
	app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app_info.pApplicationName = "gna_runner_vk";
	app_info.apiVersion = VK_API_VERSION_1_2;

	VkInstanceCreateInfo inst_info{};
	inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	inst_info.pApplicationInfo = &app_info;
	vk_check(vkCreateInstance(&inst_info, nullptr, &instance_), "vkCreateInstance");

	uint32_t dev_count = 0;
	vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr), "vkEnumeratePhysicalDevices(count)");
	if (dev_count == 0) {
		throw std::runtime_error("No Vulkan physical devices found");
	}
	std::vector<VkPhysicalDevice> devs(dev_count);
	vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data()), "vkEnumeratePhysicalDevices");

	// Prefer integrated GPU (Intel UHD) over software renderers (llvmpipe)
	int best_score = -1;
	for (VkPhysicalDevice d : devs) {
		VkPhysicalDeviceProperties props{};
		vkGetPhysicalDeviceProperties(d, &props);

		uint32_t qcount = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, nullptr);
		std::vector<VkQueueFamilyProperties> qprops(qcount);
		vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, qprops.data());

		int compute_idx = -1;
		for (uint32_t i = 0; i < qcount; ++i) {
			if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
				compute_idx = static_cast<int>(i);
				break;
			}
		}
		if (compute_idx < 0) continue;

		int score = 0;
		if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 3;
		else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 2;
		else score = 1;

		if (score > best_score) {
			best_score = score;
			phys_dev_ = d;
			queue_family_ = static_cast<uint32_t>(compute_idx);
			device_name_ = props.deviceName;
			timestamp_period_ns_ = props.limits.timestampPeriod;
			timestamps_supported_ = (qprops[compute_idx].timestampValidBits > 0 && timestamp_period_ns_ > 0.0f);
		}
	}
	if (phys_dev_ == VK_NULL_HANDLE) {
		throw std::runtime_error("No Vulkan device with compute queue found");
	}

	float qprio = 1.0f;
	VkDeviceQueueCreateInfo qinfo{};
	qinfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	qinfo.queueFamilyIndex = queue_family_;
	qinfo.queueCount = 1;
	qinfo.pQueuePriorities = &qprio;

	VkDeviceCreateInfo dev_info{};
	dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	dev_info.queueCreateInfoCount = 1;
	dev_info.pQueueCreateInfos = &qinfo;

#if USE_FP16
	VkPhysicalDeviceShaderFloat16Int8Features f16_arith{};
	f16_arith.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
	f16_arith.shaderFloat16 = VK_TRUE;

	VkPhysicalDevice16BitStorageFeatures f16_storage{};
	f16_storage.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
	f16_storage.storageBuffer16BitAccess = VK_TRUE;
	f16_storage.pNext = &f16_arith;

	if (fp32_mode_) {
		dev_info.pNext = &f16_storage;
	}
#endif

	vk_check(vkCreateDevice(phys_dev_, &dev_info, nullptr, &device_), "vkCreateDevice");
	vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

	// Create buffers (HOST_VISIBLE | HOST_COHERENT: zero-copy unified memory on Intel UHD)
	VkDeviceSize in_elem_sz = fp32_mode_ ? sizeof(float) : sizeof(int16_t);
#if USE_FP16
	VkDeviceSize w_elem_sz = fp32_mode_ ? sizeof(uint16_t) : sizeof(int8_t);
#else
	VkDeviceSize w_elem_sz = fp32_mode_ ? sizeof(float) : sizeof(int8_t);
#endif

	buf_in_ = create_buffer(static_cast<VkDeviceSize>(in_dim_) * batch_ * in_elem_sz);
	buf_h1_ = create_buffer(static_cast<VkDeviceSize>(h1_dim_) * batch_ * sizeof(int32_t));
	buf_h2_ = create_buffer(static_cast<VkDeviceSize>(h2_dim_) * batch_ * sizeof(int32_t));
	buf_logits_ = create_buffer(static_cast<VkDeviceSize>(out_dim_) * batch_ * sizeof(int32_t));
	buf_w1_ = create_buffer(static_cast<VkDeviceSize>(h1_dim_) * in_dim_ * w_elem_sz);
	buf_w2_ = create_buffer(static_cast<VkDeviceSize>(h2_dim_) * h1_dim_ * w_elem_sz);
	buf_w3_ = create_buffer(static_cast<VkDeviceSize>(out_dim_) * h2_dim_ * w_elem_sz);
	buf_b1_ = create_buffer(static_cast<VkDeviceSize>(h1_dim_) * sizeof(int32_t));
	buf_b2_ = create_buffer(static_cast<VkDeviceSize>(h2_dim_) * sizeof(int32_t));
	buf_b3_ = create_buffer(static_cast<VkDeviceSize>(out_dim_) * sizeof(int32_t));

	vk_check(vkMapMemory(device_, buf_in_.mem, 0, buf_in_.size, 0, &mapped_in_), "vkMapMemory(in)");
	vk_check(vkMapMemory(device_, buf_logits_.mem, 0, buf_logits_.size, 0, &mapped_logits_), "vkMapMemory(logits)");

	// Descriptor set layout: 4 storage buffers (in, weights, bias, out)
	VkDescriptorSetLayoutBinding bindings[4]{};
	for (uint32_t i = 0; i < 4; ++i) {
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo dsl_info{};
	dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	dsl_info.bindingCount = 4;
	dsl_info.pBindings = bindings;
	vk_check(vkCreateDescriptorSetLayout(device_, &dsl_info, nullptr, &dsl_), "vkCreateDescriptorSetLayout");

	VkPushConstantRange pc_range{};
	pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	pc_range.offset = 0;
	pc_range.size = sizeof(PushConstants);

	VkPipelineLayoutCreateInfo pl_info{};
	pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pl_info.setLayoutCount = 1;
	pl_info.pSetLayouts = &dsl_;
	pl_info.pushConstantRangeCount = 1;
	pl_info.pPushConstantRanges = &pc_range;
	vk_check(vkCreatePipelineLayout(device_, &pl_info, nullptr, &pipe_layout_), "vkCreatePipelineLayout");

	std::vector<uint32_t> spv = read_spv(spv_path);
	VkShaderModuleCreateInfo sm_info{};
	sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	sm_info.codeSize = spv.size() * sizeof(uint32_t);
	sm_info.pCode = spv.data();
	vk_check(vkCreateShaderModule(device_, &sm_info, nullptr, &shader_), "vkCreateShaderModule");

	VkComputePipelineCreateInfo pipe_info{};
	pipe_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
	pipe_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	pipe_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	pipe_info.stage.module = shader_;
	pipe_info.stage.pName = "main";
	pipe_info.layout = pipe_layout_;
	vk_check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe_info, nullptr, &pipeline_), "vkCreateComputePipelines");

	// Descriptor pool & 3 descriptor sets (one per layer)
	VkDescriptorPoolSize pool_size{};
	pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	pool_size.descriptorCount = 12;

	VkDescriptorPoolCreateInfo dp_info{};
	dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dp_info.maxSets = 3;
	dp_info.poolSizeCount = 1;
	dp_info.pPoolSizes = &pool_size;
	vk_check(vkCreateDescriptorPool(device_, &dp_info, nullptr, &desc_pool_), "vkCreateDescriptorPool");

	VkDescriptorSetLayout layouts[3] = { dsl_, dsl_, dsl_ };
	VkDescriptorSetAllocateInfo ds_alloc{};
	ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	ds_alloc.descriptorPool = desc_pool_;
	ds_alloc.descriptorSetCount = 3;
	ds_alloc.pSetLayouts = layouts;
	vk_check(vkAllocateDescriptorSets(device_, &ds_alloc, desc_sets_), "vkAllocateDescriptorSets");

	auto bind_layer = [&](int idx, const Buffer& in_b, const Buffer& w_b, const Buffer& bias_b, const Buffer& out_b) {
		VkDescriptorBufferInfo binfo[4] = {
			{ in_b.buf, 0, in_b.size },
			{ w_b.buf, 0, w_b.size },
			{ bias_b.buf, 0, bias_b.size },
			{ out_b.buf, 0, out_b.size }
		};
		VkWriteDescriptorSet writes[4]{};
		for (uint32_t i = 0; i < 4; ++i) {
			writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[i].dstSet = desc_sets_[idx];
			writes[i].dstBinding = i;
			writes[i].descriptorCount = 1;
			writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			writes[i].pBufferInfo = &binfo[i];
		}
		vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);
	};

	bind_layer(0, buf_in_, buf_w1_, buf_b1_, buf_h1_);
	bind_layer(1, buf_h1_, buf_w2_, buf_b2_, buf_h2_);
	bind_layer(2, buf_h2_, buf_w3_, buf_b3_, buf_logits_);

	// Command pool, reusable command buffer, fence, and optional timestamp query pool
	VkCommandPoolCreateInfo cp_info{};
	cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	cp_info.queueFamilyIndex = queue_family_;
	vk_check(vkCreateCommandPool(device_, &cp_info, nullptr, &cmd_pool_), "vkCreateCommandPool");

	VkCommandBufferAllocateInfo cb_alloc{};
	cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cb_alloc.commandPool = cmd_pool_;
	cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cb_alloc.commandBufferCount = 1;
	vk_check(vkAllocateCommandBuffers(device_, &cb_alloc, &cmd_buf_), "vkAllocateCommandBuffers");

	VkFenceCreateInfo fence_info{};
	fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	vk_check(vkCreateFence(device_, &fence_info, nullptr, &fence_), "vkCreateFence");

	if (timestamps_supported_) {
		VkQueryPoolCreateInfo qp_info{};
		qp_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
		qp_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
		qp_info.queryCount = 2;
		vk_check(vkCreateQueryPool(device_, &qp_info, nullptr, &query_pool_), "vkCreateQueryPool");
	}

	// Pre-record all 3 layers into a single command buffer
	VkCommandBufferBeginInfo begin_info{};
	begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	vk_check(vkBeginCommandBuffer(cmd_buf_, &begin_info), "vkBeginCommandBuffer");

	if (timestamps_supported_) {
		vkCmdResetQueryPool(cmd_buf_, query_pool_, 0, 2);
		vkCmdWriteTimestamp(cmd_buf_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
	}

	vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);

	uint32_t tile = fp32_mode_ ? 64u : 32u;
	auto record_layer = [&](int idx, uint32_t in_d, uint32_t out_d, uint32_t relu, uint32_t in_i16) {
		PushConstants pc{ in_d, out_d, batch_, relu, in_i16 };
		vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[idx], 0, nullptr);
		vkCmdPushConstants(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
		vkCmdDispatch(cmd_buf_, (batch_ + tile - 1u) / tile, (out_d + tile - 1u) / tile, 1u);
	};

	VkMemoryBarrier barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

	record_layer(0, in_dim_, h1_dim_, 1u, 1u);
	vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		0, 1, &barrier, 0, nullptr, 0, nullptr);

	record_layer(1, h1_dim_, h2_dim_, 1u, 0u);
	vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		0, 1, &barrier, 0, nullptr, 0, nullptr);

	record_layer(2, h2_dim_, out_dim_, 0u, 0u);

	if (timestamps_supported_) {
		vkCmdWriteTimestamp(cmd_buf_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
	}

	vk_check(vkEndCommandBuffer(cmd_buf_), "vkEndCommandBuffer");
}

VulkanMlp::~VulkanMlp() {
	if (device_ != VK_NULL_HANDLE) {
		vkDeviceWaitIdle(device_);
		if (mapped_in_) vkUnmapMemory(device_, buf_in_.mem);
		if (mapped_logits_) vkUnmapMemory(device_, buf_logits_.mem);
		if (query_pool_) vkDestroyQueryPool(device_, query_pool_, nullptr);
		if (fence_) vkDestroyFence(device_, fence_, nullptr);
		if (cmd_pool_) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
		if (desc_pool_) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
		if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
		if (shader_) vkDestroyShaderModule(device_, shader_, nullptr);
		if (pipe_layout_) vkDestroyPipelineLayout(device_, pipe_layout_, nullptr);
		if (dsl_) vkDestroyDescriptorSetLayout(device_, dsl_, nullptr);

		destroy_buffer(buf_in_);
		destroy_buffer(buf_h1_);
		destroy_buffer(buf_h2_);
		destroy_buffer(buf_logits_);
		destroy_buffer(buf_w1_);
		destroy_buffer(buf_w2_);
		destroy_buffer(buf_w3_);
		destroy_buffer(buf_b1_);
		destroy_buffer(buf_b2_);
		destroy_buffer(buf_b3_);
		vkDestroyDevice(device_, nullptr);
	}
	if (instance_ != VK_NULL_HANDLE) {
		vkDestroyInstance(instance_, nullptr);
	}
}

uint32_t VulkanMlp::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const {
	VkPhysicalDeviceMemoryProperties mem_props{};
	vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props);
	for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
		if ((type_filter & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
			return i;
		}
	}
	throw std::runtime_error("Failed to find suitable Vulkan memory type");
}

VulkanMlp::Buffer VulkanMlp::create_buffer(VkDeviceSize size) const {
	Buffer b{};
	b.size = size;

	VkBufferCreateInfo binfo{};
	binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	binfo.size = size;
	binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	vk_check(vkCreateBuffer(device_, &binfo, nullptr, &b.buf), "vkCreateBuffer");

	VkMemoryRequirements req{};
	vkGetBufferMemoryRequirements(device_, b.buf, &req);

	VkMemoryAllocateInfo ainfo{};
	ainfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	ainfo.allocationSize = req.size;
	ainfo.memoryTypeIndex = find_memory_type(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	vk_check(vkAllocateMemory(device_, &ainfo, nullptr, &b.mem), "vkAllocateMemory");
	vk_check(vkBindBufferMemory(device_, b.buf, b.mem, 0), "vkBindBufferMemory");
	return b;
}

void VulkanMlp::destroy_buffer(Buffer& b) const {
	if (b.buf) vkDestroyBuffer(device_, b.buf, nullptr);
	if (b.mem) vkFreeMemory(device_, b.mem, nullptr);
	b = {};
}

void VulkanMlp::upload_to_buffer(const Buffer& b, const void* src, VkDeviceSize size) const {
	void* dst = nullptr;
	vk_check(vkMapMemory(device_, b.mem, 0, size, 0, &dst), "vkMapMemory(upload)");
	std::memcpy(dst, src, static_cast<size_t>(size));
	vkUnmapMemory(device_, b.mem);
}

void VulkanMlp::upload_weights_and_biases(
	const int8_t* w1, const int32_t* b1,
	const int8_t* w2, const int32_t* b2,
	const int8_t* w3, const int32_t* b3) {
	upload_to_buffer(buf_w1_, w1, buf_w1_.size);
	upload_to_buffer(buf_b1_, b1, buf_b1_.size);
	upload_to_buffer(buf_w2_, w2, buf_w2_.size);
	upload_to_buffer(buf_b2_, b2, buf_b2_.size);
	upload_to_buffer(buf_w3_, w3, buf_w3_.size);
	upload_to_buffer(buf_b3_, b3, buf_b3_.size);
}

void VulkanMlp::upload_weights_and_biases_fp32(
	const float* w1, const float* b1,
	const float* w2, const float* b2,
	const float* w3, const float* b3) {
#if USE_FP16
	std::vector<uint16_t> w1_t = transpose_fp16_scaled(w1, h1_dim_, in_dim_, 0.0625f);
	std::vector<uint16_t> w2_t = transpose_fp16_scaled(w2, h2_dim_, h1_dim_, 0.0625f);
	std::vector<uint16_t> w3_t = transpose_fp16_scaled(w3, out_dim_, h2_dim_, 0.0625f);
#else
	std::vector<float> w1_t = transpose_fp32(w1, h1_dim_, in_dim_);
	std::vector<float> w2_t = transpose_fp32(w2, h2_dim_, h1_dim_);
	std::vector<float> w3_t = transpose_fp32(w3, out_dim_, h2_dim_);
#endif

	upload_to_buffer(buf_w1_, w1_t.data(), buf_w1_.size);
	upload_to_buffer(buf_b1_, b1, buf_b1_.size);
	upload_to_buffer(buf_w2_, w2_t.data(), buf_w2_.size);
	upload_to_buffer(buf_b2_, b2, buf_b2_.size);
	upload_to_buffer(buf_w3_, w3_t.data(), buf_w3_.size);
	upload_to_buffer(buf_b3_, b3, buf_b3_.size);
}

VulkanRunStats VulkanMlp::run() const {
	vk_check(vkResetFences(device_, 1, &fence_), "vkResetFences");

	VkSubmitInfo submit{};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd_buf_;

	auto t0 = std::chrono::steady_clock::now();
	vk_check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
	vk_check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
	auto t1 = std::chrono::steady_clock::now();

	VulkanRunStats stats{};
	stats.wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

	if (timestamps_supported_) {
		uint64_t ts[2]{};
		VkResult qres = vkGetQueryPoolResults(device_, query_pool_, 0, 2, sizeof(ts), ts,
			sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
		if (qres == VK_SUCCESS && ts[1] >= ts[0]) {
			stats.gpu_us = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_ns_) / 1000.0;
		}
	}
	return stats;
}
