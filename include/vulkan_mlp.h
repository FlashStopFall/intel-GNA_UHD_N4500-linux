#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>

struct VulkanRunStats {
	double wall_us; // Submit + fence wait (host round-trip)
	double gpu_us;  // Hardware timestamp delta inside command buffer
};

class VulkanMlp {
public:
	VulkanMlp(const std::string& spv_path,
		uint16_t in_dim, uint16_t h1_dim, uint16_t h2_dim, uint16_t out_dim,
		uint32_t batch, bool fp32_mode = false);
	~VulkanMlp();

	VulkanMlp(const VulkanMlp&) = delete;
	VulkanMlp& operator=(const VulkanMlp&) = delete;

	void upload_weights_and_biases(
		const int8_t* w1, const int32_t* b1,
		const int8_t* w2, const int32_t* b2,
		const int8_t* w3, const int32_t* b3);

	void upload_weights_and_biases_fp32(
		const float* w1, const float* b1,
		const float* w2, const float* b2,
		const float* w3, const float* b3);

	int16_t* input_ptr() { return reinterpret_cast<int16_t*>(mapped_in_); }
	const int32_t* logits_ptr() const { return reinterpret_cast<const int32_t*>(mapped_logits_); }

	float* input_ptr_fp32() { return reinterpret_cast<float*>(mapped_in_); }
	const float* logits_ptr_fp32() const { return reinterpret_cast<const float*>(mapped_logits_); }

	const std::string& device_name() const { return device_name_; }

	VulkanRunStats run() const;

private:
	struct Buffer {
		VkBuffer buf = VK_NULL_HANDLE;
		VkDeviceMemory mem = VK_NULL_HANDLE;
		VkDeviceSize size = 0;
	};

	uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const;
	Buffer create_buffer(VkDeviceSize size) const;
	void destroy_buffer(Buffer& b) const;
	void upload_to_buffer(const Buffer& b, const void* src, VkDeviceSize size) const;

	uint16_t in_dim_;
	uint16_t h1_dim_;
	uint16_t h2_dim_;
	uint16_t out_dim_;
	uint32_t batch_;
	bool fp32_mode_ = false;

	std::string device_name_;
	float timestamp_period_ns_ = 0.0f;
	bool timestamps_supported_ = false;

	VkInstance instance_ = VK_NULL_HANDLE;
	VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
	VkDevice device_ = VK_NULL_HANDLE;
	uint32_t queue_family_ = 0;
	VkQueue queue_ = VK_NULL_HANDLE;

	VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
	VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
	VkShaderModule shader_ = VK_NULL_HANDLE;
	VkPipeline pipeline_ = VK_NULL_HANDLE;
	VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
	VkDescriptorSet desc_sets_[3]{};

	VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
	VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
	VkFence fence_ = VK_NULL_HANDLE;
	VkQueryPool query_pool_ = VK_NULL_HANDLE;

	Buffer buf_in_{};
	Buffer buf_h1_{};
	Buffer buf_h2_{};
	Buffer buf_logits_{};
	Buffer buf_w1_{};
	Buffer buf_w2_{};
	Buffer buf_w3_{};
	Buffer buf_b1_{};
	Buffer buf_b2_{};
	Buffer buf_b3_{};

	void* mapped_in_ = nullptr;
	void* mapped_logits_ = nullptr;
};
