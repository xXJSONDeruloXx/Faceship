// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <vulkan/vulkan.h>

// Submit one solid-color frame through the same graphics/present queue.
VkResult presentProbeFrame(VkPhysicalDevice, uint32_t queueFamily, VkSurfaceKHR);
