// SPDX-License-Identifier: GPL-3.0-or-later
#include "present.h"
#include <algorithm>
#include <vector>

namespace {
struct Frame {
    VkDevice device{};
    VkSwapchainKHR swapchain{};
    VkCommandPool pool{};
    VkSemaphore available{}, rendered{};
    bool submitted = false;

    ~Frame() {
        if (!device) return;
        if (submitted) vkDeviceWaitIdle(device);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (available) vkDestroySemaphore(device, available, nullptr);
        if (rendered) vkDestroySemaphore(device, rendered, nullptr);
        if (swapchain) vkDestroySwapchainKHR(device, swapchain, nullptr);
        vkDestroyDevice(device, nullptr);
    }
};

void transition(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout,
                VkImageLayout newLayout, VkPipelineStageFlags before, VkPipelineStageFlags after,
                VkAccessFlags source, VkAccessFlags target) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = source;
    barrier.dstAccessMask = target;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, before, after, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}
}

VkResult presentProbeFrame(VkPhysicalDevice physical, uint32_t family, VkSurfaceKHR surface) {
    VkSurfaceCapabilitiesKHR caps{};
    VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical, surface, &caps);
    if (r != VK_SUCCESS) return r;
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    if (!caps.currentExtent.width || !caps.currentExtent.height ||
        caps.currentExtent.width == UINT32_MAX || caps.currentExtent.height == UINT32_MAX)
        return VK_ERROR_OUT_OF_DATE_KHR;

    uint32_t formatCount = 0;
    r = vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &formatCount, nullptr);
    if (r != VK_SUCCESS) return r;
    if (!formatCount) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    r = vkGetPhysicalDeviceSurfaceFormatsKHR(physical, surface, &formatCount, formats.data());
    if (r != VK_SUCCESS) return r;
    if (!formatCount) return VK_ERROR_FORMAT_NOT_SUPPORTED;
    auto selected = std::find_if(formats.begin(), formats.begin() + formatCount, [](const auto& f) {
        return f.format == VK_FORMAT_R8G8B8A8_UNORM || f.format == VK_FORMAT_B8G8R8A8_UNORM ||
               f.format == VK_FORMAT_R8G8B8A8_SRGB || f.format == VK_FORMAT_B8G8R8A8_SRGB;
    });
    VkSurfaceFormatKHR format{};
    if (selected != formats.begin() + formatCount) format = *selected;
    else if (formats.front().format == VK_FORMAT_UNDEFINED)
        format = {VK_FORMAT_R8G8B8A8_UNORM, formats.front().colorSpace};
    else return VK_ERROR_FORMAT_NOT_SUPPORTED;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    const char* deviceExt[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = deviceExt;
    Frame frame;
    if ((r = vkCreateDevice(physical, &deviceInfo, nullptr, &frame.device)) != VK_SUCCESS) return r;
    VkQueue queue{};
    vkGetDeviceQueue(frame.device, family, 0, &queue);

    VkSwapchainCreateInfoKHR swapInfo{};
    swapInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    swapInfo.surface = surface;
    swapInfo.minImageCount = caps.minImageCount;
    swapInfo.imageFormat = format.format;
    swapInfo.imageColorSpace = format.colorSpace;
    swapInfo.imageExtent = caps.currentExtent;
    swapInfo.imageArrayLayers = 1;
    swapInfo.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    swapInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swapInfo.preTransform = caps.currentTransform;
    constexpr VkCompositeAlphaFlagBitsKHR alpha[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR};
    for (auto mode : alpha) {
        if (caps.supportedCompositeAlpha & mode) { swapInfo.compositeAlpha = mode; break; }
    }
    if (!swapInfo.compositeAlpha) return VK_ERROR_INITIALIZATION_FAILED;
    swapInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swapInfo.clipped = VK_TRUE;
    if ((r = vkCreateSwapchainKHR(frame.device, &swapInfo, nullptr, &frame.swapchain)) != VK_SUCCESS) return r;
    uint32_t count = 0;
    if ((r = vkGetSwapchainImagesKHR(frame.device, frame.swapchain, &count, nullptr)) != VK_SUCCESS) return r;
    if (!count) return VK_ERROR_INITIALIZATION_FAILED;
    std::vector<VkImage> images(count);
    if ((r = vkGetSwapchainImagesKHR(frame.device, frame.swapchain, &count, images.data())) != VK_SUCCESS) return r;

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if ((r = vkCreateSemaphore(frame.device, &semInfo, nullptr, &frame.available)) != VK_SUCCESS) return r;
    if ((r = vkCreateSemaphore(frame.device, &semInfo, nullptr, &frame.rendered)) != VK_SUCCESS) return r;
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = family;
    if ((r = vkCreateCommandPool(frame.device, &poolInfo, nullptr, &frame.pool)) != VK_SUCCESS) return r;
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = frame.pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    if ((r = vkAllocateCommandBuffers(frame.device, &alloc, &cmd)) != VK_SUCCESS) return r;
    uint32_t index = 0;
    r = vkAcquireNextImageKHR(frame.device, frame.swapchain, 500000000, frame.available, VK_NULL_HANDLE, &index);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return r;
    if (index >= count) return VK_ERROR_UNKNOWN;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((r = vkBeginCommandBuffer(cmd, &begin)) != VK_SUCCESS) return r;
    transition(cmd, images[index], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkClearColorValue blue{{0.02f, 0.30f, 0.70f, 1.0f}};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, images[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &blue, 1, &range);
    transition(cmd, images[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, 0);
    if ((r = vkEndCommandBuffer(cmd)) != VK_SUCCESS) return r;
    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &frame.available;
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &frame.rendered;
    if ((r = vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE)) != VK_SUCCESS) return r;
    frame.submitted = true;
    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &frame.rendered;
    present.swapchainCount = 1;
    present.pSwapchains = &frame.swapchain;
    present.pImageIndices = &index;
    return vkQueuePresentKHR(queue, &present);
}
