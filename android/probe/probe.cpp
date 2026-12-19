// SPDX-License-Identifier: GPL-3.0-or-later
#define VK_USE_PLATFORM_ANDROID_KHR
#include <android/native_window_jni.h>
#include <jni.h>
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <string>
#include "present.h"
#include <memory>
#include <vector>

namespace {
struct Instance {
    VkInstance handle{};
    ~Instance() { if (handle) vkDestroyInstance(handle, nullptr); }
};
struct Surface {
    VkInstance instance;
    VkSurfaceKHR handle{};
    ~Surface() { if (handle) vkDestroySurfaceKHR(instance, handle, nullptr); }
};

jstring error(JNIEnv* env, const char* operation, VkResult status) {
    char text[96];
    std::snprintf(text, sizeof text, "%s failed (%d)", operation, int(status));
    return env->NewStringUTF(text);
}
} // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_org_faceship_probe_ProbeActivity_inspectSurface(JNIEnv* env, jclass, jobject surface) {
    std::unique_ptr<ANativeWindow, decltype(&ANativeWindow_release)>
        window(ANativeWindow_fromSurface(env, surface), ANativeWindow_release);
    if (!window) return env->NewStringUTF("No Android window");

    const char* extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    uint32_t extensionCount = 0;
    auto status = vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr);
    if (status != VK_SUCCESS) return error(env, "vkEnumerateInstanceExtensionProperties", status);
    std::vector<VkExtensionProperties> instanceExtensions(extensionCount);
    if (extensionCount) status = vkEnumerateInstanceExtensionProperties(
        nullptr, &extensionCount, instanceExtensions.data());
    if (status != VK_SUCCESS) return error(env, "vkEnumerateInstanceExtensionProperties", status);
    bool directLoader = false;
    for (uint32_t i = 0; i < extensionCount; ++i)
        directLoader |= std::strcmp(instanceExtensions[i].extensionName, VK_LUNARG_DIRECT_DRIVER_LOADING_EXTENSION_NAME) == 0;
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "FaceShip Vulkan Probe";
    uint32_t loaderApi = VK_API_VERSION_1_0;
    const auto version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (version) version(&loaderApi);
    app.apiVersion = loaderApi >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : loaderApi;
    VkInstanceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create.pApplicationInfo = &app;
    create.enabledExtensionCount = 2;
    create.ppEnabledExtensionNames = extensions;
    Instance instance;
    status = vkCreateInstance(&create, nullptr, &instance.handle);
    if (status != VK_SUCCESS) return error(env, "vkCreateInstance", status);

    VkAndroidSurfaceCreateInfoKHR windowInfo{};
    windowInfo.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    windowInfo.window = window.get();
    Surface target{instance.handle};
    status = vkCreateAndroidSurfaceKHR(instance.handle, &windowInfo, nullptr, &target.handle);
    if (status != VK_SUCCESS) return error(env, "vkCreateAndroidSurfaceKHR", status);

    uint32_t count = 0;
    status = vkEnumeratePhysicalDevices(instance.handle, &count, nullptr);
    if (status != VK_SUCCESS) return error(env, "vkEnumeratePhysicalDevices", status);
    std::vector<VkPhysicalDevice> devices(count);
    if (count) {
        status = vkEnumeratePhysicalDevices(instance.handle, &count, devices.data());
        if (status != VK_SUCCESS) return error(env, "vkEnumeratePhysicalDevices", status);
    }
    for (uint32_t d = 0; d < count; ++d) {
        auto device = devices[d];
        uint32_t queues = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queues, nullptr);
        std::vector<VkQueueFamilyProperties> families(queues);
        if (queues) vkGetPhysicalDeviceQueueFamilyProperties(device, &queues, families.data());
        for (uint32_t q = 0; q < queues; ++q) {
            VkBool32 present = VK_FALSE;
            if (!(families[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ||
                vkGetPhysicalDeviceSurfaceSupportKHR(device, q, target.handle, &present) != VK_SUCCESS ||
                !present) continue;
            uint32_t formats = 0, modes = 0;
            if (vkGetPhysicalDeviceSurfaceFormatsKHR(device, target.handle, &formats, nullptr) != VK_SUCCESS ||
                vkGetPhysicalDeviceSurfacePresentModesKHR(device, target.handle, &modes, nullptr) != VK_SUCCESS ||
                !formats || !modes) continue;
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(device, &properties);
            const bool vulkan13 = app.apiVersion >= VK_API_VERSION_1_3 &&
                                  properties.apiVersion >= VK_API_VERSION_1_3;
            const char* driverName = "unavailable";
            VkPhysicalDeviceDriverProperties driver{};
            VkPhysicalDeviceVulkan13Features v13{};
            VkPhysicalDeviceFeatures2 features{};
            if (vulkan13) {
                driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                VkPhysicalDeviceProperties2 extended{};
                extended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                extended.pNext = &driver;
                const auto getProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                    vkGetInstanceProcAddr(instance.handle, "vkGetPhysicalDeviceProperties2"));
                const auto getFeatures = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                    vkGetInstanceProcAddr(instance.handle, "vkGetPhysicalDeviceFeatures2"));
                if (getProps) { getProps(device, &extended); driverName = driver.driverName; }
                v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = &v13;
                if (getFeatures) getFeatures(device, &features);
            }
            uint32_t n = 0;
            status = vkEnumerateDeviceExtensionProperties(device, nullptr, &n, nullptr);
            if (status != VK_SUCCESS) return error(env, "vkEnumerateDeviceExtensionProperties", status);
            std::vector<VkExtensionProperties> names(n);
            if (n) status = vkEnumerateDeviceExtensionProperties(device, nullptr, &n, names.data());
            if (status != VK_SUCCESS) return error(env, "vkEnumerateDeviceExtensionProperties", status);
            bool swapchain = false, push = false;
            for (uint32_t i = 0; i < n; ++i) {
                swapchain |= std::strcmp(names[i].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0;
                push |= std::strcmp(names[i].extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0;
            }
            std::string missing;
            const auto need = [&](bool present, const char* name) {
                if (!present) { if (!missing.empty()) missing += ", "; missing += name; }
            };
            need(vulkan13, "Vulkan 1.3");
            need(features.features.dualSrcBlend, "dual-source blending");
            need(features.features.samplerAnisotropy, "anisotropy");
            need(swapchain, "swapchain");
            need(push, "push descriptors");
            need(v13.dynamicRendering, "dynamic rendering");
            need(v13.synchronization2, "synchronization2");
            const auto frame = swapchain ? presentProbeFrame(device, q, target.handle) : VK_ERROR_EXTENSION_NOT_PRESENT;
            char text[1024];
            std::snprintf(text, sizeof text,
                "%s\nVulkan %u.%u.%u; %s (0x%08x)\nAndroid queue %u; %u formats, %u modes"
                "\nFaceShip graphics prerequisites: %s\nStock frame present result: %d"
                "\nStandard direct driver extension: %s",
                properties.deviceName, VK_API_VERSION_MAJOR(properties.apiVersion),
                VK_API_VERSION_MINOR(properties.apiVersion), VK_API_VERSION_PATCH(properties.apiVersion),
                driverName, properties.driverVersion, q, formats, modes,
                missing.empty() ? "met" : missing.c_str(), int(frame), directLoader ? "available" : "not advertised");
            return env->NewStringUTF(text);
        }
    }
    return env->NewStringUTF("No Vulkan graphics queue supports presentation to this surface");
}
