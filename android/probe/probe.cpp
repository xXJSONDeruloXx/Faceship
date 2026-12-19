// SPDX-License-Identifier: GPL-3.0-or-later
#define VK_USE_PLATFORM_ANDROID_KHR
#include <android/native_window_jni.h>
#include <jni.h>
#include <vulkan/vulkan.h>
#include <cstdio>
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
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "FaceShip Vulkan Probe";
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create.pApplicationInfo = &app;
    create.enabledExtensionCount = 2;
    create.ppEnabledExtensionNames = extensions;
    Instance instance;
    auto status = vkCreateInstance(&create, nullptr, &instance.handle);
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
            char text[512];
            std::snprintf(text, sizeof text,
                "%s\nVulkan %u.%u.%u; driver 0x%08x; vendor 0x%04x\nAndroid surface: graphics/present queue %u, %u formats, %u modes",
                properties.deviceName, VK_API_VERSION_MAJOR(properties.apiVersion),
                VK_API_VERSION_MINOR(properties.apiVersion), VK_API_VERSION_PATCH(properties.apiVersion),
                properties.driverVersion, properties.vendorID, q, formats, modes);
            return env->NewStringUTF(text);
        }
    }
    return env->NewStringUTF("No Vulkan graphics queue supports presentation to this surface");
}
