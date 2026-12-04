#include <vulkan/vulkan.h>
#include <stdio.h>
int main(void) {
 VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="dataset_gpu_probe",.apiVersion=VK_API_VERSION_1_1};
 VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
 VkInstance inst; if(vkCreateInstance(&ci,0,&inst)!=VK_SUCCESS)return 1;
 uint32_t n=0;vkEnumeratePhysicalDevices(inst,&n,0);if(n>32)return 2;
 VkPhysicalDevice devices[32];vkEnumeratePhysicalDevices(inst,&n,devices);
 for(uint32_t i=0;i<n;i++) {
  VkPhysicalDeviceIDProperties id={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceProperties2 props={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&id};
  vkGetPhysicalDeviceProperties2(devices[i],&props);
  printf("%u GPU-",i);
  for(int k=0;k<16;k++){if(k==4||k==6||k==8||k==10)printf("-");printf("%02x",id.deviceUUID[k]);}
  printf(" %s\n",props.properties.deviceName);
 }
 vkDestroyInstance(inst,0);return 0;
}
