/* TF_VK_AUTO_FLUSH and TF_VK_SPIN_US are cached because they are used per dispatch and per wait. The Advanced
 * settings tab changes them on engine reopen, so tf_vk_l0_reset_env_cache() must make the next use read them
 * again, including back to the default when the variable is unset. Includes the .c file to reach the statics;
 * needs no Vulkan device. */
#include "../engine/vulkan_m1/vk_layer0.c"

#define EXPECT(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main(void) {
    unsetenv("TF_VK_AUTO_FLUSH");
    unsetenv("TF_VK_SPIN_US");
    EXPECT(auto_flush_limit() == 1024u);
    EXPECT(fence_spin_ns() == 0ull);

    setenv("TF_VK_AUTO_FLUSH", "256", 1);
    setenv("TF_VK_SPIN_US", "50", 1);
    EXPECT(auto_flush_limit() == 1024u); /* cached: no getenv per dispatch */
    EXPECT(fence_spin_ns() == 0ull);
    tf_vk_l0_reset_env_cache();
    EXPECT(auto_flush_limit() == 256u);
    EXPECT(fence_spin_ns() == 50000ull);

    setenv("TF_VK_AUTO_FLUSH", "0", 1);
    tf_vk_l0_reset_env_cache();
    EXPECT(auto_flush_limit() == 0u);

    unsetenv("TF_VK_AUTO_FLUSH");
    unsetenv("TF_VK_SPIN_US");
    tf_vk_l0_reset_env_cache();
    EXPECT(auto_flush_limit() == 1024u);
    EXPECT(fence_spin_ns() == 0ull);

    printf("vk_env_reload_test ok\n");
    return 0;
}
