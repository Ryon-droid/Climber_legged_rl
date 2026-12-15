#pragma once

#include <cstdint>

namespace climber_stm32 {

// STM32 Cortex-M7/H7 CubeAI enables D-Cache; DMA reads directly from physical RAM.
// Always call cleanDCacheForDmaTx() before starting any DMA TX (UART/CAN/UI/SPI).
inline constexpr uintptr_t kDCacheLineSize = 32U;

inline void cleanDCacheForDmaTx(const void* address, uint32_t length) {
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
    if (address == nullptr || length == 0U) {
        return;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(address);
    const uintptr_t first_line = start & ~(kDCacheLineSize - 1U);
    const uintptr_t end_line =
        (start + static_cast<uintptr_t>(length) + kDCacheLineSize - 1U) & ~(kDCacheLineSize - 1U);
    SCB_CleanDCache_by_Addr(
        reinterpret_cast<uint32_t*>(first_line),
        static_cast<int32_t>(end_line - first_line));
#else
    (void)address;
    (void)length;
#endif
}

// Always call invalidateDCacheForDmaRx() after a DMA RX completes before CPU reads the buffer.
inline void invalidateDCacheForDmaRx(void* address, uint32_t length) {
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
    if (address == nullptr || length == 0U) {
        return;
    }
    const uintptr_t start = reinterpret_cast<uintptr_t>(address);
    const uintptr_t first_line = start & ~(kDCacheLineSize - 1U);
    const uintptr_t end_line =
        (start + static_cast<uintptr_t>(length) + kDCacheLineSize - 1U) & ~(kDCacheLineSize - 1U);
    SCB_InvalidateDCache_by_Addr(
        reinterpret_cast<uint32_t*>(first_line),
        static_cast<int32_t>(end_line - first_line));
#else
    (void)address;
    (void)length;
#endif
}

}  // namespace climber_stm32
