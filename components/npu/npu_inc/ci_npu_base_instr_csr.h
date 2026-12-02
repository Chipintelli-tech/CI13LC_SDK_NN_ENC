#ifndef __CI_NPU_BASE_INSTR_CSR_H
#define	__CI_NPU_BASE_INSTR_CSR_H


#include <stdint.h>
#include <stdbool.h>

#if USE_OLD_INSTR
/**
 * @brief 检查NPU状态
 * 
 * @return int 计算状态获取,对应bit位如下
 *       --31:24--------------10------------9-------------8-----------5--------4---------0
 *       --running_wrap_cnt---all_cnn_done--cnn_is_idle--cnn_is_hold--nb_busy--cnn_busy--total_busy
 */
static inline int npu_chk(void)
{
	int32_t rd ;
	
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x4, 0x26, %0, %1, x0"
		:"=r"(rd)
		:"r"(0)
	);
	
	return rd;
}


/**
 * @brief 读寄存器
 * 
 * @param addr NN内部寄存器的偏移地址
 * @return int32_t 寄存器值
 */
static inline uint32_t npu_csr_rd(uint8_t addr)
{
	int32_t rd ;
	
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x00, %0, %1, x0"
		:"=r"(rd)
		:"r"(addr)
	);

	__asm volatile("fence");//内存栅栏，防止优化乱序执行

	return rd ;
}


/**
 * @brief 写寄存器
 * 
 * @param addr NN内部寄存器的偏移地址
 * @param wdata 需要写的寄存器的值
 * @return int32_t 无意义
 */
static inline void npu_csr_wr(uint8_t addr, uint32_t wdata)
{
	int32_t rd;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x01, %0, %1, %2"
		:"=r"(rd)
		:"r"(addr), "r"(wdata)
	);

	__asm volatile("fence");//内存栅栏，防止优化乱序执行
}
#endif


#endif
