#ifndef __CI_NPU_BASE_INSTR_CNN_H
#define	__CI_NPU_BASE_INSTR_CNN_H

#include "npu_csr.h"
#include "ci_npu_base_instr_csr.h"

/**
 * @brief cnn计算  ！！！注意：NPU在算CNN的时候，cpu不能访问TCM，否则会出错！！！
 * 
 * @param slice_cnt 需要计算多少次wrap=滑帧的次数=输出维度
 * @param wt_base_addr wbuffer的偏移地址
 * @param tcm_dst_addr 一次wrap的tcm输出缓存地址
 * @param tcm_base_addr x数据的tcm输入缓存地址
 * @param cnn_wrap_cn 一次wrap计算的输出结果个数
 */
static inline void cnn_cmpt(uint16_t slice_cnt,uint16_t wt_base_addr,
							uint16_t tcm_dst_addr,uint16_t tcm_base_addr,
							uint16_t cnn_wrap_cn)
{
	int32_t rd;
	uint32_t rs1 = (cnn_wrap_cn << 24) | (slice_cnt << 16) | (wt_base_addr);
	uint32_t rs2 =  (tcm_dst_addr << 16) | (tcm_base_addr) ;

	bool pw_wr_sram_disable = false;
	
	bool max_wr_sram_en = false;

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x11, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}

/**
 * @brief cnn计算
 * 
 * @param slice_cnt 
 * @param wt_base_addr 
 * @param tcm_dst_addr 
 * @param tcm_base_addr 
 * @param cnn_wrap_cn 
 * @param pw_wr_sram_disable 
 * @param max_wr_sram_en 
 */
static inline void cnn_cmpt_full(uint16_t slice_cnt,
                                 uint16_t wt_base_addr,
								 uint16_t tcm_dst_addr,
                                 uint16_t tcm_base_addr,
								 uint16_t cnn_wrap_cn,
                                 bool pw_wr_sram_disable,
								 bool max_wr_sram_en)
{
	int32_t rd;
	uint32_t rs1 = (cnn_wrap_cn << 24) | (slice_cnt << 16) | (wt_base_addr);
	uint32_t rs2 =  (tcm_dst_addr << 16) | (tcm_base_addr) ;

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x11, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}


#if USE_OLD_INSTR

/**
 * @brief 调用此指令，CNN开始下一笔wrap
 */
static inline void npu_cnn_continue(void)
{
	int32_t rd ;
	
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x4, 0x16, %0, %1, x0"
		:"=r"(rd)
		:"r"(0)
	);
	__asm volatile("fence");//内存栅栏，防止优化乱序执行
}
#endif


#endif
