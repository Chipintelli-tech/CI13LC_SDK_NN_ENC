#ifndef __CI_NPU_BASE_INSTR_QUANT_H
#define	__CI_NPU_BASE_INSTR_QUANT_H

#include "npu_csr.h"
#include "ci_npu_base_instr_csr.h"

/*quant最小长度是4*/

#if USE_OLD_INSTR
/**
 * @brief relu激活（浮点到定点），有量化操作，量化操作需要先将量化的dqt写入寄存器 batch_actv_dqt_value （6号寄存器）
 * 还可以通过 batch_rslt_short_en （11号寄存器）选择输出为16bit还是8bit
 * 
 * @param num 点数
 * @param dst_ptr 激活后的定点数据存放地址（TCM内部）
 * @param src_addr 待激活数据的源地址
 * @return int32_t 
 */
static inline void npu_batch_quant_relu_block(uint16_t dst_ptr,uint32_t src_addr,uint16_t num)
{
	// npu_back_up_rslt_reg();
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16)|(dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x3, 0x24, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	// npu_chk_rslt_reg();
}


static inline void npu_batch_quant_relu(uint16_t dst_ptr,uint32_t src_addr,uint16_t num)
{
	// npu_back_up_rslt_reg();
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16)|(dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x3, 0x64, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
	// npu_chk_rslt_reg();
}

/**
 * @brief 普通量化指令
 * 
 * @param num 量化输入数据的个数（1-2047个float数）
 * @param dst_ptr 目标地址(TCM内部）
 * @param src_addr 源地址(SRAM/TCM可配)
 */
static inline int32_t npu_batch_quant_none_block(uint16_t dst_ptr,uint32_t src_addr,uint16_t num)
{
	// npu_back_up_rslt_reg();
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31) | (num << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x3, 0x25, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	// npu_chk_rslt_reg();
}

/**
 * @brief 普通量化指令
 * 
 * @param num 量化输入数据的个数（1-2047个float数）
 * @param dst_ptr 目标地址(TCM内部）
 * @param src_addr 源地址(SRAM/TCM可配)
 */
static inline int32_t npu_batch_quant_none(uint16_t dst_ptr,uint32_t src_addr,uint16_t size)
{
	// npu_back_up_rslt_reg();
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31) | (size << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x3, 0x65, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
	// npu_chk_rslt_reg();
}


/**
 * @brief 8bit反量化之后的浮点再求exp
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline int32_t npu_vi2f_exp_block(uint8_t sign,uint8_t src_sign,uint8_t rslt_sign,
									uint16_t plength,uint16_t size,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (sign << 31)|(rslt_sign << 30)|(src_sign << 29)|(plength << 16)|(dst_ptr);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x2d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	// npu_chk_rslt_reg();
}

static inline int32_t npu_vi2f_exp(uint8_t sign,uint8_t src_sign,uint8_t rslt_sign,
									uint16_t plength,uint16_t size,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (sign << 31)|(rslt_sign << 30)|(src_sign << 29)|(plength << 16)|(dst_ptr);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x6d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
	// npu_chk_rslt_reg();
}


/**
 * @brief 8bit反量化
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline int32_t npu_vi2f_block(uint8_t sign,uint16_t plength,uint16_t size,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (1 << 15) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (sign << 31)|(plength << 16)|(dst_ptr);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x2d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	// npu_chk_rslt_reg();
}


static inline int32_t npu_vi2f(uint8_t sign,uint16_t plength,uint16_t size,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (1 << 15) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (sign << 31)|(plength << 16)|(dst_ptr);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x6d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	while(npu_chk() & 1);
	// npu_chk_rslt_reg();
}
#endif


#endif
