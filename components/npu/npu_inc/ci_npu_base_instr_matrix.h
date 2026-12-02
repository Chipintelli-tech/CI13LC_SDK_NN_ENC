#ifndef __CI_NPU_BASE_INSTR_MATRIX_H
#define	__CI_NPU_BASE_INSTR_MATRIX_H

#include "npu_csr.h"
#include "ci_npu_base_instr_csr.h"


/**
 * @brief 计算8bit乘法
 * 
 * @param w_ptr 模型偏移地址（NN内部模型buffer的偏移地址）
 * @param x_ptr 向量起始地址（NN内部向量的偏移地址）
 * @param size 向量长度（这个函数表示多少个8bit数据）
 * @return int32_t 计算结果
 */
static inline int32_t npu_mac_w_8bit_x_8bit(uint16_t w_ptr,uint16_t x_ptr,uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 =  x_ptr - NPU_OFFSET_ADDR;

	asm volatile (
		".insn r 0x0b, 0x7, 0x10, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	return rd ;
}


#if USE_OLD_INSTR
/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4，size需大于等于20
 * 
 * @param w_ptr 
 * @param x_ptr 
 * @param pack_len 
 * @param size 
 * @return int32_t 
 */
static inline int32_t npu_mac_w_8bit_x_8bit_pack_dqt_block(uint16_t w_ptr,uint16_t x_ptr,uint16_t pack_len,uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	asm volatile (
		".insn r 0x0b, 0x7, 0x13, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	return rd ;
}


static inline int32_t npu_mac_w_8bit_x_8bit_pack_dqt(uint16_t w_ptr,uint16_t x_ptr,
													uint16_t pack_len,uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	bool pw_wr_sram_disable = true;
	
	bool max_wr_sram_en = false;

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	asm volatile (
		".insn r 0x0b, 0x7, 0x53, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}
#endif


static inline int32_t npu_mac_w_8bit_x_8bit_pack_dqt_full(uint16_t w_ptr,uint16_t x_ptr,
													uint16_t pack_len,uint16_t size,
													bool pw_wr_sram_disable,bool max_wr_sram_en)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	asm volatile (
		".insn r 0x0b, 0x7, 0x53, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


#if USE_OLD_INSTR
/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4
 * 
 * @param w_ptr 
 * @param x_ptr 
 * @param pack_len 
 * @param size 
 * @return int32_t 
 */
static inline int32_t npu_mac_w_8bit_x_16bit_pack_dqt_block(uint16_t w_ptr,uint16_t x_ptr,uint16_t pack_len,uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	asm volatile (
		".insn r 0x0b, 0x7, 0x15, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	return rd ;
}


static inline int32_t npu_mac_w_8bit_x_16bit_pack_dqt(uint16_t w_ptr,uint16_t x_ptr,uint16_t pack_len,uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	bool pw_wr_sram_disable = true;
	
	bool max_wr_sram_en = false;

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	asm volatile (
		".insn r 0x0b, 0x7, 0x55, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	return rd ;
}
#endif


static inline int32_t npu_mac_w_8bit_x_16bit_pack_dqt_full(uint16_t w_ptr,uint16_t x_ptr,uint16_t pack_len,uint16_t size,
													bool pw_wr_sram_disable,bool max_wr_sram_en)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	rs1 &= ~(1 << 15);
	rs1 |= pw_wr_sram_disable << 15;

	rs2 &= ~(1 << 15);
	rs2 |= max_wr_sram_en << 15;

	asm volatile (
		".insn r 0x0b, 0x7, 0x55, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	return rd ;
}

#endif
