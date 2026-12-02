/**
 * @file ci13lc_npu_instr.h
 * @author xushuai (shuai.xu@chipintelli.com)
 * @brief npuv302 instruction function
 * @version 0.1
 * @date 2025-12-12
 * 
 * @copyright Copyright (c) 2025
 * 
 */

#ifndef __CI13LC_NPU_INSTR_H
#define	__CI13LC_NPU_INSTR_H

#include <stdint.h>
#include <stdbool.h>
#include "npu_csr.h"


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
 * @brief 加载数据（从系统RAM到NN内部的TCM偏移地址）
 * @note 非阻塞执行
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr 目标地址：NN内部TCM偏移地址
 * @param src_addr 源地址：系统RAM地址 （sram/flash）
 */
static inline void npu_load(uint16_t tcm_ptr, uint32_t src_addr, uint32_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (tcm_ptr - NPU_OFFSET_ADDR);
	asm volatile (
		".insn r 0x0b, 0x3, 0x48, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);

	__asm volatile("fence");//内存栅栏，防止优化乱序执行
    while(npu_chk() & 1);
}


/**
 * @brief 加载数据（从系统RAM到NN内部的TCM偏移地址）
 * @note 阻塞执行
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr 目标地址：NN内部TCM偏移地址
 * @param src_addr 源地址：系统RAM地址 （sram/flash）
 */
static inline void npu_load_block(uint16_t tcm_ptr, uint32_t src_addr, uint32_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (tcm_ptr - NPU_OFFSET_ADDR);
	asm volatile (
		".insn r 0x0b, 0x3, 0x08, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);

	__asm volatile("fence");//内存栅栏，防止优化乱序执行
}


/**
 * @brief 将NN内部TCM里面的数据搬运到系统RAM
 * @note 非阻塞执行
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr NN内部TCM的偏移地址
 * @param dest_addr 系统RAM地址
 */
static inline void npu_store(uint32_t dest_addr, uint16_t tcm_ptr, uint16_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (tcm_ptr - NPU_OFFSET_ADDR);
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x49, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(dest_addr)
	);

	__asm volatile("fence");
	while(npu_chk() & 1);
}


/**
 * @brief 将NN内部TCM里面的数据搬运到系统RAM
 * @note 阻塞执行
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr NN内部TCM的偏移地址
 * @param dest_addr 系统RAM地址
 */
static inline void npu_store_block(uint32_t dest_addr, uint16_t tcm_ptr, uint16_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (tcm_ptr - NPU_OFFSET_ADDR);
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x09, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(dest_addr)
	);

	__asm volatile("fence");
}


/**
 * @brief 加载数据到A buffer（从NN外部加载模型到NN内部的模型buffer）
 * 
 * @param size 大小（byte）
 * @param src_addr 源地址：数据地址（sram/flash）
 */
static inline void npu_load_wt_to_A(uint16_t size, uint32_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0A, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}


/**
 * @brief 加载数据到A buffer带offset偏移（从NN外部加载模型到NN内部的模型buffer）
 * 
 * @param size 大小（byte）
 * @param src_addr 源地址：数据地址（sram/flash）
 * @param offset 偏移（byte）
 */
static inline void npu_load_wt_to_A_offset(uint16_t size, uint32_t src_addr, uint16_t offset)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | (offset >> 2);
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0A, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}


/**
 * @brief 加载数据到B buffer（从NN外部加载模型到NN内部的模型buffer）
 * 
 * @param size 大小（byte）
 * @param src_addr 源地址：数据地址（sram/flash）
 */
static inline void npu_load_wt_to_B(uint16_t size, uint32_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0B, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}


/**
 * @brief 加载数据到B buffer带offset偏移（从NN外部加载模型到NN内部的模型buffer）
 * 
 * @param size 大小（byte）
 * @param src_addr 源地址：数据地址（sram/flash）
 * @param offset 偏移（word）
 */
static inline void npu_load_wt_to_B_offset(uint16_t size, uint32_t src_addr, uint16_t offset)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | (offset >> 2);
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0B, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}


/**
 * @brief 加载查找表
 * @note 非阻塞执行
 * 
 * @param size 搬运的大小（这里的单位是byte，配置范围0-512，需要是4的倍数）
 * @param src_addr 源地址（word对齐的地址）(sram)
 */
static inline void npu_load_lut(uint16_t size, uint32_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x4C, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);

	while(npu_chk() & 1);
}


/**
 * @brief 加载查找表
 * @note 阻塞执行
 * 
 * @param size 搬运的大小（这里的单位是byte，配置范围0-512，需要是4的倍数）
 * @param src_addr 源地址（word对齐的地址）(sram)
 */
static inline void npu_load_lut_block(uint16_t size, uint32_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0C, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}


/**
 * @brief 存储查找表查表之后的数据指令，查找的数据类型只能是32bit的数据
 * @note 非阻塞执行
 * 
 * @param num 查找数据个数（内部byte为单位）（配置范围0-4096，且为4的倍数）
 * @param src_addr 输入数据地址（TCM内部）
 * @param des_addr 输入数据地址（TCM内部）
 * @param lut_offset_num (内部byte为单位) 从查找表的第多少个数开始查表(0-4096配置为8的倍数)
 * @return int32_t 查找到有效数据的个数
 */
static inline int32_t npu_mov_lut_data(uint16_t num,
                                       uint16_t src_addr,
                                       uint16_t des_addr,
                                       uint16_t lut_offset_num)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | src_addr;
	uint32_t rs2 = ((lut_offset_num>>3) << 16) | (des_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x4d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
	return npu_csr_rd(NPU_REG_NB_INSTR_RSLT_VAL);
}


/**
 * @brief 存储查找表查表之后的数据指令，查找的数据类型只能是32bit的数据
 * @note 阻塞执行
 * 
 * @param num 查找数据个数（内部byte为单位）（配置范围0-4096，且为4的倍数）
 * @param src_addr 输入数据地址（TCM内部）
 * @param des_addr 输入数据地址（TCM内部）
 * @param lut_offset_num (内部byte为单位) 从查找表的第多少个数开始查表(0-4096配置为8的倍数)
 * @return int32_t 查找到有效数据的个数
 */
static inline int32_t npu_mov_lut_data_block(uint16_t num,
                                             uint16_t src_addr,
                                             uint16_t des_addr,
                                             uint16_t lut_offset_num)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | src_addr;
	uint32_t rs2 = ((lut_offset_num>>3) << 16) | (des_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x0d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	return rd ;
}


/**
 * @brief tcm内部拷贝
 * 
 * @param src_addr 源地址（TCM内部）
 * @param des_addr 目标地址（TCM内部）
 * @param size 拷贝的大小（byte）(1-8*1024), 需4字节对齐
 */
static inline void npu_tcm_mov(uint16_t des_addr, uint16_t src_addr, uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | src_addr;
	uint32_t rs2 = (1<<31)|((0>>3) << 16) | (des_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x4d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}

/**
 * @brief 数据置0
 * @note 非阻塞执行
 * 
 * @param dst_addr 置0数据的TCM内起始地址，字节对齐
 * @param shift_len 下一段的间隔长度，字节对齐
 * @param shift_num 数据置0的段数
 * @param zero_len 0的长度，字节对齐
 */
static inline void npu_store_zero(uint16_t dst_addr, 
                                  uint16_t shift_len, 
                                  uint16_t shift_num, 
                                  uint16_t zero_len)
{
	int32_t rd;
	uint32_t rs1 = (zero_len << 16) | shift_num;
	uint32_t rs2 = (shift_len << 16) | dst_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x4e, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 数据置0
 * @note 阻塞执行
 * 
 * @param dst_addr 置0数据的TCM内起始地址，字节对齐
 * @param shift_len 下一段的间隔长度，字节对齐
 * @param shift_num 数据置0的段数
 * @param zero_len 0的长度，字节对齐
 */
static inline void npu_store_zero_block(uint16_t dst_addr, 
                                        uint16_t shift_len, 
                                        uint16_t shift_num, 
                                        uint16_t zero_len)
{
	int32_t rd;
	uint32_t rs1 = (zero_len << 16) | shift_num;
	uint32_t rs2 = (shift_len << 16) | dst_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0e, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}


/**
 * @brief normal cnn计算，8bit数据、8bit权重 
 * 
 * @param slice_num 需要计算多少次wrap=滑帧的次数=输出维度 3~255
 * @param wt_base_addr wbuffer的偏移地址
 * @param tcm_dst_addr 一次wrap的tcm输出缓存地址
 * @param tcm_base_addr x数据的tcm输入缓存地址
 * @param cnn_wrap_cnt 一次wrap（单次滑窗）计算结果个数，对应输出的结果数
 * @param pw_wr_sram_disable 是否向sram写入结果
 * @param max_wr_sram_en max写入CSR寄存器还是写入sram
 */
static inline void npu_cnn_cmpt_full(uint16_t slice_num,
                                     uint16_t wt_base_addr,
								     uint16_t tcm_dst_addr,
                                     uint16_t tcm_base_addr,
								     uint16_t cnn_wrap_cnt,
                                     bool pw_wr_sram_disable,
								     bool max_wr_sram_en)
{
	int32_t rd;
	uint32_t rs1 = (cnn_wrap_cnt << 24) | (slice_num << 16) | (wt_base_addr);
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


/**
 * @brief int 4bit 模型解压缩至int 8bit模型的指令
 * 
 *  数据点数：num=lenght/(plength/2+8)*(plength/2+8)
 * @param src_addr 输入数据的地址
 * @param wbuf_idx 选择结果输出至哪个buffer(0:WA 1:WB)
 * @param length   本次load模型的长度（压缩后） （plength + 8（dqt，bias）） * 段数
 * @param plength  每段的byte个数（压缩后），段长 / 2
 * @param lut_en 使用内部16x8bit的查找表使能（无符号数8bit_lut_en必须为1）
 */
static inline void npu_is_ldm_4bit_lut(uint32_t src_addr,
                                       uint8_t wbuf_idx,
                                       uint16_t length, 
                                       uint16_t plength, 
                                       uint8_t lut_en)
{
	int32_t rd;
	uint32_t rs1 = (length << 16) | ((plength>>2) << 2) |(lut_en << 1)| wbuf_idx;
	uint32_t rs2 = src_addr ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x19, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);
}


/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4
 * @note 非阻塞执行
 * 
 * @param w_ptr 模型wt地址
 * @param x_ptr TCM中的数据存放地址
 * @param pack_len 每段数据的个数，不包括dqt
 * @param size 权重总的数据量，包含dqt、bias、relu
 * @return int32_t 计算结果
 */
static inline int32_t npu_mac_w_8bit_x_16bit_pack_dqt(uint16_t w_ptr,
                                                      uint16_t x_ptr,
                                                      uint16_t pack_len,
                                                      uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	asm volatile (
		".insn r 0x0b, 0x7, 0x55, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	return rd;
}


/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4
 * @note 阻塞执行
 * 
 * @param w_ptr 模型wt地址
 * @param x_ptr TCM中的数据存放地址
 * @param pack_len 每段数据的个数，不包括dqt
 * @param size 权重总的数据量，包含dqt、bias、relu
 * @return int32_t 计算结果
 */
static inline int32_t npu_mac_w_8bit_x_16bit_pack_dqt_block(uint16_t w_ptr,
                                                            uint16_t x_ptr,
                                                            uint16_t pack_len,
                                                            uint16_t size)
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


/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4，size需大于等于20
 * @note 非阻塞执行
 * 
 * @param w_ptr 模型wt地址
 * @param x_ptr TCM中的数据存放地址
 * @param pack_len 每段数据的个数，不包括dqt
 * @param size 权重总的数据量，包含dqt、bias、relu
 * @return int32_t 计算结果
 */
static inline int32_t npu_mac_w_8bit_x_8bit_pack_dqt(uint16_t w_ptr,
                                                     uint16_t x_ptr,
													 uint16_t pack_len,
                                                     uint16_t size)
{
	int32_t rd;
	uint32_t rs1 = (size << 16) | w_ptr;
	uint32_t rs2 = (pack_len << 16) | (x_ptr - NPU_OFFSET_ADDR);

	rs1 &= ~(1 << 15);
	rs1 |= true << 15; /* 未使用pw_wr_sram_disable */

	rs2 &= ~(1 << 15);
	rs2 |= false << 15; /* 未使用max_wr_sram_en */

	asm volatile (
		".insn r 0x0b, 0x7, 0x53, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 计算8bit成累加，且完成打包的分段反量化（乘N个dqt），比如256长度的一个乘累加，
 * 按照64进行分段，模型里每64个w后面跟一个float的dqt，就一共4段，整个的长度是256+4*4个byte
 * pack_len配置为64，size配置为256+4*4，size需大于等于20
 * @note 阻塞执行
 * 
 * @param w_ptr 模型wt地址
 * @param x_ptr TCM中的数据存放地址
 * @param pack_len 每段数据的个数，不包括dqt
 * @param size 权重总的数据量，包含dqt、bias、relu
 * @return int32_t 计算结果
 */
static inline int32_t npu_mac_w_8bit_x_8bit_pack_dqt_block(uint16_t w_ptr,
                                                           uint16_t x_ptr,
                                                           uint16_t pack_len,
                                                           uint16_t size)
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


/**
 * @brief 批处理获得绝对值最大值，输入为 num 个浮点数据
 * @note 非阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最大值
 */
static inline float npu_batch_abs_max(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	CI_ASSERT(src_addr <= NN_TCM_END_ADDR,"");
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x62, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief 批处理获得绝对值最大值，输入为 num 个浮点数据
 * @note 阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最大值
 */
static inline float npu_batch_abs_max_block(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x22, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	float ret = NUM_HEX_COV_TO_FLOAT_1(rd) ;
	__asm volatile("fence");
	return ret ;
}


/**
 * @brief 批处理获得带符号最大值，输入为 num 个浮点数据
 * @note 非阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最大值
 */
static inline float npu_batch_max(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x60, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);
	
	__asm volatile("fence");

	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief 批处理获得带符号最大值，输入为 num 个浮点数据
 * @note 阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最大值
 */
static inline float npu_batch_max_block(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x20, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);
	
	__asm volatile("fence");

	return NUM_HEX_COV_TO_FLOAT_1(rd) ;
}


/**
 * @brief 批处理获得带符号最小值，输入为 num 个浮点数据
 * @note 非阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最小值
 */
static inline float npu_batch_min(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x61, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);
	__asm volatile("fence");

	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief 批处理获得带符号最小值，输入为 num 个浮点数据
 * @note 阻塞执行 
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最小值
 */
static inline float npu_batch_min_block(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x21, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);
	float ret = NUM_HEX_COV_TO_FLOAT_1(rd) ;
	__asm volatile("fence");
	return ret ;
}


/**
 * @brief 批处理获得绝对值最小值，输入为 num 个浮点数据
 * @note 非阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最小值
 */
static inline float npu_batch_abs_min(uint16_t num,uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x63, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	
	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief 批处理获得绝对值最小值，输入为 num 个浮点数据
 * @note 阻塞执行
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最小值
 */
static inline float npu_batch_abs_min_block(uint16_t num, uint32_t src_addr)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x7, 0x23, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	float ret = NUM_HEX_COV_TO_FLOAT_1(rd) ;

	__asm volatile("fence");
	return ret ;
}


/**
 * @brief relu激活（浮点到定点），有量化操作，量化操作需要先将量化的dqt写入寄存器 batch_actv_dqt_value （6号寄存器）
 * 还可以通过 batch_rslt_short_en （11号寄存器）选择输出为16bit还是8bit
 * @note 非阻塞执行
 * 
 * @param dst_ptr 激活后的定点数据存放地址（TCM内部）
 * @param src_addr 待激活数据的源地址
 * @param num 数据个数
 */
static inline void npu_batch_quant_relu(uint16_t dst_ptr, uint32_t src_addr, uint16_t num)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31)|(num << 16)|(dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr;

	asm volatile (
		".insn r 0x0b, 0x3, 0x64, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief relu激活（浮点到定点），有量化操作，量化操作需要先将量化的dqt写入寄存器 batch_actv_dqt_value （6号寄存器）
 * 还可以通过 batch_rslt_short_en （11号寄存器）选择输出为16bit还是8bit
 * @note 阻塞执行
 * 
 * @param dst_ptr 激活后的定点数据存放地址（TCM内部）
 * @param src_addr 待激活数据的源地址
 * @param num 点数
 * @return int32_t 
 */
static inline void npu_batch_quant_relu_block(uint16_t dst_ptr, uint32_t src_addr, uint16_t num)
{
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
}


/**
 * @brief 普通量化指令
 * @note 非阻塞执行
 *  
 * @param dst_ptr 目标地址(TCM内部）
 * @param src_addr 源地址(SRAM/TCM可配)
 * @param num 量化输入数据的个数（1-2047个float数）
 */
static inline int32_t npu_batch_quant_none(uint16_t dst_ptr, uint32_t src_addr, uint16_t num)
{
	int tcm_sel = 0;
	if(src_addr >= NN_TCM_START_ADDR)
	{
		tcm_sel = 1;
	}
	int32_t rd;
	uint32_t rs1 = (tcm_sel << 31) | (num << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 = src_addr ;

	asm volatile (
		".insn r 0x0b, 0x3, 0x65, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 普通量化指令
 * @note 阻塞执行
 * 
 * @param dst_ptr 目标地址(TCM内部）
 * @param src_addr 源地址(SRAM/TCM可配)
 * @param num 量化输入数据的个数（1-2047个float数）
 */
static inline int32_t npu_batch_quant_none_block(uint16_t dst_ptr, uint32_t src_addr, uint16_t num)
{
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
}


/**
 * @brief 向量加上一个统一的标量
 * @note 非阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scalar 标量的值
 */
static inline void npu_vadd_scalar(uint16_t num,
                                   uint8_t src_sign,
                                   uint8_t rslt_sign,
                                   uint16_t src_addr,
                                   uint16_t dst_ptr,
                                   float scalar)
{
	uint32_t value = *(uint32_t*)&scalar;
	npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,value);
	int32_t rd;
	uint32_t rs1 = ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (src_sign << 31)|(rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x67, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 向量加上一个统一的标量
 * @note 阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scalar 标量的值
 */
static inline void npu_vadd_scalar_block(uint16_t num,
                                         uint8_t src_sign,
                                         uint8_t rslt_sign,
                                         uint16_t src_addr,
                                         uint16_t dst_ptr,
                                         float scalar)
{
	uint32_t value = *(uint32_t*)&scalar;
	npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,value);
	int32_t rd;
	uint32_t rs1 = ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (src_sign << 31)|(rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x27, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}


/**
 * @brief 向量乘方
 * @note 非阻塞执行
 * 
 * @param num 数据个数
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline int32_t npu_vsquare(uint16_t num, 
                                  uint8_t rslt_sign, 
                                  uint16_t src_addr, 
                                  uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = (1<<30) | ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x67, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 向量乘方
 * @note 阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vsquare_block(uint16_t num,
                                     uint8_t rslt_sign,
                                     uint16_t src_addr,
                                     uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = (1<<30) | ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x27, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}


/**
 * @brief 向量乘以一个统一的标量
 * @note 非阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scalar 标量的值
 */
static inline void npu_vmult_scalar(uint16_t num,
                                    uint8_t src_sign,
                                    uint8_t rslt_sign,
                                    uint16_t src_addr,
                                    uint16_t dst_ptr,
                                    float scalar)
{
	uint32_t value = *(uint32_t*)&scalar;
	npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,value);
	int32_t rd;
	uint32_t rs1 = (3<<30) | ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (src_sign << 31)|(rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x67, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 向量乘以一个统一的标量
 * @note 阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scalar 标量的值
 */
static inline void npu_vmult_scalar_block(uint16_t num,
                                          uint8_t src_sign,
                                          uint8_t rslt_sign,
                                          uint16_t src_addr,
                                          uint16_t dst_ptr,
                                          float scalar)
{
	uint32_t value = *(uint32_t*)&scalar;
	npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,value);
	int32_t rd;
	uint32_t rs1 = (3<<30) | ((num) << 16) | (dst_ptr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (src_sign << 31)|(rslt_sign << 30)|src_addr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x27, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}


/**
 * @brief 单操作数npu求exp指令
 * @note 非阻塞执行
 * 
 * @param op_data 操作数
 * @return float expf(op_data)
 */
static inline float npu_exp(float op_data)
{
	int32_t rd;

	uint32_t rs1 = *(uint32_t*)(&op_data) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x28, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	float ret = *(float*)(&rd);
	__asm volatile("fence");
	return  ret;
}


/**
 * @brief 向量求exp之后求sum
 * @note 非阻塞执行
 * 
 * @param num 数据个数  (内部byte为单位)
 * @param src_addr 数据源地址(TCM内部)
 * @return float expf之后求sum的值
 */
static inline float npu_exp_sum(uint16_t num, uint16_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x69, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief npu多个操作数求exp之后求sum
 * @note 阻塞执行
 * 
 * @param num 数据个数  (内部byte为单位)
 * @param src_addr 数据源地址(TCM内部)
 * @return float expf之后求sum的值
 */
static inline float npu_exp_sum_block(uint16_t num, uint16_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x29, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	float ret = *(float*)(&rd);
	__asm volatile("fence");

	return ret ;
}


/**
 * @brief 向量求和
 * @note 非阻塞执行
 * 
 * @param num 数据个数（内部byte为单位）
 * @param src_addr 数据源地址（TCM内部）
 * @return float 求sum的值
 */
static inline float npu_vsum(uint16_t num, uint16_t src_addr)
{
	npu_csr_wr(NPU_REG_EXP_SUM_INIT_VAL,0);
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | 1 << 15 | (src_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x69, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief 向量求和
 * @note 阻塞执行
 * 
 * @param num 数据个数（内部byte为单位）
 * @param src_addr 数据源地址（TCM内部）
 * @return float 求sum的值
 */
static inline float npu_vsum_block(uint16_t num, uint16_t src_addr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | 1 << 15 | (src_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x29, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	float ret = *(float*)(&rd);
	__asm volatile("fence");

	return ret ;
}


/**
 * @brief npu 向量求exp_sum
 * @note 非阻塞执行
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 * @return float  sum_en返回sum的值
 */
static inline float npu_vexp_sum(uint16_t num,
                                 uint8_t src_sign,
                                 uint8_t rslt_sign,
								 uint16_t src_addr,
                                 uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (1 << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x6a, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	
	while(npu_chk() & 1);

	float ret = get_cnn_one_wrap_max();
	
	return ret ;
}


/**
 * @brief npu 向量求exp_sum
 * @note 阻塞执行
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 * @return float  sum_en返回sum的值
 */
static inline float npu_vexp_sum_block(uint16_t num,
                                       uint8_t src_sign,
                                       uint8_t rslt_sign,
								       uint16_t src_addr,
                                       uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (1 << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x2a, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	float ret = *(float*)(&rd);

	return ret;
}


/**
 * @brief npu 向量求exp
 * @note 非阻塞执行
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 */
static inline void npu_vexp(uint16_t num,
                            uint8_t src_sign,
                            uint8_t rslt_sign,
							uint16_t src_addr,
                            uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (0 << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x6a, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	
	while(npu_chk() & 1);
}


/**
 * @brief npu 向量求exp
 * @note 阻塞执行
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 */
static inline void npu_vexp_block(uint16_t num,
                                  uint8_t src_sign,
                                  uint8_t rslt_sign,
							      uint16_t src_addr,
                                  uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (0 << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x2a, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	
	while(npu_chk() & 1);
}


/**
 * @brief 8bit反量化
 * @note 非阻塞执行
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline void npu_vi2f(uint8_t sign,
                            uint16_t plength,
                            uint16_t size,
                            uint16_t src_addr,
                            uint16_t dst_ptr)
{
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
}


/**
 * @brief 8bit反量化
 * @note 阻塞执行
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline void npu_vi2f_block(uint8_t sign,
                                  uint16_t plength,
                                  uint16_t size,
                                  uint16_t src_addr,
                                  uint16_t dst_ptr)
{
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
}


/**
 * @brief 8bit反量化之后的浮点再求exp
 * @note 非阻塞执行
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline void npu_vi2f_exp(uint8_t sign,
                                uint8_t src_sign,
                                uint8_t rslt_sign,
								uint16_t plength,
                                uint16_t size,
                                uint16_t src_addr,
                                uint16_t dst_ptr)
{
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
}


/**
 * @brief 8bit反量化之后的浮点再求exp
 * @note 阻塞执行
 * 
 * @param sign 输入数据有符号还是无符号 0:无符号 1：有符号 
 * @param src_sign 输入数据是否取负号（-x）（输入数据无符号不可用）
 * @param rslt_sign 输出数据是否取负号 (-f(x))（输入数据无符号不可用）
 * @param plength 输入数据的分段
 * @param size 输入数据的总长度，包含dqt(byte 单位)
 * @param src_addr tcm内部
 * @param dst_ptr tcm内部
 */
static inline void npu_vi2f_exp_block(uint8_t sign,
                                      uint8_t src_sign,
                                      uint8_t rslt_sign,
								      uint16_t plength,
                                      uint16_t size,
                                      uint16_t src_addr,
                                      uint16_t dst_ptr)
{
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
}


/**
 * @brief npu 求ln指令 
 * 
 * @param op_data 操作数
 * @return float logf(op_data)
 */
static inline float npu_log(float op_data)
{
	int32_t rd;

	uint32_t rs1 = *(uint32_t*)(&op_data) ;
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x6, 0x2b, %0, %1, x0"
		:"=r"(rd)
		:"r"(rs1)
	);

	float ret = *(float*)(&rd);
	__asm volatile("fence");
	return  ret;
}


/**
 * @brief 向量ln计算指令
 * @note 非阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vlog(uint16_t num,
                            uint8_t src_sign,
                            uint8_t rslt_sign,
                            uint16_t src_addr,
                            uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (rslt_sign << 31)|(src_sign << 30)|dst_ptr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x6c, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");

	while(npu_chk() & 1);
}


/**
 * @brief 向量ln计算指令
 * @note 阻塞执行
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vlog_block(uint16_t num,
                                  uint8_t src_sign,
                                  uint8_t rslt_sign,
                                  uint16_t src_addr,
                                  uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 =  (rslt_sign << 31)|(src_sign << 30)|dst_ptr;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x2c, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}

#endif

