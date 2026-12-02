#ifndef __CI_NPU_BASE_INSTR_LS_H
#define	__CI_NPU_BASE_INSTR_LS_H

#include "npu_csr.h"
#include "ci_npu_base_instr_csr.h"

#if USE_OLD_INSTR
/**
 * @brief 加载数据（从系统RAM到NN内部的TCM偏移地址）
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr 目标地址：NN内部TCM偏移地址
 * @param src_addr 源地址：系统RAM地址 （sram/flash）
 * @return int32_t 无意义
 */
static inline void npu_load_block(uint16_t tcm_ptr,uint32_t src_addr,uint32_t size)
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
 * @brief 加载数据（从系统RAM到NN内部的TCM偏移地址）
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr 目标地址：NN内部TCM偏移地址
 * @param src_addr 源地址：系统RAM地址 （sram/flash）
 * @return int32_t 无意义
 */
static inline void npu_load(uint16_t tcm_ptr,uint32_t src_addr,uint32_t size)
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
 * @brief 将NN内部TCM里面的数据搬运到系统RAM
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr NN内部TCM的偏移地址
 * @param dest_addr 系统RAM地址
 */
static inline void npu_store_block(uint32_t dest_addr,uint16_t tcm_ptr,uint16_t size)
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
 * @brief 将NN内部TCM里面的数据搬运到系统RAM
 * 
 * @param size 数据大小（byte）（需4字节对齐）
 * @param tcm_ptr NN内部TCM的偏移地址
 * @param dest_addr 系统RAM地址
 */
static inline void npu_store(uint32_t dest_addr,uint16_t tcm_ptr,uint16_t size)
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
#endif


/**
 * @brief tcm内部拷贝
 * 
 * @param src_addr 源地址（TCM内部）
 * @param des_addr 目标地址（TCM内部）
 * @param size 拷贝的大小（byte）(1-8*1024)（需4字节对齐？）
 */
static inline void npu_tcm_move_block(uint16_t des_addr, uint16_t src_addr, uint16_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | src_addr;
	uint32_t rs2 = (1<<31)|((0>>3) << 16) | (des_addr - NPU_OFFSET_ADDR);

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0d, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
}

#if 1//USE_OLD_INSTR
/**
 * @brief tcm内部拷贝
 * 
 * @param src_addr 源地址（TCM内部）
 * @param des_addr 目标地址（TCM内部）
 * @param size 拷贝的大小（byte）(1-8*1024)（需4字节对齐？）
 */
static inline void npu_tcm_move(uint16_t des_addr, uint16_t src_addr, uint16_t size)
{
	// npu_back_up_rslt_reg();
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
#endif

/**
 * @brief 系统内存拷贝到模型buffer地址
 * 
 * @param src_addr 源地址（SRAM）
 * @param des_addr 目标地址（WA/WB）
 * @param size 拷贝的大小（byte）(1-8*1024)（需4字节对齐？）
 */
static inline void npu_load_wt(npu_w_buffer_num_t dst,uint32_t src_addr,uint16_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) ;
	if(NPU_W_BUFFER_B == dst)
	{
		asm volatile (
			".insn r 0x0b, 0x3, 0xB, %0, %1, %2"
			:"=r"(rd)
			:"r"(rs1), "r"(src_addr)
		);
	}
	else
	{
		asm volatile (
			".insn r 0x0b, 0x3, 0xA, %0, %1, %2"
			:"=r"(rd)
			:"r"(rs1), "r"(src_addr)
		);
	}
}

/**
 * @brief 系统内存拷贝到模型buffer地址
 * 
 * @param src_addr 源地址（SRAM）
 * @param dst 目标地址（WA/WB）
 * @param offset 目标地址的偏移(byte) (需4字节对齐)
 * @param size 拷贝的大小（byte）(1-8*1024)（需4字节对齐？）
 */
static inline void npu_load_wt_offset(npu_w_buffer_num_t dst,uint16_t offset,uint32_t src_addr,uint16_t size)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (offset >> 2);
	if(NPU_W_BUFFER_B == dst)
	{
		asm volatile (
			".insn r 0x0b, 0x3, 0xB, %0, %1, %2"
			:"=r"(rd)
			:"r"(rs1), "r"(src_addr)
		);
	}
	else
	{
		asm volatile (
			".insn r 0x0b, 0x3, 0xA, %0, %1, %2"
			:"=r"(rd)
			:"r"(rs1), "r"(src_addr)
		);
	}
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
 * @return int32_t 
 */
static inline void is_ldm_4bit_lut(uint32_t src_addr,uint8_t wbuf_idx,uint16_t length, uint16_t plength, uint8_t lut_en)
{
	// npu_back_up_rslt_reg();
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

#if USE_OLD_INSTR
/**
 * @brief 加载查找表
 * 
 * @param size 搬运的大小（这里的单位是byte，配置范围0-512，需要是4的倍数）
 * @param src_addr 源地址（word对齐的地址）(sram)
 */
static inline void npu_load_lut_block(uint16_t size, uint32_t src_addr)
{
	// npu_back_up_rslt_reg();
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
 * @brief 加载查找表
 * 
 * @param size 搬运的大小（这里的单位是byte，配置范围0-512，需要是4的倍数）
 * @param src_addr 源地址（word对齐的地址）(sram)
 */
static inline void npu_load_lut(uint16_t size, uint32_t src_addr)
{
	// npu_back_up_rslt_reg();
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
 * @brief 存储查找表查表之后的数据指令，查找的数据类型只能是32bit的数据
 * 
 * @param num 查找数据个数（内部byte为单位）（配置范围0-4096，且为4的倍数）
 * @param src_addr 输入数据地址（TCM内部）
 * @param des_addr 输入数据地址（TCM内部）
 * @param lut_offset_num (内部byte为单位) 从查找表的第多少个数开始查表(0-4096配置为8的倍数)
 * @return int32_t 
 */
static inline int32_t npu_mov_lut_data_block(uint16_t num,uint16_t src_addr,uint16_t des_addr,uint16_t lut_offset_num)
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
 * @brief 存储查找表查表之后的数据指令，查找的数据类型只能是32bit的数据
 * 
 * @param num 查找数据个数（内部byte为单位）（配置范围0-4096，且为4的倍数）
 * @param src_addr 输入数据地址（TCM内部）
 * @param des_addr 输入数据地址（TCM内部）
 * @param lut_offset_num (内部byte为单位) 从查找表的第多少个数开始查表(0-4096配置为8的倍数)
 * @return int32_t 查找到有效数据的个数
 */
static inline int32_t npu_mov_lut_data(uint16_t num,uint16_t src_addr,uint16_t des_addr,uint16_t lut_offset_num)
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
#endif


#if 0
/**
 * @brief 加载数据到A buffer（从NN外部加载模型到NN内部的模型buffer）
 * 
 * @param size 大小（byte）
 * @param src_addr 源地址：数据地址（sram/flash）
 * @return int32_t 无意义
 */
static inline void npu_load_wt_to_A(uint16_t size, uint32_t src_addr)
{
	// npu_back_up_rslt_reg();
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
 * @return int32_t 无意义
 */
static inline void npu_load_wt_to_A_offset(uint16_t size, uint32_t src_addr,uint16_t offset)
{
	// npu_back_up_rslt_reg();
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
 * @return int32_t 无意义
 */
static inline void npu_load_wt_to_B(uint16_t size, uint32_t src_addr)
{
	// npu_back_up_rslt_reg();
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
 * @return int32_t 无意义
 */
static inline void npu_load_wt_to_B_offset(uint16_t size, uint32_t src_addr,uint16_t offset)
{
	// npu_back_up_rslt_reg();
	int32_t rd;
	uint32_t rs1 = (size << 16) | (offset >> 2);
	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x3, 0x0B, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(src_addr)
	);
}

#endif

//TODO: 0填充指令

#endif
