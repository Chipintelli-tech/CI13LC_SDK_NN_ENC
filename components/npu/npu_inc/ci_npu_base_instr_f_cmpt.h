#ifndef __CI_NPU_BASE_INSTR_F_CMPT_H
#define	__CI_NPU_BASE_INSTR_F_CMPT_H

#include "npu_csr.h"
#include "ci_npu_base_instr_csr.h"

/*带block的为阻塞指令，不带block的为非阻塞指令，后续统一使用非阻塞*/
/*向量的最值，加减操作，源地址在TCM的时候，最大值要根据TCM的大小来限制，TCM16k处理的浮点数为1-4096，TCM8k处理的浮点数为1-2048*/

#if USE_OLD_INSTR
/**
 * @brief 批处理获得带符号最大值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最大值
 */
static inline float npu_batch_max_block(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得带符号最大值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最大值
 */
static inline float npu_batch_max(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得带符号最小值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最小值
 */
static inline float npu_batch_min_block(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得带符号最小值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 带符号最小值
 */
static inline float npu_batch_min(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得绝对值最大值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最大值
 */
static inline float npu_batch_abs_max_block(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得绝对值最大值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最大值
 */
static inline float npu_batch_abs_max(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得绝对值最小值，输入为 num 个浮点数据
 * 
 * @param num 数据个数(SRAM:1-16383 TCM:2-4096)
 * @param src_addr 输入数据源地址（SRAM/TCM内部）
 * @return float 绝对值最小值
 */
static inline float npu_batch_abs_min_block(uint16_t num,uint32_t src_addr)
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
 * @brief 批处理获得绝对值最小值，输入为 num 个浮点数据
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
 * @brief 单操作数npu求exp指令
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
 * @brief npu多个操作数求exp之后求sum
 * 
 * @param num 数据个数  (内部byte为单位)
 * @param src_addr 数据源地址(TCM内部)
 * @return float expf之后求sum的值
 */
static inline float npu_exp_sum_block(uint16_t num,uint16_t src_addr)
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
 * @brief 向量求exp之后求sum
 * 
 * @param num 数据个数  (内部byte为单位)
 * @param src_addr 数据源地址(TCM内部)
 * @return float expf之后求sum的值
 */
static inline float npu_exp_sum(uint16_t num,uint16_t src_addr)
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
 * @brief 向量求和
 * 
 * @param num 数据个数（内部byte为单位）
 * @param src_addr 数据源地址（TCM内部）
 * @return float 求sum的值
 */
static inline float npu_vsum_block(uint16_t num,uint16_t src_addr)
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
 * @brief 向量求和
 * 
 * @param num 数据个数（内部byte为单位）
 * @param src_addr 数据源地址（TCM内部）
 * @return float 求sum的值
 */
static inline float npu_vsum(uint16_t num,uint16_t src_addr)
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
 * @brief npu 向量求exp 通过sum_en选配是否计算exp_sum
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param sum_en 是否计算sum
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 * @return float  sum_en返回sum的值
 */
static inline float npu_vexp_sum_block(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint8_t sum_en,
								uint16_t src_addr,uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (sum_en << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

	// .insn r opcode, {xd,xs1,xs2}, func7 , rd, rs1, rs2
	asm volatile (
		".insn r 0x0b, 0x7, 0x2a, %0, %1, %2"
		:"=r"(rd)
		:"r"(rs1), "r"(rs2)
	);

	__asm volatile("fence");
	float ret = *(float*)(&rd);

	return ret ;
}

/**
 * @brief npu 向量求exp 通过sum_en选配是否计算exp_sum
 * 
 * @param num 向量数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param sum_en 是否计算sum
 * @param src_addr 向量输入地址（TCM内部）
 * @param dst_ptr 向量输出地址（TCM内部）
 * @return float  sum_en返回sum的值
 */
static inline float npu_vexp_sum(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint8_t sum_en,
								uint16_t src_addr,uint16_t dst_ptr)
{
	int32_t rd;
	uint32_t rs1 = ((num<<2) << 16) | (src_addr - NPU_OFFSET_ADDR);
	uint32_t rs2 = (sum_en << 31)|(rslt_sign << 30)|(src_sign << 29)|(dst_ptr) ;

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
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vlog_block(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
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
	// npu_chk_rslt_reg();
}

/**
 * @brief 向量ln计算指令
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vlog(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr)
{
	// npu_back_up_rslt_reg();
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
	// npu_chk_rslt_reg();
}
#endif


/**
 * @brief 向量加上一个统一的标量
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scaler 标量的值
 */
static inline void npu_vadd_scaler_block(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr,float scaler)
{
	uint32_t value = *(uint32_t*)&scaler;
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
 * @brief 向量加上一个统一的标量
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scaler 标量的值
 */
static inline void npu_vadd_scaler(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr,float scaler)
{
	uint32_t value = *(uint32_t*)&scaler;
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
 * @brief 向量乘以一个统一的标量
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scaler 标量的值
 */
static inline void npu_vmult_scaler_block(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr,float scaler)
{
	uint32_t value = *(uint32_t*)&scaler;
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
 * @brief 向量乘以一个统一的标量
 * @param num 数据个数 (内部byte为单位)
 * @param src_sign 输入数据是否取负号（-x）
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 * @param scaler 标量的值
 */
static inline void npu_vmult_scaler(uint16_t num,uint8_t src_sign,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr,float scaler)
{
	uint32_t value = *(uint32_t*)&scaler;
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


#if USE_OLD_INSTR
/**
 * @brief 向量乘方
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline void npu_vsquare_block(uint16_t num,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr)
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
 * @brief 向量乘方
 * 
 * @param num 数据个数 (内部byte为单位)
 * @param rslt_sign 输出数据是否取负号 (-f(x))
 * @param src_addr 输入数据源地址（TCM内部）
 * @param dst_ptr 输出数据源地址（TCM内部）
 */
static inline int32_t npu_vsquare(uint16_t num,uint8_t rslt_sign,uint16_t src_addr,uint16_t dst_ptr)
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
#endif

#endif
