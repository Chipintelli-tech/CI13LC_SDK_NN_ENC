#include "ci13lc_npu_instr.h"
#include "ci13lc_npu_instr.h"
#include "ci_system.h"
#include <stdbool.h>

#ifndef __CI13LC_NPU_H
#define	__CI13LC_NPU_H



typedef enum
{
    CI_NPU_OP_SIGNED = 1,   //当前操作是有符号的
    CI_NPU_OP_UNSIGNED = 0, //当前操作是无符号的
}ci_npu_op_is_signed_t;


typedef enum
{
    CI_NPU_W_BUFFER_INDEX_A = 0,     //A buffer
    CI_NPU_W_BUFFER_INDEX_B = 1,     //B buffer
	CI_NPU_W_BUFFER_INDEX_ERR = 2,   //错误的buffer
}ci_npu_w_buffer_index_t;


typedef enum
{
    CI_NPU_BATCH_OUT_8BIT = 0,
    CI_NPU_BATCH_OUT_16BIT = 1,
    // CI_NPU_BATCH_OUT_32BIT_INT = 2,
    // CI_NPU_BATCH_OUT_FLOAT = 3,
}ci_npu_batch_out_mode_t;


void npu_operate_x_signed_ctr(ci_npu_op_is_signed_t is_signed);
void npu_operate_w_signed_ctr(ci_npu_op_is_signed_t is_signed);
void cinn_model_load_down_call_back(void);
void cnn_cmpt_csr_config(uint32_t* addr,bool is_end_pad,int skip_num,int chnl_num,uint16_t wrap_cnt,uint32_t sram_addr);

/**
 * @brief 根据查找表判断该位是否有效
 *
 * @param lut_base_addr 查找表基地址
 * @param num 检查的是第几个数是否有效
 * @return true 该点有效
 * @return false 该点无效
 */
static inline bool get_n_is_valid_from_lut(uint32_t lut_base_addr,uint32_t num)
{
	uint32_t* lut_p = (uint32_t*)lut_base_addr;
	int idx = num/32;
	int bit = num%32;
	if(lut_p[idx] & (1 << bit))
	{
		return true;
	}
	else
	{
		return false;
	}
}

uint32_t get_output_num_from_lut(uint32_t lut_addr,uint32_t num);
void npu_pack_wrap_config(uint16_t dst_addr,uint16_t cnt,bool gate,bool bias_gate,bool dynamic_relu);
void npu_memcpy_block(void* dst,void* src,uint32_t size);
void npu_memcpy(void* dst,void* src,uint32_t size);
uint32_t tcm_buffer_alloc(uint16_t size);

void ci_npu_float_to_int16_any_size(uint32_t src_addr,uint32_t dst_addr,uint32_t num,
                            float max_level,float min_level,float scale);

void ci_npu_float_to_bit8_any_size(uint32_t src_addr,uint16_t tcm_dst_addr,uint32_t num,
                                    float max_level,float min_level,float scale);
float get_cnn_one_wrap_max(void);

void npu_back_up_rslt_reg(void);
void npu_chk_rslt_reg(void);
void npu_init(void);

int npu_memcpy_chk(void* dst,void* src,uint32_t size);

//add by lq
void npu_batch_normal_quant_block(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode);
void npu_batch_normal_quant(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode);
void npu_batch_relu_quant_block(uint32_t dst,uint32_t src,uint16_t size,
                                float dqt,float max_val,float min_val,
                                ci_npu_batch_out_mode_t out_mode);
void npu_batch_relu_quant(uint32_t dst,uint32_t src,uint16_t size,
                            float dqt,float max_val,float min_val,
                            ci_npu_batch_out_mode_t out_mode);
void npu_sigmoid_init(float max,uint16_t table_size,uint32_t table_addr,ci_npu_batch_out_mode_t out_mode);
void npu_batch_sigmoid_quant(uint16_t data_size,uint32_t data_dst_addr,uint32_t data_src_addr);
void npu_tcm_disable(void);
void npu_tcm_enable(void);
void npu_wtcm_disable(void);
void npu_wtcm_enable(void);
void npu_set_exp_sum_value(float value);
void npu_4bit_lut_init(uint8_t lut_en,uint32_t lut_addr);
void npu_4bit_decompress(uint32_t src_addr,uint32_t des_addr,uint32_t length,uint8_t p_length,
					bool lut_en,uint32_t des_offset);
uint32_t get_real_out_num_from_lut_table(uint32_t* p,uint32_t size);
#endif
