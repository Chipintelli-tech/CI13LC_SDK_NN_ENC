#ifndef __CI_NPU_BASE_INSTR_H
#define	__CI_NPU_BASE_INSTR_H


#include "ci_npu_base_instr_csr.h"
#include "ci_npu_base_instr_f_cmpt.h"
#include "ci_npu_base_instr_ls.h"
#include "ci_npu_base_instr_matrix.h"
#include "ci_npu_base_instr_quant.h"
#include "ci_npu_base_instr_cnn.h"


/**
 * @brief 计算一个word中，1的个数
 * 
 * @param tmp 
 * @return uint32_t 
 */
static inline uint32_t get_valid_bit1_from_one_word(uint32_t tmp)
{
    tmp = (tmp & 0x55555555) + ((tmp>>1) & 0x55555555);
    tmp = (tmp & 0x33333333) + ((tmp>>2) & 0x33333333);
    tmp = (tmp & 0x0f0f0f0f) + ((tmp>>4) & 0x0f0f0f0f);
    tmp = (tmp & 0x00ff00ff) + ((tmp>>8) & 0x00ff00ff);
    tmp = (tmp & 0x0000ffff) + ((tmp>>16) & 0x0000ffff);
    return tmp;
}


#endif
