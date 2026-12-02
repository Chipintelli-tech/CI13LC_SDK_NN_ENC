/**
 * @file ci13lc_nn_cbb.h
 * @author xushuai (shuai.xu@chipintelli.com)
 * @brief 3.5代SDK基础代数指令头文件
 * @version 0.1
 * @date 2026-01-14
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#ifndef __CI13LC_NN_CBB_H
#define	__CI13LC_NN_CBB_H

#include "ci13lc_npu_instr.h"
#include "NN_memmap.h"
#include "ci13lc_npu.h"
#include "npu_csr.h"
#include "ci_log.h"
#include "FreeRTOS.h"

/**
 * @brief 基础代数运算指令计算的返回值，非0表示失败，0值表示运算成功
 * 
 */
typedef enum{
    RET_OK          = 0, /**< 运算完成 */ 
    RET_ADDR_ERR    = 1, /**< 地址不在有效范围 */
    RET_PARAM_ERR   = 2, /**< 传递参数不满足有效范围 */
    RET_TIMEOUT_ERR = 3, /**< 等待load wt时长超时 */
}ci_nn_cbb_ret_t;


/**
 * @brief NPU基础代数指令（Basic Algebra Instruction）断言检查，条件为0时，停止执行
 * 
 * @param x 条件表达式，判断是否为0
 * @param msg 断言失败后输出的信息，为字符串类型
 */
#if !SDK_RELEASE_EN 
#define NPU_BAI_ASSERT(x,msg)                       \
    if((x) == 0)                                    \
    {                                               \
        mprintf("NPU_BAI Error: %s", msg);          \
        mprintf("NPU_BAI Line: %d\n", __LINE__);    \   
    }                                               
#else    
#define NPU_BAI_ASSERT(x,msg) do{}while(0);                                           
#endif

#define WT_A_BUF_ADDR           (0x1fff4000U)       /**< 权重A buffer地址 */
#define WT_B_BUF_ADDR           (0x1fff6000U)       /**< 权重B buffer地址 */
#define A_B_BUF_SIZE            (8U*1024U)          /**< 权重A/B buffer字节大小 */
#define NPU_TCM_ADDR            (0x1fff0000U)       /**< NPU的TCM地址 */
#define NPU_TCM_SIZE            (16U*1024U)         /**< NPU的TCM字节大小 */

#define FLASH_SYS_BASE_ADDR     (0x50000000U)       /**< flash所在的系统地址 */
#define FLASH_SYS_SIZE          (4U*1024U*1024U)    /**< flash空间大小,最大为4M，具体根据使用芯片修改其范围大小 */

extern volatile bool load_wtbuf_done_flag;

extern ci_nn_cbb_ret_t is_tcm_addr_word_align_check(uint32_t addr);
extern ci_nn_cbb_ret_t is_flash_addr_word_align_check(uint32_t addr);
extern ci_nn_cbb_ret_t is_sram_addr_word_align_check(uint32_t addr);
extern void npu_init(void);
extern void npu_clk_rst_init(void);
extern void npu_csr_init(void);
extern void npu_csr_write(uint8_t addr, uint32_t wdata);
extern uint32_t npu_csr_read(uint8_t addr);
extern void vec_abs_int16(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern float cplx_mod(float real, float img);
extern float vec_max(uint32_t vec_addr, uint16_t vec_length);
extern float vec_abs_max(uint32_t vec_addr, uint16_t vec_length);
extern float vec_min(uint32_t vec_addr, uint16_t vec_length);
extern float vec_abs_min(uint32_t vec_addr, uint16_t vec_length);
extern ci_nn_cbb_ret_t scalar_add_vec(uint32_t vec_src_addr,
                                      uint32_t vec_dst_addr,
                                      uint16_t vec_length,
                                      float scalar);
extern ci_nn_cbb_ret_t scalar_mul_vec(uint32_t vec_src_addr, 
                                      uint32_t vec_dst_addr,
                                      uint16_t vec_length, 
                                      float scalar);
extern void vec_add_vec(uint32_t vec_a_addr,
                        uint32_t vec_b_addr,
                        uint32_t vec_dst_addr,
                        uint16_t vec_length);
extern float scalar_exp(float scalar);
extern ci_nn_cbb_ret_t vec_exp(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern float vec_exp_sum(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern float vec_sum(uint32_t vec_addr, uint16_t vec_length);
extern float scalar_ln(float scalar);
extern ci_nn_cbb_ret_t vec_ln(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern void vec_sqrt(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern ci_nn_cbb_ret_t vec_squ(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length);
extern ci_nn_cbb_ret_t load_model_from_flash_to_wt_buf(uint32_t src_model_addr, 
                                                      uint16_t dst_wt_offset_addr, 
                                                      ci_npu_w_buffer_index_t buffer_num, 
                                                      uint16_t data_size);
extern ci_nn_cbb_ret_t store_tcm_to_sram(uint32_t src_tcm_addr, uint32_t dst_sram_addr, uint16_t data_size);
extern ci_nn_cbb_ret_t store_wtbuf_to_sram(uint32_t dst_sram_addr, 
                                           uint16_t src_wt_offset_addr, 
                                           ci_npu_w_buffer_index_t buffer_num, 
                                           uint16_t data_size);                                          
extern ci_nn_cbb_ret_t load_model_from_sram_to_wt_buf(uint32_t src_model_addr, 
                                                     uint16_t dst_wt_offset_addr, 
                                                     ci_npu_w_buffer_index_t buffer_num,
                                                     uint16_t data_size);
extern ci_nn_cbb_ret_t decompress_4bit_model(uint32_t src_model_addr,
                                             uint16_t dst_wt_offset_addr, 
                                             ci_npu_w_buffer_index_t buffer_num, 
                                             uint16_t plen,
                                             uint16_t total_len,
                                             bool lut_en,
                                             uint32_t lut_addr);
extern ci_nn_cbb_ret_t load_fe_from_sram_to_tcm(uint32_t src_fe_addr, uint32_t dst_tcm_addr, uint16_t data_size);
extern ci_nn_cbb_ret_t wait_load_wtbuffer_done(void);
extern ci_nn_cbb_ret_t mov_tcm_to_tcm(uint32_t src_tcm_addr, uint32_t dst_tcm_addr, uint16_t data_size);
extern ci_nn_cbb_ret_t logsoftmax(uint32_t in_addr, uint32_t out_addr, uint16_t len);
extern ci_nn_cbb_ret_t sigmoid(uint32_t in_addr, uint32_t out_addr, uint16_t len);
extern float logsumexp(uint32_t in_addr, uint16_t len);
extern ci_nn_cbb_ret_t ci_tanh(uint32_t in_addr, uint32_t out_addr, uint16_t len);
extern ci_nn_cbb_ret_t softplus(uint32_t in_addr, uint32_t out_addr, uint16_t len);
extern void prelu(uint32_t in_addr, uint32_t out_addr, uint16_t len, float alpha);
extern ci_nn_cbb_ret_t normal_quant(uint32_t vec_src_addr,
                                    uint32_t vec_dst_addr,
                                    uint16_t vec_length,
                                    float *dqt,
                                    ci_npu_batch_out_mode_t bit_width);
extern ci_nn_cbb_ret_t relu_quant_pad20(uint32_t vec_src_addr,
                            uint32_t vec_dst_addr,
                            uint16_t vec_length,
                            float *dqt,
                            ci_npu_batch_out_mode_t bit_width);
extern ci_nn_cbb_ret_t relu_quant(uint32_t vec_src_addr,
                                  uint32_t vec_dst_addr,
                                  uint16_t vec_length,
                                  float *dqt,
                                  ci_npu_batch_out_mode_t bit_width);
extern ci_nn_cbb_ret_t fix_quant(uint32_t vec_src_addr,
                              uint32_t vec_dst_addr,
                              uint16_t vec_length,
                              float scale,
                              ci_npu_batch_out_mode_t bit_width);
extern ci_nn_cbb_ret_t fix_quant_interface(uint32_t vec_src_addr,
                            uint32_t vec_dst_addr,
                            uint16_t vec_length,
                            float scale,
                            ci_npu_batch_out_mode_t bit_width);

extern ci_nn_cbb_ret_t mat_mul_vec_i8x8_acc(uint32_t wtcm_addr,
                                            uint32_t xtcm_addr,
                                            uint32_t otcm_addr,
                                            uint16_t vx_length,
                                            uint16_t vo_length,
                                            uint16_t plen,
                                            bool bias_en,
                                            bool relu_en,
                                            ci_npu_op_is_signed_t w_signed,
                                            ci_npu_op_is_signed_t x_signed);
extern void dpcrn_npu_mac_w_8bit_x_16bit(uint32_t wtcm_addr,
                                  uint32_t xtcm_addr,
                                  uint32_t otcm_addr,
                                  uint16_t vx_length,
                                  uint16_t vo_length,
                                  uint16_t plen);

extern ci_nn_cbb_ret_t mat_mul_vec_i8x16_acc(uint32_t wtcm_addr,
                                             uint32_t xtcm_addr,
                                             uint32_t otcm_addr,
                                             uint16_t vx_length,
                                             uint16_t vo_length,
                                             uint16_t plen,
                                             bool bias_en,
                                             bool relu_en,
                                             ci_npu_op_is_signed_t w_signed,
                                             ci_npu_op_is_signed_t x_signed);
extern ci_nn_cbb_ret_t normal_cnn(uint32_t frame0_sram_addr,
                                  uint32_t frame1_sram_addr,
                                  uint32_t frame2_sram_addr,
                                  uint32_t wtcm_addr,
                                  uint8_t in_channels,
                                  uint8_t in_dimension,
                                  uint8_t out_channels,
                                  uint8_t skip_num,
                                  uint32_t tcm_cmpt_addr,
                                  uint32_t cnn_rslt_addr,
                                  uint32_t max_val_addr,
                                  uint16_t req_rslt_size);

extern float get_cnn_one_wrap_max(void);

//and by yjd
void npu_batch_normal_quant(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode);
#endif