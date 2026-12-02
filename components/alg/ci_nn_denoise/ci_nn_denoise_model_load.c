#include "ci_nn_denoise_model_load.h"
#include "dnn_model_load.h"
#include "ci_assert.h"

#define DPRCN_MAX_PARA_FRAM         1
#define DPRCN_MODEL_PARAM_PRINT     0

#pragma GCC optimize("O3")

Dpcrn80kModelTyedef g_dpcrn_calc_enc2;
DpcrnMemParamTypedef g_mem_param;

// uint8_t sigru_temp_buffer[3328];
static void flash_manage_read(uint32_t dst_addr,uint32_t src_addr,uint32_t size)
{
    post_read_flash(dst_addr, src_addr, size);
}

void *cinn_malloc_in_npu_tcm(size_t xWantedSize)
{
  //  mprintf("--npu_cmpt_in_buffer_size = %d\r\n", xWantedSize);
    return tcm_buffer_alloc(xWantedSize);
}


/**
 * @brief 获取NN模块参数函数
 * 
 * @return Dpcrn80kModelTyedef * 返回dpcrn模块参数
 */
Dpcrn80kModelTyedef *get_dpcrn80k_module_param(void)
{
    return &g_dpcrn_calc_enc2;
}

/**
 * @brief 获取NN模块参数函数
 *
 * @return DpcrnMemParamTypedef * 返回dnn模块参数
 */
DpcrnMemParamTypedef *get_dpcrn_mem_param(void)
{
    return &g_mem_param;
}


_XIF_ bool enc2_read_flash_init_model_head(uint32_t flash_addr)
{
    ENC2ModelHeadTypedef model_info;
    uint32_t model_size_tmp = 0;
    uint32_t model_flash_addr = 0;
    uint32_t xdqt_size = 0;
    uint32_t wdqt_size = sizeof(float);
    uint32_t min_mac_len = 0;
    uint32_t seg_size_tmp = 0;
    uint32_t bias_size = 0;
    uint32_t relu_size = 0;
    uint32_t read_flash_size = 0;
    g_mem_param.max_para_fram = 1;
    uint32_t tmp_size = 0;

    memset(&model_info, 0, sizeof(ENC2ModelHeadTypedef));
    memset(&g_dpcrn_calc_enc2, 0, sizeof(Dpcrn80kModelTyedef));
    memset(&g_mem_param, 0, sizeof(DpcrnMemParamTypedef));
    
    flash_manage_read(&model_info, flash_addr, sizeof(ENC2ModelHeadTypedef));
    //分配卷积/转置卷积计算结构体空间
    uint32_t cnn_layer_max = model_info.head_info.cnn_layer[0];
    uint32_t decnn_layer_max = model_info.head_info.cnn_layer[1];
    g_dpcrn_calc_enc2.conv_layer = (uint32_t)ci_algbuf_malloc(cnn_layer_max * sizeof(DpcrnCnnCalcParamTypedef));
    g_dpcrn_calc_enc2.deconv_layer = (uint32_t)ci_algbuf_malloc(decnn_layer_max * sizeof(DpcrnDcnnCalcParamTypedef));
    memset(g_dpcrn_calc_enc2.conv_layer, 0, cnn_layer_max * sizeof(DpcrnCnnCalcParamTypedef));
    memset(g_dpcrn_calc_enc2.deconv_layer, 0, decnn_layer_max * sizeof(DpcrnDcnnCalcParamTypedef));
    model_flash_addr = flash_addr + model_info.head_info.model_weight_offset;


    //gru layernormal1 计算参数初始化
    g_dpcrn_calc_enc2.layer_norm_1.in_dqt_mode = true;
    g_dpcrn_calc_enc2.layer_norm_1.out_dqt_mode = true;
    g_dpcrn_calc_enc2.layer_norm_1.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.layer_norm_1.in_dim = model_info.layer_norm_14.in_dim;
    g_dpcrn_calc_enc2.layer_norm_1.in_height = model_info.layer_norm_14.in_height;
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth = model_info.layer_norm_14.w_bitwidth;
    xdqt_size = sizeof(float);
    g_dpcrn_calc_enc2.layer_norm_1.data_frame_size = (g_dpcrn_calc_enc2.layer_norm_1.in_dim * g_dpcrn_calc_enc2.layer_norm_1.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.layer_norm_1.in_height;
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.dnn_layer_weight_size = (g_dpcrn_calc_enc2.layer_norm_1.in_dim * g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth + wdqt_size) * 2;
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    //从flash读出权重
    g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.gamma = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.layer_norm_1.in_dim * g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth);
    g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.gamma_dqt = (uint32_t)ci_algbuf_malloc(sizeof(float));
    g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.beta = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.layer_norm_1.in_dim * g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth);
    g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.beta_dqt = (uint32_t)ci_algbuf_malloc(sizeof(float));
    read_flash_size = g_dpcrn_calc_enc2.layer_norm_1.in_dim * g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth;
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.gamma,  \
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr, read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.gamma_dqt,  \
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size, sizeof(float));
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.beta,  \
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size+sizeof(float), read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_1.layer_norm_weight.beta_dqt,  \
    g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size*2+sizeof(float),  sizeof(float));
    model_flash_addr += g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.dnn_layer_weight_size;

    // 统计内存
    tmp_size =  g_dpcrn_calc_enc2.layer_norm_1.in_dim * sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.layer_norm_1.data_frame_size;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //layer_norm_2 计算参数初始化
    g_dpcrn_calc_enc2.layer_norm_2.in_dqt_mode = true;
    g_dpcrn_calc_enc2.layer_norm_2.out_dqt_mode = true;
    g_dpcrn_calc_enc2.layer_norm_2.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.layer_norm_2.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.layer_norm_2.in_dim = model_info.layer_norm_17.in_dim;
    g_dpcrn_calc_enc2.layer_norm_2.in_height = model_info.layer_norm_17.in_height;
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth = model_info.layer_norm_17.w_bitwidth;
    xdqt_size = sizeof(float);
    g_dpcrn_calc_enc2.layer_norm_2.data_frame_size = (g_dpcrn_calc_enc2.layer_norm_2.in_dim * g_dpcrn_calc_enc2.layer_norm_2.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.layer_norm_2.in_height;
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.dnn_layer_weight_size = (g_dpcrn_calc_enc2.layer_norm_2.in_dim * g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth + wdqt_size) * 2;
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    //从flash读出权重
    g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.gamma = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.layer_norm_2.in_dim * g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth);
    g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.gamma_dqt = (uint32_t)ci_algbuf_malloc(sizeof(float));
    g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.beta = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.layer_norm_2.in_dim * g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth);
    g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.beta_dqt = (uint32_t)ci_algbuf_malloc(sizeof(float));
    read_flash_size = g_dpcrn_calc_enc2.layer_norm_2.in_dim * g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth;
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.gamma,  \
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr, read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.gamma_dqt,  \
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size, sizeof(float));
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.beta,  \
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size + sizeof(float), read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.layer_norm_2.layer_norm_weight.beta_dqt,  \
    g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size*2 + sizeof(float),  sizeof(float));
    model_flash_addr += g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size =   g_dpcrn_calc_enc2.layer_norm_2.in_dim * sizeof(float);;
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.layer_norm_2.data_frame_size;
    g_mem_param.rstl_2_tcm_size = (tmp_size<g_mem_param.rstl_2_tcm_size)?g_mem_param.rstl_2_tcm_size:tmp_size;

    //prelu1
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.in_dim = model_info.prelu_layer_3.in_dim;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.in_height = model_info.prelu_layer_3.in_height;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_3.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.in_dim * g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;
   

   //prelu2
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.in_dim = model_info.prelu_layer_5.in_dim;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.in_height = model_info.prelu_layer_5.in_height;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_5.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.in_dim * g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu3
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.in_dim = model_info.prelu_layer_7.in_dim;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.in_height = model_info.prelu_layer_7.in_height;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_7.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.in_dim * g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu4
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.in_dim = model_info.prelu_layer_9.in_dim;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.in_height = model_info.prelu_layer_9.in_height;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_9.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.in_dim * g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu5
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.in_dim = model_info.prelu_layer_11.in_dim;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.in_height = model_info.prelu_layer_11.in_height;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_11.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.in_dim * g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu6
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.in_dim = model_info.prelu_layer_19.in_dim;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.in_height = model_info.prelu_layer_19.in_height;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_19.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.in_dim * g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu7
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.in_dim = model_info.prelu_layer_21.in_dim;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.in_height = model_info.prelu_layer_21.in_height;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_21.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.in_dim * g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu8
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.in_dim = model_info.prelu_layer_23.in_dim;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.in_height = model_info.prelu_layer_23.in_height;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_23.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.in_dim * g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //prelu9
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.in_dim = model_info.prelu_layer_25.in_dim;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.in_height = model_info.prelu_layer_25.in_height;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth = model_info.prelu_layer_25.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.in_dim * g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    flash_manage_read(g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_cur_sram_addr, g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr, g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size;

    //batchrnorm 计算参数初始化
    g_dpcrn_calc_enc2.batch_norm_1.in_dqt_mode = false;
    g_dpcrn_calc_enc2.batch_norm_1.out_dqt_mode = false;
    g_dpcrn_calc_enc2.batch_norm_1.in_data_bitwidth = DNN_DATA_BITWIDTH_32BIT;
    g_dpcrn_calc_enc2.batch_norm_1.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.batch_norm_1.in_dim = model_info.batch_norm_1.in_dim;
    g_dpcrn_calc_enc2.batch_norm_1.in_height = model_info.batch_norm_1.in_height;
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.w_bitwidth = model_info.batch_norm_1.w_bitwidth;
    g_dpcrn_calc_enc2.batch_norm_1.data_frame_size = (g_dpcrn_calc_enc2.batch_norm_1.in_dim * g_dpcrn_calc_enc2.batch_norm_1.in_data_bitwidth) * g_dpcrn_calc_enc2.batch_norm_1.in_height;
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size = (g_dpcrn_calc_enc2.batch_norm_1.in_dim  * g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.w_bitwidth) * g_dpcrn_calc_enc2.batch_norm_1.in_height;
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    //从flash读出权重
    g_dpcrn_calc_enc2.batch_norm_1.layer_norm_weight.gamma = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size);
    g_dpcrn_calc_enc2.batch_norm_1.layer_norm_weight.beta = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size);
    read_flash_size = g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size ;
    flash_manage_read(g_dpcrn_calc_enc2.batch_norm_1.layer_norm_weight.gamma,  \
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr, read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.batch_norm_1.layer_norm_weight.beta,  \
    g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size, read_flash_size);
    model_flash_addr += g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size * 2;;

    //统计内存
    tmp_size =  g_dpcrn_calc_enc2.batch_norm_1.in_dim * g_dpcrn_calc_enc2.batch_norm_1.in_height * sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.batch_norm_1.in_dim * g_dpcrn_calc_enc2.batch_norm_1.in_height * g_dpcrn_calc_enc2.batch_norm_1.out_data_bitwidth;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    
    //conv_layer1 参数初始化
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.w_bitwidth = model_info.cnn_layer_2.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[0].in_dqt_mode = false;
    g_dpcrn_calc_enc2.conv_layer[0].out_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[0].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[0].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[0].in_channel = model_info.cnn_layer_2.in_channel;
    g_dpcrn_calc_enc2.conv_layer[0].out_channel = model_info.cnn_layer_2.out_channel;
    g_dpcrn_calc_enc2.conv_layer[0].in_height = model_info.cnn_layer_2.in_height;
    g_dpcrn_calc_enc2.conv_layer[0].out_height = model_info.cnn_layer_2.out_height;
    g_dpcrn_calc_enc2.conv_layer[0].stride_height = model_info.cnn_layer_2.stride_height;
    g_dpcrn_calc_enc2.conv_layer[0].kernel_height = model_info.cnn_layer_2.kernel_height;
    g_dpcrn_calc_enc2.conv_layer[0].kernel_frame = model_info.cnn_layer_2.kernel_frame;
    g_dpcrn_calc_enc2.conv_layer[0].pad_head = model_info.cnn_layer_2.pad_head;
    g_dpcrn_calc_enc2.conv_layer[0].pad_tail = model_info.cnn_layer_2.pad_tail;
    g_dpcrn_calc_enc2.conv_layer[0].in_seg_dim = model_info.cnn_layer_2.in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[0].out_seg_dim = model_info.cnn_layer_2.out_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[0].in_seg_num = 1;
    if (g_dpcrn_calc_enc2.conv_layer[0].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.conv_layer[0].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.conv_layer[0].kernel_height * g_dpcrn_calc_enc2.conv_layer[0].in_channel;
    g_dpcrn_calc_enc2.conv_layer[0].bias_en = true;
    g_dpcrn_calc_enc2.conv_layer[0].relu_en = model_info.cnn_layer_2.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[0].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[0].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.conv_layer[0].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[0].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.conv_layer[0].in_vector_dsize = g_dpcrn_calc_enc2.conv_layer[0].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[0].in_seg_num;
    g_dpcrn_calc_enc2.conv_layer[0].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.conv_layer[0].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.conv_layer[0].data_frame_size =g_dpcrn_calc_enc2.conv_layer[0].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[0].in_height ;
    g_dpcrn_calc_enc2.conv_layer[0].res_layer = true;
    g_dpcrn_calc_enc2.conv_layer[0].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.conv_layer[0].out_data_save_type = DATA_IN_SRAM;
    //模型参数初始化
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[0].out_channel * g_dpcrn_calc_enc2.conv_layer[0].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    g_mem_param.in_vect_tcm_size = (g_dpcrn_calc_enc2.conv_layer[0].in_vector_dsize < g_mem_param.in_vect_tcm_size)? \
    g_mem_param.in_vect_tcm_size: g_dpcrn_calc_enc2.conv_layer[0].in_vector_dsize;
    g_mem_param.out_vect_tcm_size = (g_dpcrn_calc_enc2.conv_layer[0].out_channel*sizeof(float)<g_mem_param.out_vect_tcm_size )?\
    g_mem_param.out_vect_tcm_size :g_dpcrn_calc_enc2.conv_layer[0].out_channel*sizeof(float);

    g_mem_param.quant_sram_size = (g_dpcrn_calc_enc2.conv_layer[0].out_channel * sizeof(float)<g_mem_param.quant_sram_size)?\
    g_mem_param.quant_sram_size:g_dpcrn_calc_enc2.conv_layer[0].out_channel * sizeof(float);
    tmp_size = g_dpcrn_calc_enc2.conv_layer[0].out_height * ((g_dpcrn_calc_enc2.conv_layer[0].out_channel<min_mac_len ?min_mac_len:g_dpcrn_calc_enc2.conv_layer[0].out_channel) * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size ); 
    g_mem_param.res1_sram_size = (tmp_size<g_mem_param.res1_sram_size )?g_mem_param.res1_sram_size:tmp_size;

    //conv_layer2 参数初始化
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.w_bitwidth = model_info.cnn_layer_4.w_bitwidth;
    g_dpcrn_calc_enc2.conv_layer[1].in_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[1].out_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[1].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[1].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[1].in_channel = model_info.cnn_layer_4.in_channel;
    g_dpcrn_calc_enc2.conv_layer[1].out_channel = model_info.cnn_layer_4.out_channel;
    g_dpcrn_calc_enc2.conv_layer[1].in_height = model_info.cnn_layer_4.in_height;
    g_dpcrn_calc_enc2.conv_layer[1].out_height = model_info.cnn_layer_4.out_height;
    g_dpcrn_calc_enc2.conv_layer[1].stride_height = model_info.cnn_layer_4.stride_height;
    g_dpcrn_calc_enc2.conv_layer[1].kernel_height = model_info.cnn_layer_4.kernel_height;
    g_dpcrn_calc_enc2.conv_layer[1].kernel_frame = model_info.cnn_layer_4.kernel_frame;
    g_dpcrn_calc_enc2.conv_layer[1].pad_head = model_info.cnn_layer_4.pad_head;
    g_dpcrn_calc_enc2.conv_layer[1].pad_tail = model_info.cnn_layer_4.pad_tail;
    g_dpcrn_calc_enc2.conv_layer[1].in_seg_dim = model_info.cnn_layer_4.in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[1].out_seg_dim = model_info.cnn_layer_4.out_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[1].in_seg_num = g_dpcrn_calc_enc2.conv_layer[1].kernel_height;
    if (g_dpcrn_calc_enc2.conv_layer[1].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.conv_layer[1].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.conv_layer[1].in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[1].bias_en = true;
    g_dpcrn_calc_enc2.conv_layer[1].relu_en = model_info.cnn_layer_4.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[1].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[1].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.conv_layer[1].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[1].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.conv_layer[1].in_vector_dsize = g_dpcrn_calc_enc2.conv_layer[1].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[1].in_seg_num;
    g_dpcrn_calc_enc2.conv_layer[1].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.conv_layer[1].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.conv_layer[1].data_frame_size = g_dpcrn_calc_enc2.conv_layer[1].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[1].in_height;
    g_dpcrn_calc_enc2.conv_layer[1].res_layer = true;
    g_dpcrn_calc_enc2.conv_layer[1].in_data_save_type = DATA_IN_SRAM;
    g_dpcrn_calc_enc2.conv_layer[1].out_data_save_type = DATA_IN_SRAM;
    //模型参数初始化
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.conv_layer[1].out_channel * g_dpcrn_calc_enc2.conv_layer[1].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size;
    
    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.conv_layer[1].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size< g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[1].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size< g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[1].out_channel * sizeof(float);
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    g_mem_param.res2_sram_size = g_dpcrn_calc_enc2.conv_layer[1].out_height * (g_dpcrn_calc_enc2.conv_layer[1].out_channel * g_dpcrn_calc_enc2.conv_layer[1].out_data_bitwidth + xdqt_size ); 

    tmp_size = (g_dpcrn_calc_enc2.conv_layer[1].in_height + g_dpcrn_calc_enc2.conv_layer[1].pad_head + g_dpcrn_calc_enc2.conv_layer[1].pad_tail) \
    * g_dpcrn_calc_enc2.conv_layer[1].seg_frame_size;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;
    //cnn3
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.w_bitwidth = model_info.cnn_layer_6.w_bitwidth;
    //计算参数初始化
    g_dpcrn_calc_enc2.conv_layer[2].in_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[2].out_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[2].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[2].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[2].in_channel = model_info.cnn_layer_6.in_channel;
    g_dpcrn_calc_enc2.conv_layer[2].out_channel = model_info.cnn_layer_6.out_channel;
    g_dpcrn_calc_enc2.conv_layer[2].in_height = model_info.cnn_layer_6.in_height;
    g_dpcrn_calc_enc2.conv_layer[2].out_height = model_info.cnn_layer_6.out_height;
    g_dpcrn_calc_enc2.conv_layer[2].stride_height = model_info.cnn_layer_6.stride_height;
    g_dpcrn_calc_enc2.conv_layer[2].kernel_height = model_info.cnn_layer_6.kernel_height;
    g_dpcrn_calc_enc2.conv_layer[2].kernel_frame = model_info.cnn_layer_6.kernel_frame;
    g_dpcrn_calc_enc2.conv_layer[2].pad_head = model_info.cnn_layer_6.pad_head;
    g_dpcrn_calc_enc2.conv_layer[2].pad_tail = model_info.cnn_layer_6.pad_tail;
    g_dpcrn_calc_enc2.conv_layer[2].in_seg_dim = model_info.cnn_layer_6.in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[2].out_seg_dim = model_info.cnn_layer_6.out_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[2].in_seg_num = g_dpcrn_calc_enc2.conv_layer[2].kernel_height;

    if (g_dpcrn_calc_enc2.conv_layer[2].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.conv_layer[2].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }

    seg_size_tmp = g_dpcrn_calc_enc2.conv_layer[2].in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[2].bias_en = true;
    g_dpcrn_calc_enc2.conv_layer[2].relu_en = model_info.cnn_layer_6.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[2].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[2].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.conv_layer[2].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[2].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.conv_layer[2].in_vector_dsize = g_dpcrn_calc_enc2.conv_layer[2].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[2].in_seg_num;
    g_dpcrn_calc_enc2.conv_layer[2].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.conv_layer[2].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.conv_layer[2].data_frame_size = g_dpcrn_calc_enc2.conv_layer[2].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[2].in_height;
    g_dpcrn_calc_enc2.conv_layer[2].res_layer = true;
    g_dpcrn_calc_enc2.conv_layer[2].in_data_save_type = DATA_IN_SRAM;
    g_dpcrn_calc_enc2.conv_layer[2].out_data_save_type = DATA_IN_SRAM;
    //模型参数初始化
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.conv_layer[2].out_channel * g_dpcrn_calc_enc2.conv_layer[2].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size;
    

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.conv_layer[2].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size)?g_mem_param.in_vect_tcm_size: tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[2].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[2].out_channel * sizeof(float);
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;

    tmp_size = g_dpcrn_calc_enc2.conv_layer[2].out_height * (g_dpcrn_calc_enc2.conv_layer[2].out_channel * g_dpcrn_calc_enc2.conv_layer[2].out_data_bitwidth + xdqt_size ); 
    g_mem_param.res3_sram_size = (tmp_size<g_mem_param.res3_sram_size)?g_mem_param.res3_sram_size:tmp_size; 

    tmp_size = (g_dpcrn_calc_enc2.conv_layer[2].in_height + g_dpcrn_calc_enc2.conv_layer[2].pad_head + g_dpcrn_calc_enc2.conv_layer[2].pad_tail) \
    * g_dpcrn_calc_enc2.conv_layer[2].seg_frame_size;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //cnn4
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.w_bitwidth = model_info.cnn_layer_8.w_bitwidth;
    //计算参数初始化
    g_dpcrn_calc_enc2.conv_layer[3].in_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[3].out_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[3].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[3].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[3].in_channel = model_info.cnn_layer_8.in_channel;
    g_dpcrn_calc_enc2.conv_layer[3].out_channel = model_info.cnn_layer_8.out_channel;
    g_dpcrn_calc_enc2.conv_layer[3].in_height = model_info.cnn_layer_8.in_height;
    g_dpcrn_calc_enc2.conv_layer[3].out_height = model_info.cnn_layer_8.out_height;
    g_dpcrn_calc_enc2.conv_layer[3].stride_height = model_info.cnn_layer_8.stride_height;
    g_dpcrn_calc_enc2.conv_layer[3].kernel_height = model_info.cnn_layer_8.kernel_height;
    g_dpcrn_calc_enc2.conv_layer[3].kernel_frame = model_info.cnn_layer_8.kernel_frame;
    g_dpcrn_calc_enc2.conv_layer[3].pad_head = model_info.cnn_layer_8.pad_head;
    g_dpcrn_calc_enc2.conv_layer[3].pad_tail = model_info.cnn_layer_8.pad_tail;
    g_dpcrn_calc_enc2.conv_layer[3].in_seg_dim = model_info.cnn_layer_8.in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[3].out_seg_dim = model_info.cnn_layer_8.out_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[3].in_seg_num = g_dpcrn_calc_enc2.conv_layer[3].kernel_height;

    if (g_dpcrn_calc_enc2.conv_layer[3].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.conv_layer[3].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }

    seg_size_tmp = g_dpcrn_calc_enc2.conv_layer[3].in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[3].bias_en = true;
    g_dpcrn_calc_enc2.conv_layer[3].relu_en = model_info.cnn_layer_8.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[3].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[3].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.conv_layer[3].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[3].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.conv_layer[3].in_vector_dsize = g_dpcrn_calc_enc2.conv_layer[3].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[3].in_seg_num;
    g_dpcrn_calc_enc2.conv_layer[3].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.conv_layer[3].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.conv_layer[3].data_frame_size = g_dpcrn_calc_enc2.conv_layer[3].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[3].in_height;
    g_dpcrn_calc_enc2.conv_layer[3].res_layer = true;
    g_dpcrn_calc_enc2.conv_layer[3].in_data_save_type = DATA_IN_SRAM;
    g_dpcrn_calc_enc2.conv_layer[3].out_data_save_type = DATA_IN_SRAM;
    //模型参数初始化
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.conv_layer[3].out_channel * g_dpcrn_calc_enc2.conv_layer[3].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size;
    

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.conv_layer[3].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size)?g_mem_param.in_vect_tcm_size: tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[3].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[3].out_channel * sizeof(float);
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;

    tmp_size = g_dpcrn_calc_enc2.conv_layer[3].out_height * (g_dpcrn_calc_enc2.conv_layer[3].out_channel * g_dpcrn_calc_enc2.conv_layer[3].out_data_bitwidth + xdqt_size ); 
    g_mem_param.res4_sram_size = (tmp_size<g_mem_param.res4_sram_size)?g_mem_param.res4_sram_size:tmp_size; 

    tmp_size = (g_dpcrn_calc_enc2.conv_layer[3].in_height + g_dpcrn_calc_enc2.conv_layer[3].pad_head + g_dpcrn_calc_enc2.conv_layer[3].pad_tail) \
    * g_dpcrn_calc_enc2.conv_layer[3].seg_frame_size;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //cnn5
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.w_bitwidth = model_info.cnn_layer_10.w_bitwidth;
    //计算参数初始化
    g_dpcrn_calc_enc2.conv_layer[4].in_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[4].out_dqt_mode = true;
    g_dpcrn_calc_enc2.conv_layer[4].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[4].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.conv_layer[4].in_channel = model_info.cnn_layer_10.in_channel;
    g_dpcrn_calc_enc2.conv_layer[4].out_channel = model_info.cnn_layer_10.out_channel;
    g_dpcrn_calc_enc2.conv_layer[4].in_height = model_info.cnn_layer_10.in_height;
    g_dpcrn_calc_enc2.conv_layer[4].out_height = model_info.cnn_layer_10.out_height;
    g_dpcrn_calc_enc2.conv_layer[4].stride_height = model_info.cnn_layer_10.stride_height;
    g_dpcrn_calc_enc2.conv_layer[4].kernel_height = model_info.cnn_layer_10.kernel_height;
    g_dpcrn_calc_enc2.conv_layer[4].kernel_frame = model_info.cnn_layer_10.kernel_frame;
    g_dpcrn_calc_enc2.conv_layer[4].pad_head = model_info.cnn_layer_10.pad_head;
    g_dpcrn_calc_enc2.conv_layer[4].pad_tail = model_info.cnn_layer_10.pad_tail;
    g_dpcrn_calc_enc2.conv_layer[4].in_seg_dim = model_info.cnn_layer_10.in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[4].out_seg_dim = model_info.cnn_layer_10.out_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[4].in_seg_num = g_dpcrn_calc_enc2.conv_layer[4].kernel_height;

    if (g_dpcrn_calc_enc2.conv_layer[4].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.conv_layer[4].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }

    seg_size_tmp = g_dpcrn_calc_enc2.conv_layer[4].in_seg_dim;
    g_dpcrn_calc_enc2.conv_layer[4].bias_en = true;
    g_dpcrn_calc_enc2.conv_layer[4].relu_en = model_info.cnn_layer_10.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[4].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.conv_layer[4].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.conv_layer[4].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[4].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.conv_layer[4].in_vector_dsize = g_dpcrn_calc_enc2.conv_layer[4].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[4].in_seg_num;
    g_dpcrn_calc_enc2.conv_layer[4].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.conv_layer[4].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.conv_layer[4].data_frame_size = g_dpcrn_calc_enc2.conv_layer[4].seg_frame_size * g_dpcrn_calc_enc2.conv_layer[4].in_height;
    g_dpcrn_calc_enc2.conv_layer[4].res_layer = true;
    g_dpcrn_calc_enc2.conv_layer[4].in_data_save_type = DATA_IN_SRAM;
    g_dpcrn_calc_enc2.conv_layer[4].out_data_save_type = DATA_IN_SRAM;
    //模型参数初始化
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.conv_layer[4].out_channel * g_dpcrn_calc_enc2.conv_layer[4].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size;
    

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.conv_layer[4].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size)?g_mem_param.in_vect_tcm_size: tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[4].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.conv_layer[4].out_channel * sizeof(float);
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;

    tmp_size = g_dpcrn_calc_enc2.conv_layer[4].out_height * (g_dpcrn_calc_enc2.conv_layer[4].out_channel * g_dpcrn_calc_enc2.conv_layer[4].out_data_bitwidth + xdqt_size ); 
    g_mem_param.res5_sram_size = (tmp_size<g_mem_param.res5_sram_size)?g_mem_param.res5_sram_size:tmp_size; 

    tmp_size = (g_dpcrn_calc_enc2.conv_layer[4].in_height + g_dpcrn_calc_enc2.conv_layer[4].pad_head + g_dpcrn_calc_enc2.conv_layer[4].pad_tail) \
    * g_dpcrn_calc_enc2.conv_layer[4].seg_frame_size;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //bigru 参数初始化
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.w_bitwidth = model_info.bigru_layer_12.w_bitwidth;
    g_dpcrn_calc_enc2.bigru.in_dqt_mode = true;
    g_dpcrn_calc_enc2.bigru.out_dqt_mode = true;
    g_dpcrn_calc_enc2.bigru.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.bigru.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.bigru.in_dim = model_info.bigru_layer_12.fz_in_dim;
    g_dpcrn_calc_enc2.bigru.hid_dim = model_info.bigru_layer_12.fz_lstm_dim;
    g_dpcrn_calc_enc2.bigru.in_seg_dim = g_dpcrn_calc_enc2.bigru.in_dim + g_dpcrn_calc_enc2.bigru.hid_dim;
    g_dpcrn_calc_enc2.bigru.in_seg_num = 1;
    g_dpcrn_calc_enc2.bigru.bias_en = true;
    g_dpcrn_calc_enc2.bigru.relu_en = model_info.bigru_layer_12.is_relu;
    if (g_dpcrn_calc_enc2.bigru.in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.bigru.in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        xdqt_size = 2 * sizeof(float);
    }
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.bigru.bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.bigru.relu_en ? 1 : 0);

    g_dpcrn_calc_enc2.bigru.seg_frame_size = g_dpcrn_calc_enc2.bigru.in_seg_dim * g_dpcrn_calc_enc2.bigru.in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.bigru.gru_gate_num = 3;

    g_dpcrn_calc_enc2.bigru.in_resdata_num = 0;
    g_dpcrn_calc_enc2.bigru.addr_cur_inresdata_ptr = NULL;
    g_dpcrn_calc_enc2.bigru.in_vector_dsize = g_dpcrn_calc_enc2.bigru.seg_frame_size * g_dpcrn_calc_enc2.bigru.in_seg_num;
    g_dpcrn_calc_enc2.bigru.in_vector_wsize = (g_dpcrn_calc_enc2.bigru.in_seg_dim * g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.bigru.in_seg_num + bias_size + relu_size;

    g_dpcrn_calc_enc2.bigru.data_frame_size = (g_dpcrn_calc_enc2.bigru.in_dim * g_dpcrn_calc_enc2.bigru.in_data_bitwidth + xdqt_size) * model_info.bigru_layer_12.in_height;
    g_dpcrn_calc_enc2.bigru.fz_in_dim = model_info.bigru_layer_12.fz_in_dim;
    g_dpcrn_calc_enc2.bigru.fz_lstm_dim = model_info.bigru_layer_12.fz_lstm_dim;
    g_dpcrn_calc_enc2.bigru.fz_out_dim = model_info.bigru_layer_12.fz_out_dim;
    g_dpcrn_calc_enc2.bigru.fr_in_dim = model_info.bigru_layer_12.fr_in_dim;
    g_dpcrn_calc_enc2.bigru.fr_lstm_dim = model_info.bigru_layer_12.fr_lstm_dim;
    g_dpcrn_calc_enc2.bigru.fr_out_dim = model_info.bigru_layer_12.fr_out_dim;
    g_dpcrn_calc_enc2.bigru.fh_in_dim = model_info.bigru_layer_12.fh_in_dim;
    g_dpcrn_calc_enc2.bigru.fh_lstm_dim = model_info.bigru_layer_12.fh_lstm_dim;
    g_dpcrn_calc_enc2.bigru.fh_out_dim = model_info.bigru_layer_12.fh_out_dim;
    g_dpcrn_calc_enc2.bigru.bz_in_dim = model_info.bigru_layer_12.bz_in_dim;
    g_dpcrn_calc_enc2.bigru.bz_lstm_dim = model_info.bigru_layer_12.bz_lstm_dim;
    g_dpcrn_calc_enc2.bigru.bz_out_dim = model_info.bigru_layer_12.bz_out_dim;
    g_dpcrn_calc_enc2.bigru.br_in_dim = model_info.bigru_layer_12.br_in_dim;
    g_dpcrn_calc_enc2.bigru.br_lstm_dim = model_info.bigru_layer_12.br_lstm_dim;
    g_dpcrn_calc_enc2.bigru.br_out_dim = model_info.bigru_layer_12.br_out_dim;
    g_dpcrn_calc_enc2.bigru.bh_in_dim = model_info.bigru_layer_12.bh_in_dim;
    g_dpcrn_calc_enc2.bigru.bh_lstm_dim = model_info.bigru_layer_12.bh_lstm_dim;
    g_dpcrn_calc_enc2.bigru.bh_out_dim = model_info.bigru_layer_12.bh_out_dim;
    g_dpcrn_calc_enc2.bigru.in_height = model_info.bigru_layer_12.in_height;
    g_dpcrn_calc_enc2.bigru.res_layer = true;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.bigru.in_vector_wsize * g_dpcrn_calc_enc2.bigru.fz_out_dim * g_dpcrn_calc_enc2.bigru.gru_gate_num*2;
    model_flash_addr += g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_layer_weight_size;
    

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.bigru.in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size)?g_mem_param.in_vect_tcm_size:tmp_size;
    // tmp_size = g_dpcrn_calc_enc2.bigru.fz_out_dim * sizeof(float)*(g_dpcrn_calc_enc2.bigru.in_height+1);
    tmp_size = g_dpcrn_calc_enc2.bigru.fz_out_dim * sizeof(float)*2;
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.bigru.in_dim * sizeof(float)*2;
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;

    tmp_size = g_dpcrn_calc_enc2.bigru.in_height*(g_dpcrn_calc_enc2.bigru.in_dim * g_dpcrn_calc_enc2.bigru.out_data_bitwidth +xdqt_size); 
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //dense1
    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.w_bitwidth = model_info.dense_layer_13.w_bitwidth;
    g_dpcrn_calc_enc2.dense_1.in_dqt_mode = true;
    g_dpcrn_calc_enc2.dense_1.out_dqt_mode = true;
    g_dpcrn_calc_enc2.dense_1.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.dense_1.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.dense_1.in_dim = model_info.dense_layer_13.in_dim;
    g_dpcrn_calc_enc2.dense_1.in_seg_dim = model_info.dense_layer_13.in_dim / model_info.dense_layer_13.in_seg_num;
    g_dpcrn_calc_enc2.dense_1.in_seg_num = model_info.dense_layer_13.in_seg_num;
    g_dpcrn_calc_enc2.dense_1.out_dim = model_info.dense_layer_13.out_dim;
    g_dpcrn_calc_enc2.dense_1.out_seg_dim = model_info.dense_layer_13.out_dim / model_info.dense_layer_13.out_seg_num;
    g_dpcrn_calc_enc2.dense_1.out_seg_num = model_info.dense_layer_13.out_seg_num;
    g_dpcrn_calc_enc2.dense_1.in_height = model_info.dense_layer_13.in_height;
    g_dpcrn_calc_enc2.dense_1.bias_en = true;
    g_dpcrn_calc_enc2.dense_1.relu_en = model_info.dense_layer_13.is_relu;

    if (g_dpcrn_calc_enc2.dense_1.in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.dense_1.in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        xdqt_size = 2 * sizeof(float);
    }
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.dense_1.bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.dense_1.relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.dense_1.in_vector_dsize = (g_dpcrn_calc_enc2.dense_1.in_seg_dim * g_dpcrn_calc_enc2.dense_1.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.dense_1.in_seg_num;
    g_dpcrn_calc_enc2.dense_1.in_vector_wsize = (g_dpcrn_calc_enc2.dense_1.in_seg_dim * g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.dense_1.in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.dense_1.seg_frame_size = g_dpcrn_calc_enc2.dense_1.in_dim * g_dpcrn_calc_enc2.dense_1.in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.dense_1.data_frame_size = (g_dpcrn_calc_enc2.dense_1.in_dim * g_dpcrn_calc_enc2.dense_1.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.dense_1.in_height;

    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.dense_1.in_vector_wsize * g_dpcrn_calc_enc2.dense_1.out_dim;
    model_flash_addr += g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.dense_1.in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_1.out_dim* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_1.out_dim* sizeof(float);
    g_mem_param.quant_sram_size =(tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_1.in_height * (g_dpcrn_calc_enc2.dense_1.out_dim*g_dpcrn_calc_enc2.dense_1.out_data_bitwidth + xdqt_size);
    g_mem_param.rstl_2_tcm_size = (tmp_size<g_mem_param.rstl_2_tcm_size)?g_mem_param.rstl_2_tcm_size:tmp_size;

    //sigru 参数初始化
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.w_bitwidth = model_info.sigru_layer_15.w_bitwidth;
    g_dpcrn_calc_enc2.sigru.in_dqt_mode = true;
    g_dpcrn_calc_enc2.sigru.out_dqt_mode = true;
    g_dpcrn_calc_enc2.sigru.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.sigru.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.sigru.in_dim = model_info.sigru_layer_15.fz_in_dim;
    g_dpcrn_calc_enc2.sigru.hid_dim = model_info.sigru_layer_15.fz_lstm_dim;
    g_dpcrn_calc_enc2.sigru.in_seg_dim = g_dpcrn_calc_enc2.sigru.in_dim;
    g_dpcrn_calc_enc2.sigru.in_seg_num = 2;
    g_dpcrn_calc_enc2.sigru.bias_en = true;
    g_dpcrn_calc_enc2.sigru.relu_en = model_info.sigru_layer_15.is_relu;
    if (g_dpcrn_calc_enc2.sigru.in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.sigru.in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        xdqt_size = 2 * sizeof(float);
    }
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.sigru.bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.sigru.relu_en ? 1 : 0);

    g_dpcrn_calc_enc2.sigru.seg_frame_size = g_dpcrn_calc_enc2.sigru.in_seg_dim * g_dpcrn_calc_enc2.sigru.in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.sigru.gru_gate_num = 3;

    g_dpcrn_calc_enc2.sigru.in_resdata_num = 1;
    // g_dpcrn_calc_enc2.sigru.addr_cur_inresdata_ptr = NULL;
    g_dpcrn_calc_enc2.sigru.in_vector_dsize = g_dpcrn_calc_enc2.sigru.seg_frame_size * g_dpcrn_calc_enc2.sigru.in_seg_num;
    g_dpcrn_calc_enc2.sigru.in_vector_wsize = (g_dpcrn_calc_enc2.sigru.in_seg_dim * g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.sigru.in_seg_num + bias_size + relu_size;

    g_dpcrn_calc_enc2.sigru.data_frame_size = (g_dpcrn_calc_enc2.sigru.in_dim * g_dpcrn_calc_enc2.sigru.in_data_bitwidth + xdqt_size) * model_info.sigru_layer_15.in_height;
    g_dpcrn_calc_enc2.sigru.fz_in_dim = model_info.sigru_layer_15.fz_in_dim;
    g_dpcrn_calc_enc2.sigru.fz_lstm_dim = model_info.sigru_layer_15.fz_lstm_dim;
    g_dpcrn_calc_enc2.sigru.fz_out_dim = model_info.sigru_layer_15.fz_out_dim;
    g_dpcrn_calc_enc2.sigru.fr_in_dim = model_info.sigru_layer_15.fr_in_dim;
    g_dpcrn_calc_enc2.sigru.fr_lstm_dim = model_info.sigru_layer_15.fr_lstm_dim;
    g_dpcrn_calc_enc2.sigru.fr_out_dim = model_info.sigru_layer_15.fr_out_dim;
    g_dpcrn_calc_enc2.sigru.fh_in_dim = model_info.sigru_layer_15.fh_in_dim;
    g_dpcrn_calc_enc2.sigru.fh_lstm_dim = model_info.sigru_layer_15.fh_lstm_dim;
    g_dpcrn_calc_enc2.sigru.fh_out_dim = model_info.sigru_layer_15.fh_out_dim;
    g_dpcrn_calc_enc2.sigru.bz_in_dim = model_info.sigru_layer_15.bz_in_dim;
    g_dpcrn_calc_enc2.sigru.bz_lstm_dim = model_info.sigru_layer_15.bz_lstm_dim;
    g_dpcrn_calc_enc2.sigru.bz_out_dim = model_info.sigru_layer_15.bz_out_dim;
    g_dpcrn_calc_enc2.sigru.br_in_dim = model_info.sigru_layer_15.br_in_dim;
    g_dpcrn_calc_enc2.sigru.br_lstm_dim = model_info.sigru_layer_15.br_lstm_dim;
    g_dpcrn_calc_enc2.sigru.br_out_dim = model_info.sigru_layer_15.br_out_dim;
    g_dpcrn_calc_enc2.sigru.bh_in_dim = model_info.sigru_layer_15.bh_in_dim;
    g_dpcrn_calc_enc2.sigru.bh_lstm_dim = model_info.sigru_layer_15.bh_lstm_dim;
    g_dpcrn_calc_enc2.sigru.bh_out_dim = model_info.sigru_layer_15.bh_out_dim;
    g_dpcrn_calc_enc2.sigru.in_height = model_info.sigru_layer_15.in_height;
    g_dpcrn_calc_enc2.sigru.res_layer = true;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.sigru.in_vector_wsize * g_dpcrn_calc_enc2.sigru.fz_out_dim * g_dpcrn_calc_enc2.sigru.gru_gate_num;
    model_flash_addr += g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.sigru.in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size)?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.sigru.fz_out_dim * sizeof(float)*2;
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.sigru.fz_out_dim * sizeof(float)*2;
    g_mem_param.quant_sram_size = (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;

    tmp_size = g_dpcrn_calc_enc2.sigru.in_height*(g_dpcrn_calc_enc2.sigru.in_dim * g_dpcrn_calc_enc2.sigru.out_data_bitwidth +xdqt_size); 
    g_mem_param.rstl_2_tcm_size = (tmp_size<g_mem_param.rstl_2_tcm_size)?g_mem_param.rstl_2_tcm_size:tmp_size;

    //dense2
    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.w_bitwidth = model_info.dense_layer_16.w_bitwidth;
    g_dpcrn_calc_enc2.dense_2.in_dqt_mode = true;
    g_dpcrn_calc_enc2.dense_2.out_dqt_mode = true;
    g_dpcrn_calc_enc2.dense_2.in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.dense_2.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.dense_2.in_dim = model_info.dense_layer_16.in_dim;
    g_dpcrn_calc_enc2.dense_2.in_seg_dim = model_info.dense_layer_16.in_dim / model_info.dense_layer_16.in_seg_num;
    g_dpcrn_calc_enc2.dense_2.in_seg_num = model_info.dense_layer_16.in_seg_num;
    g_dpcrn_calc_enc2.dense_2.out_dim = model_info.dense_layer_16.out_dim;
    g_dpcrn_calc_enc2.dense_2.out_seg_dim = model_info.dense_layer_16.out_dim / model_info.dense_layer_16.out_seg_num;
    g_dpcrn_calc_enc2.dense_2.out_seg_num = model_info.dense_layer_16.out_seg_num;
    g_dpcrn_calc_enc2.dense_2.in_height = model_info.dense_layer_16.in_height;
    g_dpcrn_calc_enc2.dense_2.bias_en = true;
    g_dpcrn_calc_enc2.dense_2.relu_en = model_info.dense_layer_16.is_relu;

    if (g_dpcrn_calc_enc2.dense_2.in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.dense_2.in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        xdqt_size = 2 * sizeof(float);
    }
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.dense_2.bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.dense_2.relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.dense_2.in_vector_dsize = (g_dpcrn_calc_enc2.dense_2.in_seg_dim * g_dpcrn_calc_enc2.dense_2.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.dense_2.in_seg_num;
    g_dpcrn_calc_enc2.dense_2.in_vector_wsize = (g_dpcrn_calc_enc2.dense_2.in_seg_dim * g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.dense_2.in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.dense_2.seg_frame_size = g_dpcrn_calc_enc2.dense_2.in_seg_dim * g_dpcrn_calc_enc2.dense_2.in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.dense_2.data_frame_size = (g_dpcrn_calc_enc2.dense_2.in_dim * g_dpcrn_calc_enc2.dense_2.in_data_bitwidth + xdqt_size) * g_dpcrn_calc_enc2.dense_2.in_height;

    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_layer_weight_size = g_dpcrn_calc_enc2.dense_2.in_vector_wsize * g_dpcrn_calc_enc2.dense_2.out_dim;
    model_flash_addr += g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_layer_weight_size;

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.dense_2.in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_2.out_dim* sizeof(float)*2;
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_2.out_dim* sizeof(float);
    g_mem_param.quant_sram_size =(tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.dense_2.in_height * (g_dpcrn_calc_enc2.dense_2.out_dim*g_dpcrn_calc_enc2.dense_2.out_data_bitwidth + xdqt_size);
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    //dcnn1
    int arrange_size = 0;
    int split_num = 2;// model_info.trans_conv_layer_18.in_channel / model_info.trans_conv_layer_18.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_18.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[0].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[0].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[0].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[0].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[0].in_channel = model_info.trans_conv_layer_18.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[0].out_channel = model_info.trans_conv_layer_18.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[0].in_height = model_info.trans_conv_layer_18.in_height;
    g_dpcrn_calc_enc2.deconv_layer[0].out_height = model_info.trans_conv_layer_18.out_height;
    g_dpcrn_calc_enc2.deconv_layer[0].expand_height = model_info.trans_conv_layer_18.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[0].stride_height = model_info.trans_conv_layer_18.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[0].kernel_height = model_info.trans_conv_layer_18.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[0].kernel_frame = model_info.trans_conv_layer_18.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[0].pad_head = model_info.trans_conv_layer_18.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[0].pad_tail = model_info.trans_conv_layer_18.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[0].in_seg_dim = model_info.trans_conv_layer_18.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[0].out_seg_dim = model_info.trans_conv_layer_18.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[0].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[0].kernel_height * split_num;
    g_dpcrn_calc_enc2.deconv_layer[0].quant_en = true;
    if (g_dpcrn_calc_enc2.deconv_layer[0].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[0].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[0].in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[0].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[0].relu_en = model_info.trans_conv_layer_18.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[0].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[0].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[0].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[0].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[0].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[0].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[0].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[0].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[0].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[0].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[0].seg_frame_size * split_num * g_dpcrn_calc_enc2.deconv_layer[0].in_height;
    g_dpcrn_calc_enc2.deconv_layer[0].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[0].out_data_res_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[0].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[0].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[0].out_channel * g_dpcrn_calc_enc2.deconv_layer[0].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size;
    
    // 统计内存
    tmp_size =  g_dpcrn_calc_enc2.deconv_layer[0].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.deconv_layer[0].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    arrange_size =  ((g_dpcrn_calc_enc2.deconv_layer[0].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[0].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[0].seg_frame_size * split_num;
    // g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.deconv_layer[0].out_height * (g_dpcrn_calc_enc2.deconv_layer[0].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_sram_size = (tmp_size<g_mem_param.rstl_2_sram_size)?g_mem_param.rstl_2_sram_size:tmp_size;
    
    //dcnn2
    split_num = 2;// model_info.trans_conv_layer_20.in_channel / model_info.trans_conv_layer_20.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_20.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[1].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[1].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[1].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[1].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[1].in_channel = model_info.trans_conv_layer_20.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[1].out_channel = model_info.trans_conv_layer_20.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[1].in_height = model_info.trans_conv_layer_20.in_height;
    g_dpcrn_calc_enc2.deconv_layer[1].out_height = model_info.trans_conv_layer_20.out_height;
    g_dpcrn_calc_enc2.deconv_layer[1].expand_height = model_info.trans_conv_layer_20.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[1].stride_height = model_info.trans_conv_layer_20.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[1].kernel_height = model_info.trans_conv_layer_20.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[1].kernel_frame = model_info.trans_conv_layer_20.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[1].pad_head = model_info.trans_conv_layer_20.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[1].pad_tail = model_info.trans_conv_layer_20.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[1].in_seg_dim = model_info.trans_conv_layer_20.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[1].out_seg_dim = model_info.trans_conv_layer_20.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[1].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[1].kernel_height*split_num;
    g_dpcrn_calc_enc2.deconv_layer[1].quant_en = true;
    if (g_dpcrn_calc_enc2.deconv_layer[1].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[1].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[1].in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[1].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[1].relu_en = model_info.trans_conv_layer_20.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[1].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[1].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[1].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[1].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[1].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[1].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[1].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[1].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[1].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[1].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[1].seg_frame_size * split_num * g_dpcrn_calc_enc2.deconv_layer[1].in_height;
    g_dpcrn_calc_enc2.deconv_layer[1].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[1].out_data_res_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[1].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[1].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[1].out_channel * g_dpcrn_calc_enc2.deconv_layer[1].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size;
    

    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[1].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[1].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[1].out_channel* sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    tmp_size = ((g_dpcrn_calc_enc2.deconv_layer[1].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[1].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[1].seg_frame_size * split_num;
    arrange_size = (tmp_size<arrange_size)?arrange_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[1].out_height * (g_dpcrn_calc_enc2.deconv_layer[1].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_sram_size = (tmp_size<g_mem_param.rstl_2_sram_size)?g_mem_param.rstl_2_sram_size:tmp_size;

    //dcnn3
    split_num =  2;//model_info.trans_conv_layer_22.in_channel / model_info.trans_conv_layer_22.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_22.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[2].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[2].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[2].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[2].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[2].in_channel = model_info.trans_conv_layer_22.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[2].out_channel = model_info.trans_conv_layer_22.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[2].in_height = model_info.trans_conv_layer_22.in_height;
    g_dpcrn_calc_enc2.deconv_layer[2].out_height = model_info.trans_conv_layer_22.out_height;
    // g_dpcrn_calc_enc2.deconv_layer[2].out_height = 64;//bin文件出错，暂时调试赋值
    g_dpcrn_calc_enc2.deconv_layer[2].expand_height = model_info.trans_conv_layer_22.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[2].stride_height = model_info.trans_conv_layer_22.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[2].kernel_height = model_info.trans_conv_layer_22.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[2].kernel_frame = model_info.trans_conv_layer_22.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[2].pad_head = model_info.trans_conv_layer_22.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[2].pad_tail = model_info.trans_conv_layer_22.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[2].in_seg_dim = model_info.trans_conv_layer_22.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[2].out_seg_dim = model_info.trans_conv_layer_22.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[2].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[2].kernel_height * split_num;
    g_dpcrn_calc_enc2.deconv_layer[2].quant_en = true;
    if (g_dpcrn_calc_enc2.deconv_layer[2].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[2].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[2].in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[2].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[2].relu_en = model_info.trans_conv_layer_22.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[2].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[2].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[2].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[2].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[2].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[2].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[2].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[2].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[2].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[2].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[2].seg_frame_size * split_num * g_dpcrn_calc_enc2.deconv_layer[2].in_height;
    g_dpcrn_calc_enc2.deconv_layer[2].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[2].out_data_res_num = 0;

    g_dpcrn_calc_enc2.deconv_layer[2].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[2].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[2].out_channel * g_dpcrn_calc_enc2.deconv_layer[2].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[2].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[2].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[2].out_channel* sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    tmp_size = ((g_dpcrn_calc_enc2.deconv_layer[2].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[2].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[2].seg_frame_size * split_num;
    arrange_size = (tmp_size<arrange_size)?arrange_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[2].out_height * (g_dpcrn_calc_enc2.deconv_layer[2].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_sram_size = (tmp_size<g_mem_param.rstl_2_sram_size)?g_mem_param.rstl_2_sram_size:tmp_size;

    //dcnn4
    split_num =  2;
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_24.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[3].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[3].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[3].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[3].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[3].in_channel = model_info.trans_conv_layer_24.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[3].out_channel = model_info.trans_conv_layer_24.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[3].in_height = model_info.trans_conv_layer_24.in_height;
    g_dpcrn_calc_enc2.deconv_layer[3].out_height = model_info.trans_conv_layer_24.out_height;
    g_dpcrn_calc_enc2.deconv_layer[3].expand_height = model_info.trans_conv_layer_24.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[3].stride_height = model_info.trans_conv_layer_24.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[3].kernel_height = model_info.trans_conv_layer_24.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[3].kernel_frame = model_info.trans_conv_layer_24.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[3].pad_head = model_info.trans_conv_layer_24.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[3].pad_tail = model_info.trans_conv_layer_24.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[3].in_seg_dim = model_info.trans_conv_layer_24.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[3].out_seg_dim = model_info.trans_conv_layer_24.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[3].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[3].kernel_height * split_num;
    g_dpcrn_calc_enc2.deconv_layer[3].quant_en = true;
    if (g_dpcrn_calc_enc2.deconv_layer[3].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[3].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[3].in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[3].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[3].relu_en = model_info.trans_conv_layer_24.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[3].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[3].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[3].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[3].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[3].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[3].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[3].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[3].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[3].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[3].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[3].seg_frame_size  * split_num * g_dpcrn_calc_enc2.deconv_layer[3].in_height;
    g_dpcrn_calc_enc2.deconv_layer[3].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[3].out_data_res_num = 0;

    g_dpcrn_calc_enc2.deconv_layer[3].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[3].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[3].out_channel * g_dpcrn_calc_enc2.deconv_layer[3].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[3].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[3].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[3].out_channel* sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    // tmp_size = ((g_dpcrn_calc_enc2.deconv_layer[3].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[3].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[3].seg_frame_size * split_num;
    tmp_size = 66 * g_dpcrn_calc_enc2.deconv_layer[3].seg_frame_size * split_num;   //第4、5、6层转置卷积分两次重排
    arrange_size = (tmp_size<arrange_size)?arrange_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[3].out_height * (g_dpcrn_calc_enc2.deconv_layer[3].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_sram_size = (tmp_size<g_mem_param.rstl_2_sram_size)?g_mem_param.rstl_2_sram_size:tmp_size;

    //dcnn5
    split_num =  2;
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_26.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[4].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[4].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[4].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[4].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[4].in_channel = model_info.trans_conv_layer_26.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[4].out_channel = model_info.trans_conv_layer_26.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[4].in_height = model_info.trans_conv_layer_26.in_height;
    g_dpcrn_calc_enc2.deconv_layer[4].out_height = model_info.trans_conv_layer_26.out_height;
    g_dpcrn_calc_enc2.deconv_layer[4].expand_height = model_info.trans_conv_layer_26.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[4].stride_height = model_info.trans_conv_layer_26.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[4].kernel_height = model_info.trans_conv_layer_26.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[4].kernel_frame = model_info.trans_conv_layer_26.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[4].pad_head = model_info.trans_conv_layer_26.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[4].pad_tail = model_info.trans_conv_layer_26.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[4].in_seg_dim = model_info.trans_conv_layer_26.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[4].out_seg_dim = model_info.trans_conv_layer_26.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[4].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[4].kernel_height * split_num;
    g_dpcrn_calc_enc2.deconv_layer[4].quant_en = false;
    if (g_dpcrn_calc_enc2.deconv_layer[4].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[4].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[4].in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[4].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[4].relu_en = model_info.trans_conv_layer_26.is_relu;
    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[4].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[4].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[4].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[4].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[4].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[4].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[4].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[4].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[4].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[4].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[4].seg_frame_size * split_num * g_dpcrn_calc_enc2.deconv_layer[4].in_height;
    g_dpcrn_calc_enc2.deconv_layer[4].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[4].out_data_res_num = 0;

    g_dpcrn_calc_enc2.deconv_layer[4].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[4].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[4].out_channel * g_dpcrn_calc_enc2.deconv_layer[4].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[4].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[4].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[4].out_channel* sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    // tmp_size = ((g_dpcrn_calc_enc2.deconv_layer[4].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[4].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[4].seg_frame_size;
    tmp_size = 133 * g_dpcrn_calc_enc2.deconv_layer[4].seg_frame_size * split_num; //第4、5、6层转置卷积分两次重排
    arrange_size = (tmp_size<arrange_size)?arrange_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[4].out_height * (g_dpcrn_calc_enc2.deconv_layer[4].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_sram_size = (tmp_size<g_mem_param.rstl_2_sram_size)?g_mem_param.rstl_2_sram_size:tmp_size;

    //dcnn6
    split_num =  2;
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.w_bitwidth = model_info.trans_conv_layer_27.w_bitwidth;
    g_dpcrn_calc_enc2.deconv_layer[5].in_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[5].out_dqt_mode = true;
    g_dpcrn_calc_enc2.deconv_layer[5].in_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[5].out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.deconv_layer[5].in_channel = model_info.trans_conv_layer_27.in_channel;
    g_dpcrn_calc_enc2.deconv_layer[5].out_channel = model_info.trans_conv_layer_27.out_channel;
    g_dpcrn_calc_enc2.deconv_layer[5].in_height = model_info.trans_conv_layer_27.in_height;
    g_dpcrn_calc_enc2.deconv_layer[5].out_height = model_info.trans_conv_layer_27.out_height;
    g_dpcrn_calc_enc2.deconv_layer[5].expand_height = model_info.trans_conv_layer_27.expand_height;
    g_dpcrn_calc_enc2.deconv_layer[5].stride_height = model_info.trans_conv_layer_27.stride_height;
    g_dpcrn_calc_enc2.deconv_layer[5].kernel_height = model_info.trans_conv_layer_27.kernel_height;
    g_dpcrn_calc_enc2.deconv_layer[5].kernel_frame = model_info.trans_conv_layer_27.kernel_frame;
    g_dpcrn_calc_enc2.deconv_layer[5].pad_head = model_info.trans_conv_layer_27.pad_head;
    g_dpcrn_calc_enc2.deconv_layer[5].pad_tail = model_info.trans_conv_layer_27.pad_tail;
    g_dpcrn_calc_enc2.deconv_layer[5].in_seg_dim = model_info.trans_conv_layer_27.in_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[5].out_seg_dim = model_info.trans_conv_layer_27.out_seg_dim;
    g_dpcrn_calc_enc2.deconv_layer[5].bias_en = true;
    g_dpcrn_calc_enc2.deconv_layer[5].relu_en =  model_info.trans_conv_layer_27.is_relu;
    g_dpcrn_calc_enc2.deconv_layer[5].in_seg_num = g_dpcrn_calc_enc2.deconv_layer[5].kernel_height * split_num;
    g_dpcrn_calc_enc2.deconv_layer[5].quant_en = false;
    if (g_dpcrn_calc_enc2.deconv_layer[5].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        min_mac_len = 28;
        xdqt_size = sizeof(float);
    }
    else if (g_dpcrn_calc_enc2.deconv_layer[5].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        min_mac_len = 20;
        xdqt_size = 2 * sizeof(float);
    }
    seg_size_tmp = g_dpcrn_calc_enc2.deconv_layer[5].in_seg_dim;

    bias_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[5].bias_en ? 1 : 0);
    relu_size = sizeof(float) * (g_dpcrn_calc_enc2.deconv_layer[5].relu_en ? 1 : 0);
    g_dpcrn_calc_enc2.deconv_layer[5].seg_frame_size = ((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[5].in_data_bitwidth + xdqt_size;
    g_dpcrn_calc_enc2.deconv_layer[5].in_vector_dsize = g_dpcrn_calc_enc2.deconv_layer[5].seg_frame_size * g_dpcrn_calc_enc2.deconv_layer[5].in_seg_num;
    g_dpcrn_calc_enc2.deconv_layer[5].in_vector_wsize = (((seg_size_tmp < min_mac_len) ? min_mac_len : seg_size_tmp) * g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.w_bitwidth + wdqt_size) * g_dpcrn_calc_enc2.deconv_layer[5].in_seg_num + bias_size + relu_size;
    g_dpcrn_calc_enc2.deconv_layer[5].data_frame_size = g_dpcrn_calc_enc2.deconv_layer[5].seg_frame_size * split_num * g_dpcrn_calc_enc2.deconv_layer[5].in_height;
    g_dpcrn_calc_enc2.deconv_layer[5].res_layer = false;
    g_dpcrn_calc_enc2.deconv_layer[5].out_data_res_num = 0;

    g_dpcrn_calc_enc2.deconv_layer[5].in_data_save_type = DATA_IN_TCM;
    g_dpcrn_calc_enc2.deconv_layer[5].out_data_save_type = DATA_IN_TCM;
    //模型参数初始化
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_layer_weight_size =
    g_dpcrn_calc_enc2.deconv_layer[5].out_channel * g_dpcrn_calc_enc2.deconv_layer[5].in_vector_wsize;
    model_flash_addr += g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_layer_weight_size;


    // 统计内存
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[5].in_vector_dsize ;
    g_mem_param.in_vect_tcm_size = (tmp_size<g_mem_param.in_vect_tcm_size )?g_mem_param.in_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[5].out_channel* sizeof(float);
    g_mem_param.out_vect_tcm_size = (tmp_size<g_mem_param.out_vect_tcm_size)?g_mem_param.out_vect_tcm_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[5].out_channel* sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    //计算转置卷积扩充height后大小
    // tmp_size = ((g_dpcrn_calc_enc2.deconv_layer[5].in_height - 1) * g_dpcrn_calc_enc2.deconv_layer[5].expand_height + 1) * g_dpcrn_calc_enc2.deconv_layer[5].seg_frame_size;
    tmp_size = 133 * g_dpcrn_calc_enc2.deconv_layer[5].seg_frame_size * split_num; //第4、5、6层转置卷积分两次重排
    arrange_size = (tmp_size<arrange_size)?arrange_size:tmp_size;
    tmp_size = g_dpcrn_calc_enc2.deconv_layer[5].out_height * (g_dpcrn_calc_enc2.deconv_layer[5].out_channel * g_dpcrn_calc_enc2.layer_norm_1.out_data_bitwidth + xdqt_size );
    g_mem_param.rstl_2_tcm_size = (tmp_size<g_mem_param.rstl_2_tcm_size)?g_mem_param.rstl_2_tcm_size:tmp_size;

    //batchrnorm2 计算参数初始化
    g_dpcrn_calc_enc2.batch_norm_2.in_dqt_mode = false;
    g_dpcrn_calc_enc2.batch_norm_2.out_dqt_mode = false;
    g_dpcrn_calc_enc2.batch_norm_2.in_data_bitwidth = DNN_DATA_BITWIDTH_32BIT;
    g_dpcrn_calc_enc2.batch_norm_2.out_data_bitwidth = DNN_DATA_BITWIDTH_16BIT;
    g_dpcrn_calc_enc2.batch_norm_2.in_dim = model_info.batch_norm_28.in_dim;
    g_dpcrn_calc_enc2.batch_norm_2.in_height = model_info.batch_norm_28.in_height;
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.w_bitwidth = model_info.batch_norm_28.w_bitwidth;
    g_dpcrn_calc_enc2.batch_norm_2.data_frame_size = (g_dpcrn_calc_enc2.batch_norm_2.in_dim * g_dpcrn_calc_enc2.batch_norm_2.in_data_bitwidth) * g_dpcrn_calc_enc2.batch_norm_2.in_height;
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr = model_flash_addr;
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size = (g_dpcrn_calc_enc2.batch_norm_2.in_dim  * g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.w_bitwidth) * g_dpcrn_calc_enc2.batch_norm_2.in_height;
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_SRAM;
    //从flash读出权重
    g_dpcrn_calc_enc2.batch_norm_2.layer_norm_weight.gamma = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size);
    g_dpcrn_calc_enc2.batch_norm_2.layer_norm_weight.beta = (uint32_t)ci_algbuf_malloc(g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size);
    read_flash_size = g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size ;
    flash_manage_read(g_dpcrn_calc_enc2.batch_norm_2.layer_norm_weight.gamma,  \
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr, read_flash_size);
    flash_manage_read(g_dpcrn_calc_enc2.batch_norm_2.layer_norm_weight.beta,  \
    g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr + read_flash_size, read_flash_size);
    model_flash_addr += g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size * 2;;

    //统计内存
    tmp_size =  g_dpcrn_calc_enc2.batch_norm_2.in_dim * g_dpcrn_calc_enc2.batch_norm_2.in_height * sizeof(float);
    g_mem_param.quant_sram_size =  (tmp_size<g_mem_param.quant_sram_size)?g_mem_param.quant_sram_size:tmp_size;
    tmp_size =  g_dpcrn_calc_enc2.batch_norm_2.in_dim * g_dpcrn_calc_enc2.batch_norm_2.in_height * g_dpcrn_calc_enc2.batch_norm_2.out_data_bitwidth;
    g_mem_param.rstl_1_tcm_size = (tmp_size<g_mem_param.rstl_1_tcm_size)?g_mem_param.rstl_1_tcm_size:tmp_size;

    
    int load_idx = 0;
    int load_size = 0;
    // //CNN 模型加载模型计算
    // for(int idx = 0; idx<cnn_layer_max; idx++)
    // {    
    //     if(g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size >= A_B_BUF_SIZE)
    //     {
    //         if(load_size)
    //         {
    //             g_dpcrn_calc_enc2.conv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //             g_dpcrn_calc_enc2.conv_layer[load_idx].dpcrn_load_model_param.load_batch_num = 1;
    //             load_size = 0;
    //             load_idx = idx;
    //         }
    //         if(g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size == A_B_BUF_SIZE)
    //         {
    //             g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_load_weight_size = A_B_BUF_SIZE;
    //             g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.load_batch_num = 1;
    //             load_idx = idx;
    //             load_size = 0;
    //             g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    //         }
    //         if(g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size > A_B_BUF_SIZE)
    //         {
    //             //todo
    //         }
    //     }
    //     else
    //     {
    //         if(load_size + g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size > A_B_BUF_SIZE)
    //         {
    //             g_dpcrn_calc_enc2.conv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //             load_size = 0;
    //             load_idx = idx;
    //         }
    //         g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    //         load_size += g_dpcrn_calc_enc2.conv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size;
    //     }
    // }
    // if(load_idx == 0 && load_size > 0 )
    // {
    //     g_dpcrn_calc_enc2.conv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //     g_dpcrn_calc_enc2.conv_layer[load_idx].dpcrn_load_model_param.load_batch_num = 1;
    //     load_size = 0;
    //     load_idx = 1;
    // }

    //cnn1~3
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_load_weight_size =  g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.load_batch_num = 1;
    load_size += g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_load_weight_size +=  g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.load_batch_num = 0;
    load_size += g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_load_weight_size +=  g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.load_batch_num = 0;
    //cnn4
    load_size = 0;
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_load_weight_size +=  g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.load_batch_num = 1;
    //cnn5
    load_size = 0;
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_load_weight_size +=  g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.load_batch_num = 1;

    //bigru 与dense
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_layer_weight_size/2;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.load_batch_num = 2;

    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.load_batch_num = 1;

    // sigru 与dense
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_layer_weight_size/2;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.load_batch_num = 2;

    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.load_batch_num = 1;

    //DCNN 1 模型加载
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size/2;
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.load_batch_num = 2;

    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.load_batch_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.load_batch_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.load_batch_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.load_batch_num = 1;

    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_load_weight_size = g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_layer_weight_size;
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_layer_weight_offset = 0;
    g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.load_batch_num = 1;


    // load_idx = 0;
    // load_size = 0;
    // //DCNN 模型加载模型计算
    // for(int idx = 0; idx<decnn_layer_max; idx++)
    // {    
    //     if(g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size >= A_B_BUF_SIZE)
    //     {
    //         if(load_size)
    //         {
    //             g_dpcrn_calc_enc2.deconv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //             g_dpcrn_calc_enc2.deconv_layer[load_idx].dpcrn_load_model_param.load_batch_num = 1;
    //             load_size = 0;
    //             load_idx = idx;
    //         }
    //         if(g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size == A_B_BUF_SIZE)
    //         {
    //             g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_load_weight_size = A_B_BUF_SIZE;
    //             g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.load_batch_num = 1;
    //             load_idx = idx;
    //             load_size = 0;
    //             g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    //         }
    //         if(g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size > A_B_BUF_SIZE)
    //         {
    //             //todo
    //         }
    //     }
    //     else
    //     {
    //         if(load_size + g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size > A_B_BUF_SIZE)
    //         {
    //             g_dpcrn_calc_enc2.deconv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //             load_size = 0;
    //             load_idx = idx;
    //         }
    //         g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_offset = load_size;
    //         load_size += g_dpcrn_calc_enc2.deconv_layer[idx].dpcrn_load_model_param.dnn_layer_weight_size;
    //     }
    // }
    // if(load_idx == 0 && load_size > 0 )
    // {
    //     g_dpcrn_calc_enc2.deconv_layer[load_idx].dpcrn_load_model_param.dnn_load_weight_size = load_size;
    //     g_dpcrn_calc_enc2.deconv_layer[load_idx].dpcrn_load_model_param.load_batch_num = 1;
    //     load_size = 0;
    //     load_idx = 1;
    // }

    //计算最大并行帧,并分配内存
    int max_tcm = A_B_BUF_SIZE*2;
    int max_para_fram = DPRCN_MAX_PARA_FRAM;
    int32_t sram_size = 0 ;
    int32_t tcm_size = 0 ;
    g_mem_param.bigru_hstate_size = g_dpcrn_calc_enc2.bigru.fz_lstm_dim * sizeof(float); //g_dpcrn_calc_enc2.bigru_l5.in_data_bitwidth;
	g_mem_param.sigru_hstate_size = (g_dpcrn_calc_enc2.sigru.fz_lstm_dim * g_dpcrn_calc_enc2.sigru.in_data_bitwidth + g_dpcrn_calc_enc2.sigru.in_data_bitwidth * sizeof(float)) * g_dpcrn_calc_enc2.sigru.in_height;
    g_mem_param.arrange_size = arrange_size;
    tcm_size = g_mem_param.rstl_1_tcm_size * max_para_fram + g_mem_param.rstl_2_tcm_size * max_para_fram;
    tcm_size = (tcm_size>arrange_size?tcm_size: arrange_size) + g_mem_param.out_vect_tcm_size + g_mem_param.in_vect_tcm_size;




    sram_size = g_mem_param.quant_sram_size +(g_mem_param.res1_sram_size + g_mem_param.res2_sram_size + g_mem_param.res3_sram_size \
    + g_mem_param.res4_sram_size + g_mem_param.res5_sram_size)*max_para_fram;
    sram_size += g_mem_param.bigru_hstate_size;
    sram_size += g_mem_param.rstl_2_sram_size;
    //sram_size += g_mem_param.sigru_hstate_size;  

    CI_ASSERT(max_para_fram,"ERR max_para_fram");
    g_mem_param.max_para_fram = max_para_fram; //当前使用1帧调试
    g_mem_param.res1_sram_size = g_mem_param.res1_sram_size*max_para_fram;
    g_mem_param.res2_sram_size = g_mem_param.res2_sram_size*max_para_fram;
    g_mem_param.res3_sram_size = g_mem_param.res3_sram_size*max_para_fram;
    g_mem_param.res4_sram_size = g_mem_param.res4_sram_size*max_para_fram;
    g_mem_param.res5_sram_size = g_mem_param.res5_sram_size*max_para_fram;
    g_mem_param.rstl_1_tcm_size = g_mem_param.rstl_1_tcm_size*max_para_fram;
    // g_mem_param.rstl_1_tcm_size = (g_mem_param.rstl_1_tcm_size * max_para_fram > arrange_size)? (g_mem_param.rstl_1_tcm_size * max_para_fram) : arrange_size;
    g_mem_param.rstl_2_tcm_size = g_mem_param.rstl_2_tcm_size * max_para_fram;

    static uint8_t sigru_hstate_addr_init = 1;
    if(sigru_hstate_addr_init)
    {
        //初始化1次
        g_mem_param.sigru_hstate_addr = (uint32_t)pvPortMalloc(g_mem_param.sigru_hstate_size); //单独申请
        // g_mem_param.sigru_hstate_addr = (uint32_t)&sigru_temp_buffer;
        CI_ASSERT(g_mem_param.sigru_hstate_addr ,"malloc error");
        memset(g_mem_param.sigru_hstate_addr, 0, g_mem_param.sigru_hstate_size);
        sigru_hstate_addr_init = 0;
    }
  
    g_mem_param.rstl_2_sram_addr = (uint32_t)pvPortMalloc(sram_size);
    g_mem_param.res1_sram_addr = g_mem_param.rstl_2_sram_addr + g_mem_param.rstl_2_sram_size;
    g_mem_param.res2_sram_addr = g_mem_param.res1_sram_addr + g_mem_param.res1_sram_size;
    g_mem_param.res3_sram_addr = g_mem_param.res2_sram_addr + g_mem_param.res2_sram_size;
    g_mem_param.res4_sram_addr = g_mem_param.res3_sram_addr + g_mem_param.res3_sram_size;
    g_mem_param.res5_sram_addr = g_mem_param.res4_sram_addr + g_mem_param.res4_sram_size;
    g_mem_param.quant_sram_addr = g_mem_param.res5_sram_addr + g_mem_param.res5_sram_size;
    g_mem_param.bigru_hstate_addr = g_mem_param.quant_sram_addr + g_mem_param.quant_sram_size;
	//g_mem_param.sigru_hstate_addr = g_mem_param.bigru_hstate_addr + g_mem_param.bigru_hstate_size;

    g_mem_param.in_vect_tcm_addr = (uint32_t)cinn_malloc_in_npu_tcm(tcm_size);
    g_mem_param.out_vect_tcm_addr = g_mem_param.in_vect_tcm_addr+g_mem_param.in_vect_tcm_size;
    g_mem_param.rstl_1_tcm_addr = g_mem_param.out_vect_tcm_addr+g_mem_param.out_vect_tcm_size;
    g_mem_param.rstl_2_tcm_addr = g_mem_param.in_vect_tcm_addr + (tcm_size - g_mem_param.rstl_2_tcm_size);
    
    CI_ASSERT(g_mem_param.in_vect_tcm_addr && g_mem_param.res1_sram_addr ,"malloc error");
    memset(g_mem_param.rstl_2_sram_addr,0,sram_size);
    memset(g_mem_param.in_vect_tcm_addr,0,tcm_size);

    g_dpcrn_calc_enc2.layer_norm_1.addr_cur_indata_ptr = NULL;  
    g_dpcrn_calc_enc2.layer_norm_1.addr_cur_outdata_ptr = g_mem_param.rstl_1_tcm_addr;    

    g_dpcrn_calc_enc2.conv_layer[0].addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.conv_layer[0].addr_cur_outdata_ptr = g_mem_param.res1_sram_addr;  

    g_dpcrn_calc_enc2.conv_layer[1].addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.conv_layer[1].addr_cur_sram_indata_ptr = g_mem_param.res1_sram_addr;
    g_dpcrn_calc_enc2.conv_layer[1].addr_cur_outdata_ptr = g_mem_param.res2_sram_addr;  

    g_dpcrn_calc_enc2.conv_layer[2].addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.conv_layer[2].addr_cur_sram_indata_ptr = g_mem_param.res2_sram_addr;
    g_dpcrn_calc_enc2.conv_layer[2].addr_cur_outdata_ptr = g_mem_param.res3_sram_addr; 

    g_dpcrn_calc_enc2.conv_layer[3].addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.conv_layer[3].addr_cur_sram_indata_ptr = g_mem_param.res3_sram_addr;
    g_dpcrn_calc_enc2.conv_layer[3].addr_cur_outdata_ptr = g_mem_param.res4_sram_addr; 

    g_dpcrn_calc_enc2.conv_layer[4].addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.conv_layer[4].addr_cur_sram_indata_ptr = g_mem_param.res4_sram_addr;
    g_dpcrn_calc_enc2.conv_layer[4].addr_cur_outdata_ptr = g_mem_param.res5_sram_addr; 

#if LAYER_NORMAL_STATE

    g_dpcrn_calc_enc2.bigru.addr_cur_indata_ptr = g_mem_param.res5_sram_addr;  
    g_dpcrn_calc_enc2.bigru.addr_cur_outdata_ptr = g_mem_param.rstl_1_tcm_addr;     
    g_dpcrn_calc_enc2.dense_1.addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;      
    g_dpcrn_calc_enc2.dense_1.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;     
    g_dpcrn_calc_enc2.layer_norm_1.addr_cur_indata_ptr = g_mem_param.rstl_2_tcm_addr; 
    g_dpcrn_calc_enc2.layer_norm_1.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;

    g_dpcrn_calc_enc2.sigru.addr_cur_indata_ptr = g_mem_param.rstl_2_tcm_addr;  
    g_dpcrn_calc_enc2.sigru.addr_cur_outdata_ptr = g_mem_param.rstl_1_tcm_addr;    
    g_dpcrn_calc_enc2.dense_2.addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.dense_2.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;  
    g_dpcrn_calc_enc2.layer_norm_2.addr_cur_indata_ptr = g_mem_param.rstl_2_tcm_addr;
    g_dpcrn_calc_enc2.layer_norm_2.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;

#else
    g_dpcrn_calc_enc2.bigru_l5.addr_cur_indata_ptr = g_mem_param.res3_sram_addr;  
    g_dpcrn_calc_enc2.bigru_l5.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;     
    g_dpcrn_calc_enc2.dense_l6.addr_cur_indata_ptr = g_mem_param.rstl_2_tcm_addr;      
    g_dpcrn_calc_enc2.dense_l6.addr_cur_outdata_ptr = g_mem_param.rstl_1_tcm_addr;     
    g_dpcrn_calc_enc2.layer_norm_l7.addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr; 
    g_dpcrn_calc_enc2.layer_norm_l7.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;
 
    g_dpcrn_calc_enc2.sigru_l8.addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.sigru_l8.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;    
    g_dpcrn_calc_enc2.dense_l9.addr_cur_indata_ptr = g_mem_param.rstl_2_tcm_addr;  
    g_dpcrn_calc_enc2.dense_l9.addr_cur_outdata_ptr = g_mem_param.rstl_1_tcm_addr;  
    g_dpcrn_calc_enc2.layer_norm_l10.addr_cur_indata_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.layer_norm_l10.addr_cur_outdata_ptr = g_mem_param.rstl_2_tcm_addr;
#endif

    g_dpcrn_calc_enc2.deconv_layer[0].addr_cur_indata_ptr = g_mem_param.rstl_2_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[0].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[0].addr_cur_outdata_ptr = g_mem_param.rstl_2_sram_addr;  
    g_dpcrn_calc_enc2.deconv_layer[0].addr_cur_inresdata_ptr = g_mem_param.res5_sram_addr;  

    g_dpcrn_calc_enc2.deconv_layer[1].addr_cur_indata_ptr = g_mem_param.rstl_2_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[1].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[1].addr_cur_outdata_ptr = g_mem_param.rstl_2_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[1].addr_cur_inresdata_ptr = g_mem_param.res4_sram_addr; 

    g_dpcrn_calc_enc2.deconv_layer[2].addr_cur_indata_ptr = g_mem_param.rstl_2_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[2].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[2].addr_cur_outdata_ptr = g_mem_param.rstl_2_sram_addr;
	g_dpcrn_calc_enc2.deconv_layer[2].addr_cur_inresdata_ptr = g_mem_param.res3_sram_addr;

    g_dpcrn_calc_enc2.deconv_layer[3].addr_cur_indata_ptr = g_mem_param.rstl_2_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[3].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[3].addr_cur_outdata_ptr = g_mem_param.res3_sram_addr;
	g_dpcrn_calc_enc2.deconv_layer[3].addr_cur_inresdata_ptr = g_mem_param.res2_sram_addr;

    g_dpcrn_calc_enc2.deconv_layer[4].addr_cur_indata_ptr = g_mem_param.res3_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[4].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[4].addr_cur_outdata_ptr = g_mem_param.rstl_2_sram_addr;
	g_dpcrn_calc_enc2.deconv_layer[4].addr_cur_inresdata_ptr = g_mem_param.res1_sram_addr;

    g_dpcrn_calc_enc2.deconv_layer[5].addr_cur_indata_ptr = g_mem_param.res3_sram_addr;
    g_dpcrn_calc_enc2.deconv_layer[5].addr_cur_indata_arrange_ptr = g_mem_param.rstl_1_tcm_addr;
    g_dpcrn_calc_enc2.deconv_layer[5].addr_cur_outdata_ptr = g_mem_param.rstl_2_sram_addr + 2*259*sizeof(float);
	g_dpcrn_calc_enc2.deconv_layer[5].addr_cur_inresdata_ptr = g_mem_param.res1_sram_addr;

#if DPRCN_MODEL_PARAM_PRINT
	mprintf("prelu1 in_dim:%d \r\n",g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.in_dim);
    mprintf("prelu1 in_height:%d \r\n",g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.in_height);
	mprintf("prelu1 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu1 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("prelu1 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu2 in_dim:%d \r\n",g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.in_dim);
    mprintf("prelu2 in_height:%d \r\n",g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.in_height);
	mprintf("prelu2 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu2 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("prelu2 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("prelu3 in_dim:%d \r\n",g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.in_dim);
    mprintf("prelu3 in_height:%d \r\n",g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.in_height);
	mprintf("prelu3 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu3 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu3 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu4 in_dim:%d \r\n",g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.in_dim);
    mprintf("prelu4 in_height:%d \r\n",g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.in_height);
	mprintf("prelu4 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu4 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu4 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu5 in_dim:%d \r\n",g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.in_dim);
    mprintf("prelu5 in_height:%d \r\n",g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.in_height);
	mprintf("prelu5 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu5 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu5 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu6 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.in_dim);
    mprintf("prelu6 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.in_height);
	mprintf("prelu6 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu6 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu6 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[0].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu7 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.in_dim);
    mprintf("prelu7 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.in_height);
	mprintf("prelu7 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu7 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu7 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[1].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu8 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.in_dim);
    mprintf("prelu8 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.in_height);
	mprintf("prelu8 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu8 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu8 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[2].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu9 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.in_dim);
    mprintf("prelu9 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.in_height);
	mprintf("prelu9 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu9 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu9 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[3].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu10 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[4].prelu_typedef.in_dim);
    mprintf("prelu10 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[4].prelu_typedef.in_height);
	mprintf("prelu10 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[4].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu10 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[4].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu10 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[4].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("prelu11 in_dim:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[5].prelu_typedef.in_dim);
    mprintf("prelu11 in_height:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[5].prelu_typedef.in_height);
	mprintf("prelu11 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[5].prelu_typedef.dpcrn_load_model_param.w_bitwidth);
	mprintf("prelu11 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[5].prelu_typedef.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("prelu11 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[5].prelu_typedef.dpcrn_load_model_param.dnn_layer_weight_size);

	mprintf("bln1 in_dim:%d \r\n",g_dpcrn_calc_enc2.batch_norm_1.in_dim);
	mprintf("bln1 in_height:%d \r\n",g_dpcrn_calc_enc2.batch_norm_1.in_height);
	mprintf("bln1 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.w_bitwidth);
	mprintf("bln1 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("bln1 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.batch_norm_1.dpcrn_load_model_param.dnn_layer_weight_size*2);
    mprintf("bln2 in_dim:%d \r\n",g_dpcrn_calc_enc2.batch_norm_2.in_dim);
	mprintf("bln2 in_height:%d \r\n",g_dpcrn_calc_enc2.batch_norm_2.in_height);
	mprintf("bln2 w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.w_bitwidth);
	mprintf("bln2 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("bln2 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.batch_norm_2.dpcrn_load_model_param.dnn_layer_weight_size*2);

    mprintf("1ln in_dim:%d \r\n",g_dpcrn_calc_enc2.layer_norm_1.in_dim);
	mprintf("1ln in_height:%d \r\n",g_dpcrn_calc_enc2.layer_norm_1.in_height);
	mprintf("1ln w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.w_bitwidth);
	mprintf("1ln model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("1ln model_weight_size:%d \r\n",g_dpcrn_calc_enc2.layer_norm_1.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("2ln in_dim:%d \r\n",g_dpcrn_calc_enc2.layer_norm_2.in_dim);
	mprintf("2ln in_height:%d \r\n",g_dpcrn_calc_enc2.layer_norm_2.in_height);
	mprintf("2ln w_bitwidth:%d \r\n",g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.w_bitwidth);
	mprintf("2ln model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("2ln model_weight_size:%d \r\n",g_dpcrn_calc_enc2.layer_norm_2.dpcrn_load_model_param.dnn_layer_weight_size);

	mprintf("cnn1 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("cnn1 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("cnn2 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("cnn2 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("cnn3 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("cnn3 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("cnn4 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("cnn4 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("cnn5 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.load_model_layer_base_flash_addr);	
    mprintf("cnn5 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size);

	mprintf("bigru model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("bigru model_weight_size:%d \r\n",g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("dense model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("dense model_weight_size:%d \r\n",g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("sigru model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("sigru model_weight_size:%d \r\n",g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_layer_weight_size);
    mprintf("dense model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("dense model_weight_size:%d \r\n",g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_layer_weight_size);

	mprintf("deconv1 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("deconv1 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("deconv2 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("deconv2 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("deconv3 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.load_model_layer_base_flash_addr);
	mprintf("deconv3 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("deconv4 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("deconv4 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("deconv5 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("deconv5 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_layer_weight_size);
	mprintf("deconv6 model_flash_addr:%x \r\n",g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.load_model_layer_base_flash_addr);
    mprintf("deconv6 model_weight_size:%d \r\n",g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_layer_weight_size);
	
	mprintf("conv_layer0 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.conv_layer[0].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("conv_layer1 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.conv_layer[1].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("conv_layer2 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.conv_layer[2].dpcrn_load_model_param.dnn_load_weight_size);
    mprintf("conv_layer3 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.conv_layer[3].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("conv_layer4 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.conv_layer[4].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("bigru dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.bigru.dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("dense dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.dense_1.dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("sigru dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.sigru.dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("dense dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.dense_2.dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("deconv_layer0 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[0].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("deconv_layer1 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[1].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("deconv_layer2 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[2].dpcrn_load_model_param.dnn_load_weight_size);
    mprintf("deconv_layer3 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[3].dpcrn_load_model_param.dnn_load_weight_size);
	mprintf("deconv_layer4 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[4].dpcrn_load_model_param.dnn_load_weight_size);
    mprintf("deconv_layer5 dnn_load_weight_size:%d,\r\n",g_dpcrn_calc_enc2.deconv_layer[5].dpcrn_load_model_param.dnn_load_weight_size);

    mprintf("max_para_fram:%d,sram_size:%d,tcm_size:%d,arrange_size:%d\r\n",max_para_fram,sram_size,tcm_size,arrange_size);
    mprintf("rstl_2_sram_addr:%0x,rstl_2_sram_size:%d\r\n",g_mem_param.rstl_2_sram_addr,g_mem_param.rstl_2_sram_size);
    mprintf("res1_sram_addr:%0x,res1_sram_size:%d\r\n",g_mem_param.res1_sram_addr,g_mem_param.res1_sram_size);
    mprintf("res2_sram_addr:%0x,res2_sram_size:%d\r\n",g_mem_param.res2_sram_addr,g_mem_param.res2_sram_size);
    mprintf("res3_sram_addr:%0x,res3_sram_size:%d\r\n",g_mem_param.res3_sram_addr,g_mem_param.res3_sram_size);
    mprintf("res4_sram_addr:%0x,res4_sram_size:%d\r\n",g_mem_param.res4_sram_addr,g_mem_param.res4_sram_size);
    mprintf("res5_sram_addr:%0x,res5_sram_size:%d\r\n",g_mem_param.res5_sram_addr,g_mem_param.res5_sram_size);
    mprintf("quant_sram_addr:%0x,quant_sram_size:%d\r\n",g_mem_param.quant_sram_addr,g_mem_param.quant_sram_size);
    mprintf("bigru_hstate_addr:%0x,bigru_hstate_size:%d\r\n",g_mem_param.bigru_hstate_addr,g_mem_param.bigru_hstate_size);
    mprintf("sigru_hstate_addr:%0x,sigru_hstate_size:%d\r\n",g_mem_param.sigru_hstate_addr,g_mem_param.sigru_hstate_size);
    mprintf("in_vect_tcm_addr:%0x,in_vect_tcm_size:%d\r\n",g_mem_param.in_vect_tcm_addr,g_mem_param.in_vect_tcm_size);
    mprintf("out_vect_tcm_addr:%0x,out_vect_tcm_size:%d\r\n",g_mem_param.out_vect_tcm_addr,g_mem_param.out_vect_tcm_size);
    mprintf("rstl_1_tcm_addr:%0x,rstl_1_tcm_size:%d\r\n",g_mem_param.rstl_1_tcm_addr,g_mem_param.rstl_1_tcm_size);
    mprintf("rstl_2_tcm_addr:%0x,rstl_2_tcm_size:%d\r\n",g_mem_param.rstl_2_tcm_addr,g_mem_param.rstl_2_tcm_size);
    mprintf("sram_size %d\r\n",sram_size);
    mprintf("tcm_size %d\r\n",tcm_size);
#endif
    return true ;
}

//#pragma GCC optimize("O0")
_XIF_ bool nn_denoise_model_head_parse(uint32_t dnn_task_pram_ptr)
{
    DpcrnModelType_t model_type;
    // uint32_t model_addr = dnn_task_pram_ptr->addr_model_flash_start;
    // CI_ASSERT(dnn_task_pram_ptr->addr_model_flash_start, "addr_model_flash_start NULL");
    uint32_t model_addr = dnn_task_pram_ptr;

    /****读取dnn固件 头信息***/
    DpcrnModelInfoHeadTypedef dnn_model_head;
    memset(&dnn_model_head, 0, sizeof(DpcrnModelInfoHeadTypedef));
    flash_manage_read(&dnn_model_head, model_addr, sizeof(dnn_model_head));

    char tmp_arry[5] = {0};
    memcpy(tmp_arry, dnn_model_head.mode_type, 4);
    if (!strncmp(tmp_arry, "ENC1", 4))
    {
        model_type = ENC1;
    }
    else if (!strncmp(tmp_arry, "ENC2", 4))
    {
        model_type = ENC2;        
    }
    else
    {
        CI_ASSERT(0, "model_type");
    }

    if (model_type == ENC1)
    {
        #if 0
        enc1_read_flash_init_model_head(model_addr);
        #else
        mprintf("[debug] %s,%d\r\n",__FILE__,__LINE__);
        #endif
    }
    else if (model_type == ENC2)
    {
        mprintf("[debug] %s,%d\r\n",__FILE__,__LINE__);
        enc2_read_flash_init_model_head(model_addr);
    }
    return true;
}

/**
 * @brief  获取DENOISE 模型信息-包括模型参数获取，解析
 * 
 * @param  dnn_task_pram_ptr  DNN 任务参数结构体
 * @return true:成功 flase:失败
 */
bool get_nn_denoise_model_info(uint32_t dnn_task_pram_ptr)
{
    DpcrnModelType_t model_type;
    //dpcrn模型解析
    if (!nn_denoise_model_head_parse(dnn_task_pram_ptr))
    {
        CI_ASSERT(0, "");
        return false;
    }
    return true;
}
