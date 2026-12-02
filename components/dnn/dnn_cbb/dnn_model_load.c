#include "dnn_model_load.h"
//#include "asr_dnn_task.h"
//#include "cnn_process.h"
//#include "tdnn_process.h"
//#include "ci130x_base_algebra_instr.h"
//#include "remote_api_for_bnpu.h"
#include "dnn_debug.h"
#include "dnn_task_manage.h"
/**
  ******************************************************************************
  * @文件    dnn_model_load.c
  * @版本    V1.0.1
  * @日期    2026-01-23
  * @概要  DNN模型加载相关接口源文件
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */

static WBufTcmStateTypedef sgWBufTcmState;
/**
 * @brief 获取当前可用的权重BUFFER 索引
 * 
 * @param 无
 * @return ci_npu_w_buffer_index_t
 */
ci_npu_w_buffer_index_t get_aviable_w_buf(void)
{
    if (sgWBufTcmState.w_a_buf_state == W_BUF_STATE_IDLE)
    {
        return CI_NPU_W_BUFFER_INDEX_A;
    }
    if (sgWBufTcmState.w_b_buf_state == W_BUF_STATE_IDLE)
    {
        return CI_NPU_W_BUFFER_INDEX_B;
    }
    else
    {
        return CI_NPU_W_BUFFER_INDEX_ERR;
    }
}

/**
 * @brief 根据权重BUFFER索引获取对应的状态
 * 
 * @param w_buf_index  权重BUFFER索引
 * @return WBufState_t 权重BUFFER状态
 */
WBufState_t get_w_buf_state(ci_npu_w_buffer_index_t w_buf_index)
{
    if (w_buf_index == CI_NPU_W_BUFFER_INDEX_A)
    {
        return sgWBufTcmState.w_a_buf_state;
    }
    else if (w_buf_index == CI_NPU_W_BUFFER_INDEX_B)
    {
        return sgWBufTcmState.w_b_buf_state;
    }
    else
    {
        return W_BUF_STATE_ERR;
    }
}

/**
 * @brief 设置对应权重BUFFER的加载状态
 * 
 * @param w_buf_index 权重BUFFER索引
 * @param w_buf_state 对应权重BUFFER状态
 * @return true:成功 flase:失败
 */
bool set_w_buf_state(ci_npu_w_buffer_index_t w_buf_index, WBufState_t w_buf_state)
{
    if (w_buf_index == CI_NPU_W_BUFFER_INDEX_A)
    {
        sgWBufTcmState.w_a_buf_state = w_buf_state;
    }
    else if (w_buf_index == CI_NPU_W_BUFFER_INDEX_B)
    {
        sgWBufTcmState.w_b_buf_state = w_buf_state;
    }
    else
    {
        return false;
    }
    return true;
}

/**
 * @brief 等待模型加载完成函数
 * 
 * @param w_buf_index 权重BUFFER索引
 * @return true:成功 flase:失败
 */
bool wait_w_buf_load_done(ci_npu_w_buffer_index_t w_buf_index)
{
    npu_wait_load_w_done();
    dnn_load_model_irq_callback(W_BUF_STATE_LOADDONE);
    return true;
}

/**
 * @brief 模型加载中断回调函数
 * @param load_state 权重BUFFER状态
 * @return 无
 */
void dnn_load_model_irq_callback(WBufState_t load_state)
{
    DnnModuleParamTypedef *ptr = get_dnn_module_param();
    if (ptr)
    {
        if (ptr->dnn_sys_param.cur_load_model_wtcm_index == CI_NPU_W_BUFFER_INDEX_A)
        {
            ptr->dnn_sys_param.w_a_buf_state = load_state;
        }
        else if (ptr->dnn_sys_param.cur_load_model_wtcm_index == CI_NPU_W_BUFFER_INDEX_B)
        {
            ptr->dnn_sys_param.w_b_buf_state = load_state;
        }
        else 
        {
            MODEL_DEBUG_ERR("ERR\r\n");
        }
    } 
    else 
    {
            MODEL_DEBUG_ERR("ERR\r\n");
    }
}

/**
 * @brief 获取当前计算需要用到的权重BUFFER索引
 * 
 * @param 无
 * @return ci_npu_w_buffer_index_t 权重BUFFER索引
 */
ci_npu_w_buffer_index_t get_calc_w_buf_index(void)
{
    DnnModuleParamTypedef *ptr = get_dnn_module_param();
    if (ptr->dnn_sys_param.load_a_b_index[0] == 1)
    {
        ptr->dnn_sys_param.load_a_b_index[0] = 0;
        return CI_NPU_W_BUFFER_INDEX_A;
    }
    else if (ptr->dnn_sys_param.load_a_b_index[1] == 1)
    {
        ptr->dnn_sys_param.load_a_b_index[1] = 0;
        return CI_NPU_W_BUFFER_INDEX_B;
    }
    else if (ptr->dnn_sys_param.load_a_b_index[0] == 2 && ptr->dnn_sys_param.load_a_b_index[1] == 0)
    {
        ptr->dnn_sys_param.load_a_b_index[0] = 0;
        return CI_NPU_W_BUFFER_INDEX_A;
    }
    else if (ptr->dnn_sys_param.load_a_b_index[1] == 2 && ptr->dnn_sys_param.load_a_b_index[0] == 0)
    {
        ptr->dnn_sys_param.load_a_b_index[1] = 0;
        return CI_NPU_W_BUFFER_INDEX_B;
    }
    else
    {
        MODEL_DEBUG_ERR("ERR\r\n");
        return CI_NPU_W_BUFFER_INDEX_ERR;
    }
}

/**
 * @brief DNN模型加载函数
 * @param dnnLoadModeParam_ptr DNN模型加载参数结构体指针
 * @return true:成功 flase:失败 
 */
bool dnn_model_load(DnnLoadModelParamTypedef *dnnLoadModeParam_ptr)
{
    static uint8_t cnn_init_en = 0;
    uint32_t addr_source_weight = 0;
    DnnModuleParamTypedef *ptr = get_dnn_module_param();
    uint16_t weight_seg_size = dnnLoadModeParam_ptr->weight_seg_size;
    ci_npu_w_buffer_index_t cur_tcm_aviable_index = 0;

    cur_tcm_aviable_index = get_aviable_w_buf();
    if (cur_tcm_aviable_index == CI_NPU_W_BUFFER_INDEX_ERR)
    {
        MODEL_DEBUG_ERR("MODEL LOAD ERR\r\n");
        return false;  //获取模型出错
    }
    ptr->dnn_sys_param.cur_load_model_wtcm_index = cur_tcm_aviable_index;
    if (cur_tcm_aviable_index == CI_NPU_W_BUFFER_INDEX_A)
    {
        if (ptr->dnn_sys_param.load_a_b_index[1] == 0)
        {
            ptr->dnn_sys_param.load_a_b_index[0] = 1;
        }
        else
        {
            ptr->dnn_sys_param.load_a_b_index[1] = 1;
            ptr->dnn_sys_param.load_a_b_index[0] = 2;
        }
    }
    else
    {
        if (ptr->dnn_sys_param.load_a_b_index[0] == 0)
        {
            ptr->dnn_sys_param.load_a_b_index[1] = 1;
        }
        else
        {
            ptr->dnn_sys_param.load_a_b_index[0] = 1;
            ptr->dnn_sys_param.load_a_b_index[1] = 2;
        }
    }
    if (cur_tcm_aviable_index == CI_NPU_W_BUFFER_INDEX_A)
    {
        ptr->dnn_sys_param.w_a_buf_state = W_BUF_STATE_LOADING;
    }
    if (cur_tcm_aviable_index == CI_NPU_W_BUFFER_INDEX_B)
    {
        ptr->dnn_sys_param.w_b_buf_state = W_BUF_STATE_LOADING;
    }
    set_w_buf_state(cur_tcm_aviable_index, W_BUF_STATE_LOADING);
    if (dnnLoadModeParam_ptr->load_model_from_type == LOAD_MODEL_FROM_FLASH)
    {
        addr_source_weight = dnnLoadModeParam_ptr->load_model_layer_base_flash_addr + dnnLoadModeParam_ptr->load_model_layer_flash_addr_offset;
        load_model_from_flash_to_wt_buf(addr_source_weight, dnnLoadModeParam_ptr->dnn_dst_wt_offset, cur_tcm_aviable_index, weight_seg_size);
    }
    else if (dnnLoadModeParam_ptr->load_model_from_type == LOAD_MODEL_FROM_SRAM)
    {
        CI_ASSERT(dnnLoadModeParam_ptr->load_model_layer_cur_sram_addr, "ERR");
        load_model_from_sram_to_wt_buf(dnnLoadModeParam_ptr->load_model_layer_cur_sram_addr, dnnLoadModeParam_ptr->dnn_dst_wt_offset, cur_tcm_aviable_index, weight_seg_size);
        dnnLoadModeParam_ptr->load_model_from_type = LOAD_MODEL_FROM_FLASH;
    }
    else
    {
        MODEL_DEBUG_ERR("MODEL LOAD ERR\r\n");
        return false;
    }    
    return true;
}
/**
 * @brief 将一段4bit的模型数据解码为8bit数据
 * 
 * @param in 输入的待解码数据地址 
 * @param out 输出的解码后数据地址
 * @param len 待解码数据的 word 个数
 * @return -1：输入数据出错  大于0的数 表示解码出的word 个数
 */
uint32_t decode_model_4bit_to_8bit(uint32_t *in, uint32_t *out, uint32_t word_num)
{
    uint32_t ret = 0;
    if ((in == NULL) || (out == NULL) || (word_num <= 0))
    {
        return -1;
    }
    for (int i = 0; i < word_num; i++)
    {
        out[2 * i] = (in[i] << 4) & 0xF0F0F0F0;
        out[2 * i + 1] = in[i] & 0xF0F0F0F0;
    }
    return word_num*2;
}

/**
 * @brief 获取dnn模型在flash中的地址-未使用
 * 
 * @param dnn_task_type DNN任务类型
 * @return true:成功 flase:失败 
 */
uint32_t get_dnn_model_flash_addr(DnnTaskType_t dnn_task_type)
{
    uint32_t ret = 0;
    if(dnn_task_type == DNN_TASK_TYPE_ASR)
    {
        uint32_t asr_model_flash_addr = 0, asr_model_flash_size = 0, dnn_model_flash_addr = 0, dnn_model_flash_size = 0;
         //获取模型在flash中的地址
        REMOTE_CALL(get_current_model_addr((uint32_t *)&dnn_model_flash_addr, (uint32_t *)&dnn_model_flash_size, (uint32_t *)&asr_model_flash_addr, (uint32_t *)&asr_model_flash_size));
        ret =  dnn_model_flash_addr + FLASH_CPU_READ_BASE_ADDR;
    }
    else if(dnn_task_type == DNN_TASK_TYPE_DENOISE)
    {

    }
    else if(dnn_task_type == DNN_TASK_TYPE_VPR)
    {

    }
    else if(dnn_task_type == DNN_TASK_TYPE_DOA)
    {

    }
    return ret;
    
}
#if 0
/**
 * @brief 根据字符串标志，解析模型类型
 * 
 * @param mode_type_str 字符串
 * @param model_type 解析后的模型类型
 * @return true:成功 flase:失败 
 */
bool get_model_type(char*mode_type_str,ModelType_t* model_type)
{
    char tmp_arry[5] = {0};
    memcpy(tmp_arry, mode_type_str, 4);
    if(!strncmp(tmp_arry,"MOD2",4))
    {
        *model_type = MOD2;
    }
    else if (!strncmp(tmp_arry,"MOD3",4))
    {
        *model_type = MOD3;
    }
    else if (!strncmp(tmp_arry,"MOD4",4))
    {
        *model_type = MOD4;
    }
    else if (!strncmp(tmp_arry,"MOD5",4))
    {
        *model_type = MOD5;
    }
    else 
    {
        CI_ASSERT(0,"model_type");
    }
    return true;
}


/**
 * @brief CNN模型参数解析
 * 
 * @param dnn_task_pram_ptr DNN任务参数结构体
 * @return true:成功 flase:失败 
 */
bool cnn_model_param_parse(DnnTaskParamTypedef *dnn_task_pram_ptr,ModelType_t *model_type)
{
    uint32_t offset_tmp = 0;
    uint32_t model_layer_size = 0; //每一层模型的大小
    uint32_t mode_addr = dnn_task_pram_ptr->addr_model_flash_start;
    CI_ASSERT(dnn_task_pram_ptr->addr_model_flash_start, "addr_model_flash_start NULL")
    DnnModuleParamTypedef *pDnnModuleParam = get_dnn_module_param();
    uint32_t max_rslt_cnn = 0;
    uint32_t max_in_vector_cnn = 0;
    uint32_t max_out_vector_cnn = 0;

    /****读取dnn固件 头信息***/
    DnnModelHeaderParamTypedef dnn_model_head;
    memset(&dnn_model_head, 0, sizeof(DnnModelHeaderParamTypedef));
    flash_manage_read(&dnn_model_head, mode_addr, sizeof(dnn_model_head));

    get_model_type(dnn_model_head.mode_type, model_type);
 
    /***读取cnn固件信息并得到计算参数***/
    //读取cnn 层数
    CnnModuleParamTypedef cnn_model_head;
    memset(&cnn_model_head, 0, sizeof(CnnModuleParamTypedef));
    offset_tmp = sizeof(DnnModelHeaderParamTypedef);
    flash_manage_read(&cnn_model_head.cnn_layer_number, (mode_addr) + offset_tmp, sizeof(uint8_t));

    //读取cnn 卷积层FC前的参数信息
    uint32_t cnn_one_tmp_size = sizeof(CnnLayerParamTypedef);
    cnn_model_head.pcnn_layer_param = (CnnLayerParamTypedef*)ci_algbuf_malloc(cnn_one_tmp_size * (cnn_model_head.cnn_layer_number - 1));
    CI_ASSERT(cnn_model_head.pcnn_layer_param, "\n");
    offset_tmp += sizeof(uint8_t);
    flash_manage_read(cnn_model_head.pcnn_layer_param, (mode_addr) + offset_tmp, cnn_one_tmp_size * (cnn_model_head.cnn_layer_number - 1));

    //读取cnn 卷积FC层的参数信息
    offset_tmp += cnn_one_tmp_size * (cnn_model_head.cnn_layer_number - 1);
    flash_manage_read(&cnn_model_head.fc_indim, mode_addr + offset_tmp, sizeof(uint16_t));
    offset_tmp += sizeof(uint16_t);
    flash_manage_read(&cnn_model_head.fc_outdim, mode_addr + offset_tmp, sizeof(uint16_t));

    CnnCalcParamTypedef *cnn_calc_param_ptr = dnn_task_pram_ptr->cnn_calc_param_ptr;

    //cnn参数信息计算
    if((!dnn_task_pram_ptr->cnn_calc_param_ptr) || (cnn_model_head.cnn_layer_number > dnn_task_pram_ptr->cnn_calc_param_num))
    {
        if(dnn_task_pram_ptr->cnn_calc_param_ptr)
        {
            bnpu_remote_free(dnn_task_pram_ptr->cnn_calc_param_ptr);
        }
        dnn_task_pram_ptr->cnn_calc_param_ptr = (CnnCalcParamTypedef *)ci_algbuf_malloc(cnn_model_head.cnn_layer_number * sizeof(CnnCalcParamTypedef));
        dnn_task_pram_ptr->cnn_calc_param_num = cnn_model_head.cnn_layer_number;
        cnn_calc_param_ptr = dnn_task_pram_ptr->cnn_calc_param_ptr;
        memset(cnn_calc_param_ptr, 0, sizeof(CnnCalcParamTypedef) * cnn_model_head.cnn_layer_number);
    }   
    CI_ASSERT(dnn_task_pram_ptr->cnn_calc_param_ptr, "\n");
    //cnn 0层参数信息计算 TODO
    //cnn 1~6层参数信息计算
    uint8_t cnn_layer_number = cnn_model_head.cnn_layer_number - 1;
    dnn_task_pram_ptr->cnn_layer_number = cnn_layer_number;
    uint8_t fc_idx = cnn_layer_number; //fc层index
    offset_tmp = 0;
    dnn_task_pram_ptr->cnn_layer_number = cnn_layer_number;
    MODEL_DEBUG_DEBUG("cnn_layer_number = %d\r\n", cnn_layer_number);
    //循环里面要把每一层的算批次，每批搬多少根据实际模型大小计算(参考FC层)
    for (int i = 0; i < cnn_layer_number; i++)
    {
        cnn_calc_param_ptr[i].dnn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
        cnn_calc_param_ptr[i].dnn_load_model_param.load_model_layer_base_flash_addr = mode_addr + dnn_model_head.cnn_offset + offset_tmp;
        cnn_calc_param_ptr[i].dnn_load_model_param.w_bitwidth = DNN_W_BITWIDTH_8BIT;
        cnn_calc_param_ptr[i].dnn_load_model_param.load_batch_num = (i == 5) ? 2 : 1;
        cnn_calc_param_ptr[i].dnn_load_model_param.out_channel_seg = cnn_model_head.pcnn_layer_param[i].out_channel / cnn_calc_param_ptr[i].dnn_load_model_param.load_batch_num;


        cnn_calc_param_ptr[i].in_dqt_mode = (i == 0) ? dnn_task_pram_ptr->in_fe_dqt_mode : true; //输入数据量化方式
        cnn_calc_param_ptr[i].out_dqt_mode = true;
        cnn_calc_param_ptr[i].in_data_bitwidth = (i == 0) ? dnn_task_pram_ptr->in_fe_data_bitwidth : DNN_DATA_BITWIDTH_8BIT; //输入数据位宽
        cnn_calc_param_ptr[i].out_data_bitwidth = DNN_DATA_BITWIDTH_8BIT;
        cnn_calc_param_ptr[i].in_height = cnn_model_head.pcnn_layer_param[i].in_height;
        cnn_calc_param_ptr[i].in_channel = cnn_model_head.pcnn_layer_param[i].in_channel;
        cnn_calc_param_ptr[i].out_channel = cnn_model_head.pcnn_layer_param[i].out_channel;
        cnn_calc_param_ptr[i].out_height = cnn_model_head.pcnn_layer_param[i].out_height;
        cnn_calc_param_ptr[i].stride_height = cnn_model_head.pcnn_layer_param[i].stride;
        cnn_calc_param_ptr[i].seg_num = (i == 0) ? 3 : 9;
        cnn_calc_param_ptr[i].kernel_height = 3;
        cnn_calc_param_ptr[i].kernel_frame = 3;
        cnn_calc_param_ptr[i].bias_en = true;
        cnn_calc_param_ptr[i].relu_en = true;
		int in_channel = cnn_calc_param_ptr[i].in_channel;
        if(in_channel < 28) 
        {
            in_channel = 28;
        }
        if (i == 0) //第1层cnn计算参数
        {
            if (cnn_calc_param_ptr[i].in_dqt_mode) //输入数据分段量化
            {

                if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT) // 分段量化 8bit
                {
                    //28-数据是8bit，分段量化硬件限制最小为28,不够28补齐到28
                    cnn_calc_param_ptr[i].seg_frame_size = 28 * cnn_calc_param_ptr[i].in_data_bitwidth + 4;
                    cnn_calc_param_ptr[i].in_vector_dsize = cnn_calc_param_ptr[i].seg_frame_size * cnn_calc_param_ptr[i].seg_num;
                    cnn_calc_param_ptr[i].in_vector_wsize = (28 + 4) * cnn_calc_param_ptr[i].seg_num + (((cnn_calc_param_ptr[i].bias_en) ? 1 : 0) + ((cnn_calc_param_ptr[i].relu_en) ? 1 : 0)) * 4;
                    cnn_calc_param_ptr[i].hisdata_frame_size = ASR_FE_IN_DIM * cnn_calc_param_ptr[i].in_data_bitwidth + 4;
                }
                else if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT) // 分段量化 16bit
                {
                    //20-数据是16bit，分段量化硬件限制最小为20,不够20补齐到20
                    //2*4-数据是16bit,分段量化硬件限制除了dqt外，还需要一个float占位
                    cnn_calc_param_ptr[i].seg_frame_size = 20 * cnn_calc_param_ptr[i].in_data_bitwidth + 2 * 4;
                    cnn_calc_param_ptr[i].in_vector_dsize = cnn_calc_param_ptr[i].seg_frame_size * cnn_calc_param_ptr[i].seg_num;
                    cnn_calc_param_ptr[i].in_vector_wsize = (20 + 4) * cnn_calc_param_ptr[i].seg_num + (((cnn_calc_param_ptr[i].bias_en) ? 1 : 0) + ((cnn_calc_param_ptr[i].relu_en) ? 1 : 0)) * 4;
                    cnn_calc_param_ptr[i].hisdata_frame_size = ASR_FE_IN_DIM * cnn_calc_param_ptr[i].in_data_bitwidth + 2 * 4; //(2*4 1个dqt+1个占位)
                }
            }
            else //不分段量化
            {
                if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT) //未实现，先不考虑
                {
                }
                else if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT) // 不分段量化 16bit
                {
                    cnn_calc_param_ptr[i].seg_frame_size = cnn_calc_param_ptr[i].in_data_bitwidth * cnn_calc_param_ptr[i].kernel_height;
                    cnn_calc_param_ptr[i].in_vector_dsize = 20 * cnn_calc_param_ptr[i].in_data_bitwidth + 2 * 4;
                    cnn_calc_param_ptr[i].in_vector_wsize = (20 + 4) + (((cnn_calc_param_ptr[i].bias_en) ? 1 : 0) + ((cnn_calc_param_ptr[i].relu_en) ? 1 : 0)) * 4;
                }
                cnn_calc_param_ptr[i].hisdata_frame_size = ASR_FE_IN_DIM * cnn_calc_param_ptr[i].in_data_bitwidth;
            }
        }
        else //cnn其他层计算参数，默认其他层的参数
        {
            int seg_frame_size_ali = 0;
            if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT) // 分段量化 8bit
            {
                cnn_calc_param_ptr[i].seg_frame_size = (cnn_calc_param_ptr[i].in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + 4);
                seg_frame_size_ali = ( in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + 4);
                cnn_calc_param_ptr[i].hisdata_frame_size = cnn_model_head.pcnn_layer_param[i].in_height * (cnn_calc_param_ptr[i].in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + (cnn_calc_param_ptr[i].in_dqt_mode ? 4 : 0));
            }
            else if (cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT) // 分段量化 16bit
            {
                cnn_calc_param_ptr[i].seg_frame_size = (cnn_calc_param_ptr[i].in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + 2 * 4);
                seg_frame_size_ali = ( in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + 2 * 4);
                cnn_calc_param_ptr[i].hisdata_frame_size = cnn_model_head.pcnn_layer_param[i].in_height * (cnn_calc_param_ptr[i].in_channel * cnn_calc_param_ptr[i].in_data_bitwidth + (cnn_calc_param_ptr[i].in_dqt_mode ? 2 * 4 : 0));
            }
            cnn_calc_param_ptr[i].in_vector_dsize = seg_frame_size_ali * cnn_calc_param_ptr[i].seg_num;
            cnn_calc_param_ptr[i].in_vector_wsize = (in_channel + 4) * cnn_calc_param_ptr[i].seg_num + ((cnn_calc_param_ptr[i].bias_en ? 1 : 0) + (cnn_calc_param_ptr[i].relu_en ? 1 : 0)) * 4;
        }
        // 每层单帧历史数据大小=(inchannel  + 4)) *data_bitwidth* in_height
        cnn_calc_param_ptr[i].seg_dim = (i == 0) ? ((cnn_calc_param_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT) ? 20 : 28) : in_channel; //第0层是按照卷积核大小分段的，其他层模型固定按照in_channel分段的
        cnn_calc_param_ptr[i].height_pad_mode = 0;                                                                                                                       //预留参数(0-补0, 1-复制边缘数据)
        cnn_calc_param_ptr[i].frame_pad_mode = 1;                                                                                                                        //历史帧的初始化模式(0-填0, 1-复制第1帧数据)
        cnn_calc_param_ptr[i].pad_head_zero_number = 1;                                                                                                                  //模型排布决定的

        model_layer_size = (i==0)?(cnn_calc_param_ptr[i].out_channel*(cnn_calc_param_ptr[i].in_channel*cnn_calc_param_ptr[i].kernel_height*cnn_calc_param_ptr[i].kernel_frame+11+4+(((cnn_calc_param_ptr[i].bias_en)?1:0)+((cnn_calc_param_ptr[i].relu_en)?1:0))*4)):\
        cnn_calc_param_ptr[i].out_channel*cnn_calc_param_ptr[i].in_vector_wsize ;
        cnn_calc_param_ptr[i].dnn_load_model_param.weight_seg_size = model_layer_size/cnn_calc_param_ptr[i].dnn_load_model_param.load_batch_num;
        //分配内存
        if((!cnn_calc_param_ptr[i].addr_cnn_his_data_sram) || ((cnn_calc_param_ptr[i].kernel_frame - 1) * cnn_calc_param_ptr[i].hisdata_frame_size > cnn_calc_param_ptr[i].addr_cnn_his_data_sram_size))
        {
            if(cnn_calc_param_ptr[i].addr_cnn_his_data_sram)
            {
                bnpu_remote_free(cnn_calc_param_ptr[i].addr_cnn_his_data_sram);
            }
            cnn_calc_param_ptr[i].addr_cnn_his_data_sram = (uint8_t*)ci_algbuf_malloc((cnn_calc_param_ptr[i].kernel_frame - 1) * cnn_calc_param_ptr[i].hisdata_frame_size);
            cnn_calc_param_ptr[i].addr_cnn_his_data_sram_size = (cnn_calc_param_ptr[i].kernel_frame - 1) * cnn_calc_param_ptr[i].hisdata_frame_size;
        }
        CI_ASSERT(cnn_calc_param_ptr[i].addr_cnn_his_data_sram, "addr_cnn_his_data_sram NULL");
        if (i == 0) //第一层
        {
            cnn_calc_param_ptr[i].addr_cur_indata_ptr = (uint32_t)pDnnModuleParam->dnn_sys_param.fe_data_buf_sram_ptr;
            cnn_calc_param_ptr[i].addr_cur_outdata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt2_tcm;
        }
        else
        {
            if (i % 2 == 0) //第3、5层
            {
                cnn_calc_param_ptr[i].addr_cur_indata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt1_tcm;
                cnn_calc_param_ptr[i].addr_cur_outdata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt2_tcm;
            }
            else //第2、4、6层
            {
                cnn_calc_param_ptr[i].addr_cur_indata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt2_tcm;
                cnn_calc_param_ptr[i].addr_cur_outdata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt1_tcm;
            }
        }
        if ( i == 5 && cnn_calc_param_ptr[i].out_channel == 128) //1.1M模型，第六层输出通道128，需按多批搬运设计（搬运批次>2采用分批搬运）
        {
            cnn_calc_param_ptr[i].dnn_load_model_param.load_batch_num = 3;
            cnn_calc_param_ptr[i].dnn_load_model_param.load_one_batch_dim = 45;
            cnn_calc_param_ptr[i].dnn_load_model_param.load_last_batch_dim = 38;
            cnn_calc_param_ptr[i].dnn_load_model_param.dnn_weight_seg_size = cnn_calc_param_ptr[i].dnn_load_model_param.load_one_batch_dim * cnn_calc_param_ptr[i].in_vector_wsize ;
            cnn_calc_param_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last = cnn_calc_param_ptr[i].dnn_load_model_param.load_last_batch_dim * cnn_calc_param_ptr[i].in_vector_wsize ;
        }
        //CNN最大内存统计
        uint32_t max_rslt_cnn_tmp = cnn_calc_param_ptr[i].out_height*(cnn_calc_param_ptr[i].out_channel+sizeof(float)) * CNN_TASK_PARA_FRAME_MAX;
        if (max_rslt_cnn < max_rslt_cnn_tmp)
        {
            max_rslt_cnn = max_rslt_cnn_tmp;
            dnn_task_pram_ptr->dnnMemManageParam.max_rslt_cnn = max_rslt_cnn;
        }
        uint32_t max_in_vector_cnn_tmp = cnn_calc_param_ptr[i].seg_num*(cnn_calc_param_ptr[i].seg_dim+sizeof(float));
        if (max_in_vector_cnn < max_in_vector_cnn_tmp)
        {
            max_in_vector_cnn = max_in_vector_cnn_tmp;
            dnn_task_pram_ptr->dnnMemManageParam.max_in_vector_cnn = max_in_vector_cnn;
        }
        uint32_t max_out_vector_cnn_tmp = cnn_calc_param_ptr[i].out_channel * sizeof(float);
        if(max_out_vector_cnn < max_out_vector_cnn_tmp)
        {
            max_out_vector_cnn = max_out_vector_cnn_tmp;
            dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_cnn = max_out_vector_cnn;
        }
        dnn_task_pram_ptr->dnnMemManageParam.cnn_out_sram = cnn_calc_param_ptr[5].out_height*cnn_calc_param_ptr[5].out_channel*sizeof(float);
  
#if DEBUG_DNN_PRINTF
        MODEL_DEBUG_DEBUG("cnn_idx:%d,load_model_layer_base_flash_addr:%08X,modelsize:%d,offset_model:%d\r\n", i + 1, cnn_calc_param_ptr[i].dnn_load_model_param.load_model_layer_base_flash_addr, model_layer_size, offset_tmp);
        MODEL_DEBUG_DEBUG("w_bitwidth %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.w_bitwidth);
        MODEL_DEBUG_DEBUG("load_batch_num %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.load_batch_num);
        MODEL_DEBUG_DEBUG("out_channel_seg %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.out_channel_seg);
        MODEL_DEBUG_DEBUG("weight_seg_size %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.weight_seg_size);
        MODEL_DEBUG_DEBUG("in_data_bitwidth: %d\r\n", cnn_calc_param_ptr[i].in_data_bitwidth);
        MODEL_DEBUG_DEBUG("out_data_bitwidth %d\r\n", cnn_calc_param_ptr[i].out_data_bitwidth);
        MODEL_DEBUG_DEBUG("in_channel: %d\r\n", cnn_calc_param_ptr[i].in_channel);
        MODEL_DEBUG_DEBUG("out_channel %d\r\n", cnn_calc_param_ptr[i].out_channel);
        MODEL_DEBUG_DEBUG("in_height %d\r\n", cnn_calc_param_ptr[i].in_height);
        MODEL_DEBUG_DEBUG("out_height %d\r\n", cnn_calc_param_ptr[i].out_height);
        MODEL_DEBUG_DEBUG("stride_height %d\r\n", cnn_calc_param_ptr[i].stride_height);
        MODEL_DEBUG_DEBUG("seg_num %d\r\n", cnn_calc_param_ptr[i].seg_num);
        MODEL_DEBUG_DEBUG("kernel_height %d\r\n", cnn_calc_param_ptr[i].kernel_height);
        MODEL_DEBUG_DEBUG("kernel_frame %d\r\n", cnn_calc_param_ptr[i].kernel_height);
        MODEL_DEBUG_DEBUG("in_vector_dsize %d\r\n", cnn_calc_param_ptr[i].in_vector_dsize);
        MODEL_DEBUG_DEBUG("in_vector_wsize %d\r\n", cnn_calc_param_ptr[i].in_vector_wsize);
        MODEL_DEBUG_DEBUG("hisdata_frame_size %d\r\n", cnn_calc_param_ptr[i].hisdata_frame_size);
        MODEL_DEBUG_DEBUG("seg_dim %d\r\n", cnn_calc_param_ptr[i].seg_dim);
        MODEL_DEBUG_DEBUG("seg_frame_size %d\r\n", cnn_calc_param_ptr[i].seg_frame_size);
        MODEL_DEBUG_DEBUG("height_pad_mode %d\r\n", cnn_calc_param_ptr[i].height_pad_mode);
        MODEL_DEBUG_DEBUG("frame_pad_mode %d\r\n", cnn_calc_param_ptr[i].frame_pad_mode);
        MODEL_DEBUG_DEBUG("pad_head_zero_number %d\r\n", cnn_calc_param_ptr[i].pad_head_zero_number);
        MODEL_DEBUG_DEBUG("pad_tail_zero_number %d\r\n", cnn_calc_param_ptr[i].pad_tail_zero_number);
        MODEL_DEBUG_DEBUG("in_dqt_mode %d\r\n", cnn_calc_param_ptr[i].in_dqt_mode);
        MODEL_DEBUG_DEBUG("out_dqt_mode %d\r\n", cnn_calc_param_ptr[i].out_dqt_mode);
        MODEL_DEBUG_DEBUG("bias_en %d\r\n", cnn_calc_param_ptr[i].bias_en);
        MODEL_DEBUG_DEBUG("relu_en %d\r\n", cnn_calc_param_ptr[i].relu_en);
        MODEL_DEBUG_DEBUG("load_one_batch_dim: %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.load_one_batch_dim);
        MODEL_DEBUG_DEBUG("dnn_weight_seg_size: %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.dnn_weight_seg_size);
        MODEL_DEBUG_DEBUG("dnn_weight_seg_size_last: %d\r\n", cnn_calc_param_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last);
#endif
        offset_tmp += model_layer_size;
    }
    
    //cnn FC层参数信息计算
    cnn_calc_param_ptr[fc_idx].addr_cur_indata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt1_tcm;
    cnn_calc_param_ptr[fc_idx].addr_cur_outdata_ptr = pDnnModuleParam->dnn_sys_param.addr_cur_rslt2_tcm;
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
    cnn_calc_param_ptr[fc_idx].seg_num = cnn_calc_param_ptr[fc_idx-1].out_height;  //等于卷积最后一层的out_height;
    cnn_calc_param_ptr[fc_idx].bias_en = true;
    cnn_calc_param_ptr[fc_idx].relu_en = false;
    //这一层的模型大小
    model_layer_size = cnn_model_head.fc_outdim*((cnn_model_head.fc_indim/cnn_calc_param_ptr[fc_idx].seg_num+4) \
    *cnn_calc_param_ptr[fc_idx].seg_num + ((cnn_calc_param_ptr[fc_idx].bias_en?1:0) + (cnn_calc_param_ptr[fc_idx].relu_en?1:0))*4);
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.w_bitwidth = DNN_W_BITWIDTH_8BIT;   //fc层固定8bit
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_batch_num = model_layer_size/A_B_BUF_SIZE + ((model_layer_size%A_B_BUF_SIZE > 0)?1:0);
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_model_layer_base_flash_addr = mode_addr + dnn_model_head.cnn_offset + offset_tmp;
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.out_channel_seg = cnn_model_head.fc_outdim/cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_batch_num \
    + ((cnn_model_head.fc_outdim % cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_batch_num > 0 )? 1:0);
    cnn_calc_param_ptr[fc_idx].in_data_bitwidth = DNN_DATA_BITWIDTH_8BIT;
    cnn_calc_param_ptr[fc_idx].out_data_bitwidth = DNN_DATA_BITWIDTH_8BIT;
    cnn_calc_param_ptr[fc_idx].in_dqt_mode = true;
    cnn_calc_param_ptr[fc_idx].out_dqt_mode = true;
    cnn_calc_param_ptr[fc_idx].in_channel = cnn_model_head.fc_indim;
    cnn_calc_param_ptr[fc_idx].out_channel = cnn_model_head.fc_outdim;    
    cnn_calc_param_ptr[fc_idx].seg_dim = cnn_model_head.fc_indim/cnn_calc_param_ptr[fc_idx].seg_num;    
    cnn_calc_param_ptr[fc_idx].in_vector_wsize = (cnn_model_head.fc_indim/cnn_calc_param_ptr[fc_idx].seg_num + 4)* \
    cnn_calc_param_ptr[fc_idx].seg_num + ((cnn_calc_param_ptr[fc_idx].bias_en?1:0) + (cnn_calc_param_ptr[fc_idx].relu_en?1:0))*4;
    cnn_calc_param_ptr[fc_idx].dnn_load_model_param.weight_seg_size = cnn_calc_param_ptr[fc_idx].dnn_load_model_param.out_channel_seg* cnn_calc_param_ptr[fc_idx].in_vector_wsize;
    if (cnn_calc_param_ptr[CNNL6].out_channel == 128) //1.1M模型，第六层输出通道128，FC层需按多批搬运设计（搬运批次>2采用分批搬运）
    {
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_batch_num = 3;
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_one_batch_dim = 20;
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_last_batch_dim = 20;
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size = cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_one_batch_dim * cnn_calc_param_ptr[fc_idx].in_vector_wsize ;
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size_last = cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_last_batch_dim * cnn_calc_param_ptr[fc_idx].in_vector_wsize ;
    }
    else
    {
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size = cnn_calc_param_ptr[fc_idx].dnn_load_model_param.weight_seg_size ;
        cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size_last = cnn_calc_param_ptr[fc_idx].dnn_load_model_param.weight_seg_size ;
    
    }
    
    if(cnn_calc_param_ptr[fc_idx].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)  //未实现，先不考虑
    {
        cnn_calc_param_ptr[fc_idx].in_vector_dsize = ((cnn_model_head.fc_indim/cnn_calc_param_ptr[fc_idx].seg_num)*cnn_calc_param_ptr[fc_idx].in_data_bitwidth \ 
        + (cnn_calc_param_ptr[fc_idx].in_dqt_mode?4:0 ))*cnn_calc_param_ptr[fc_idx].seg_num;
        //MODEL_DEBUG_DEBUG("seg_num = %d,fc_indim = %d, in_vector_dsize = %d", cnn_calc_param_ptr[fc_idx].seg_num,cnn_model_head.fc_indim, cnn_calc_param_ptr[fc_idx].in_vector_dsize);
    }
    else if(cnn_calc_param_ptr[fc_idx].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)// 不分段量化 16bit
    {
        cnn_calc_param_ptr[fc_idx].in_vector_dsize = (((cnn_model_head.fc_indim/cnn_calc_param_ptr[fc_idx].seg_num)*cnn_calc_param_ptr[fc_idx].in_data_bitwidth) \
        + (cnn_calc_param_ptr[fc_idx].in_dqt_mode?2*4:0 ))*cnn_calc_param_ptr[fc_idx].seg_num;
    }

    //FC最大内存统计
    uint32_t max_rslt_cnn_tmp = cnn_calc_param_ptr[fc_idx].seg_num*(cnn_calc_param_ptr[fc_idx].seg_dim+sizeof(float)) * CNN_TASK_PARA_FRAME_MAX;
    if (max_rslt_cnn < max_rslt_cnn_tmp)
    {
        max_rslt_cnn = max_rslt_cnn_tmp;
        dnn_task_pram_ptr->dnnMemManageParam.max_rslt_cnn = max_rslt_cnn;
    }
    uint32_t max_out_vector_cnn_tmp = cnn_calc_param_ptr[fc_idx].out_channel * sizeof(float) * CNN_TASK_PARA_FRAME_MAX ;
    if(max_out_vector_cnn < max_out_vector_cnn_tmp)
    {
        max_out_vector_cnn = max_out_vector_cnn_tmp;
        dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_cnn = max_out_vector_cnn;
    }
    dnn_task_pram_ptr->dnnMemManageParam.max_out_vector2_cnn = (60 + sizeof(float))*DNN_TASK_PARA_FRAME_MAX;

    #if DEBUG_DNN_PRINTF
    mprintf("*********max_rslt_cnn=%d\r\n",dnn_task_pram_ptr->dnnMemManageParam.max_rslt_cnn);
    mprintf("*********max_in_vector_cnn=%d\r\n",dnn_task_pram_ptr->dnnMemManageParam.max_in_vector_cnn );
    mprintf("*********max_out_vector_cnn=%d\r\n",dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_cnn );
    mprintf("*********max_out_vector2_cnn=%d\r\n",dnn_task_pram_ptr->dnnMemManageParam.max_out_vector2_cnn );
    mprintf("*********cnn_out_sram=%d\r\n",dnn_task_pram_ptr->dnnMemManageParam.cnn_out_sram );
    #endif
#if DEBUG_DNN_PRINTF
    MODEL_DEBUG_DEBUG("cnn_idx:%d,load_model_layer_base_flash_addr:%08X,modelsize:%d,offset_model:%d\r\n"\
    ,fc_idx+1,cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_model_layer_base_flash_addr,model_layer_size,offset_tmp);
    MODEL_DEBUG_DEBUG("in_channel: %d\r\n",cnn_calc_param_ptr[fc_idx].in_channel);
    MODEL_DEBUG_DEBUG("out_channel %d\r\n",cnn_calc_param_ptr[fc_idx].out_channel);
    MODEL_DEBUG_DEBUG("out_channel_seg: %d\r\n",cnn_calc_param_ptr[fc_idx].dnn_load_model_param.out_channel_seg);
    MODEL_DEBUG_DEBUG("load_one_batch_dim: %d\r\n",cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_one_batch_dim);
    MODEL_DEBUG_DEBUG("load_last_batch_dim: %d\r\n",cnn_calc_param_ptr[fc_idx].dnn_load_model_param.load_last_batch_dim);
    MODEL_DEBUG_DEBUG("dnn_weight_seg_size: %d\r\n",cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size);
    MODEL_DEBUG_DEBUG("dnn_weight_seg_size_last: %d\r\n",cnn_calc_param_ptr[fc_idx].dnn_load_model_param.dnn_weight_seg_size_last);
#endif
    model_layer_size = 0;
    offset_tmp = 0;
    if(cnn_model_head.pcnn_layer_param)
    {
        bnpu_remote_free(cnn_model_head.pcnn_layer_param);
        cnn_model_head.pcnn_layer_param = NULL;
    }
    return true;
}



/**
 * @brief mod3 mod5 格式头信息初始化，从flash读取数据初始化
 * 
 * @param ftnn_model_head tdnn模型头
 * @param flash_addr 模型在flash的地址
 * @param out_valid_layer_num  总层数
 * @return bool true：成功；false 失败
 */
bool mod3_mod4_mod5_read_flash_init_model_head(TdnnModuleParamTypedef *ftnn_model_head,uint32_t flash_addr,uint16_t * out_valid_layer_num)
{
    uint16_t max_layers = TDNN_LAYER_MAX_NUM;
    uint16_t valid_layer_num = 0;
    flash_manage_read(ftnn_model_head, flash_addr, sizeof(TdnnModuleParamTypedef));
    for(int i = 0;i < max_layers;i++)
    {
        if(ftnn_model_head->tdnn_layer_param[i].layer_dim > 0 && 
            ftnn_model_head->tdnn_layer_param[i].layer_seg > 0) 
        {
            valid_layer_num ++;
        }
    }
    *out_valid_layer_num = valid_layer_num;
    return true;
}


/**
 * @brief mod2 格式头信息初始化，从flash读取数据初始化
 * 
 * @param ftnn_model_head tdnn模型头
 * @param flash_addr 模型在flash的地址
 * @param out_valid_layer_num  总层数
 * @return bool true：成功；false 失败
 */
bool mod2_read_flash_init_model_head(TdnnModuleParamTypedef *ftnn_model_head,uint32_t flash_addr,uint16_t * out_valid_layer_num)
{
    uint16_t max_layers = 29;
    uint16_t offset = 220 + sizeof(mod2_bin_t);
    CI_ASSERT(sizeof(mod2_bin_t) == 72,"mod2_bin_t");
    mod2_bin_t mod2_layerbuf;
    memset(ftnn_model_head, 0, sizeof(TdnnModuleParamTypedef));
    MODEL_DEBUG_DEBUG("flash_addr %x\n",flash_addr);
    uint16_t valid_layer_num = 0;
    for(int i = 0;i < max_layers;i++)
    {
        flash_manage_read(&mod2_layerbuf,flash_addr + offset + i*sizeof(mod2_bin_t),sizeof(mod2_bin_t));
        ftnn_model_head->tdnn_layer_param[i].layer_dim = mod2_layerbuf.output_dim;
        ftnn_model_head->tdnn_layer_param[i].layer_seg = mod2_layerbuf.output_dim / mod2_layerbuf.out_seg_dim;
        ftnn_model_head->is_4bit_model[i] = 0;//8bit
        MODEL_DEBUG_DEBUG("layer_dim %d layer_seg %d\n",ftnn_model_head->tdnn_layer_param[i].layer_dim,ftnn_model_head->tdnn_layer_param[i].layer_seg);
        if(ftnn_model_head->tdnn_layer_param[i].layer_dim > 0 && 
            ftnn_model_head->tdnn_layer_param[i].layer_seg > 0) 
        {
            valid_layer_num ++;
        }
        //CI_ASSERT(ftnn_model_head->tdnn_layer_param[i].layer_dim > 0,"");
        //CI_ASSERT(ftnn_model_head->tdnn_layer_param[i].layer_seg > 0,"");
        //CI_ASSERT(mod2_layerbuf.output_dim % mod2_layerbuf.out_seg_dim == 0,"");
    }
    *out_valid_layer_num = valid_layer_num;
    return true;
}

/**
 * @brief mod3格式的模型，层信息初始化
 * 
 * @param tdnn_ptr TDNN 结构体指针
 * @param model_type 模型类型，MOD3
 * @param layer_nums 总层数
 * @param dnn_sys_param  dnn系统指针
 * @return bool true：成功；false 失败
 */
bool mod3_layer_info_init(TdnnCalcParamTypedef* tdnn_ptr,ModelType_t model_type,uint16_t layer_nums,DnnSysParamTypedef *dnn_sys_param)
{
    CI_ASSERT(MOD3_OUTPUT_XENT_B == layer_nums - 1,"");
    CI_ASSERT(model_type == MOD3,"");
    tdnn_ptr[MOD3_CNNFCOUT].input_layer_time_info_num = 0;
    tdnn_ptr[MOD3_CNNFCOUT].hisdata_num = 2;
    tdnn_ptr[MOD3_CNNFCOUT].resdata_num = 0;
    tdnn_ptr[MOD3_CNNFCOUT].in_dim = 60;
    tdnn_ptr[MOD3_CNNFCOUT].in_seg_num = 1;
    tdnn_ptr[MOD3_CNNFCOUT].in_seg_dim = 60;
    tdnn_ptr[MOD3_CNNFCOUT].tdnn_calc_frame_num = 3;
    tdnn_ptr[MOD3_CNNFCOUT].tdnn_his_data_frame_size = 64;
    tdnn_ptr[MOD3_CNNFCOUT].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[MOD3_CNNFCOUT].dnn_load_model_param.w_bitwidth = DNN_DATA_BITWIDTH_8BIT;
    tdnn_ptr[MOD3_CNNFCOUT].addr_cur_outdata_ptr = dnn_sys_param->addr_out_vector_buf2_sram;

    tdnn_ptr[MOD3_TDNN1_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN1_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN1_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN1_A].tdnn_calc_frame_num = 3;
    tdnn_ptr[MOD3_TDNN1_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN1_A].relu_en = false;
    tdnn_ptr[MOD3_TDNN1_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;

    tdnn_ptr[MOD3_TDNN1_A].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN1_A].update_his_res_layer_idx_arr[0] = MOD3_CNNFCOUT;	
	input_layer_time_info_t tdnn1a_input_data[1] = {MOD3_CNNFCOUT,3,-1,0,1,true,1,0,false,0,0,true,1,0};
    memcpy(tdnn_ptr[MOD3_TDNN1_A].input_layer_time_info,tdnn1a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN1_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN1_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN1_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN1_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN1_B].tdnn_calc_frame_num = 1;
    tdnn_ptr[MOD3_TDNN1_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN1_B].relu_en = true;
    tdnn_ptr[MOD3_TDNN1_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;

    tdnn_ptr[MOD3_TDNN1_B].update_his_res_layer_idx_nums = 0; 	
	input_layer_time_info_t tdnn1b_input_data[1] = {MOD3_TDNN1_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(tdnn_ptr[MOD3_TDNN1_B].input_layer_time_info,tdnn1b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN1_B].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN2L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN2L].hisdata_num = 2;
    tdnn_ptr[MOD3_TDNN2L].resdata_num = 3;
    tdnn_ptr[MOD3_TDNN2L].tdnn_calc_frame_num = 2;

    tdnn_ptr[MOD3_TDNN2L].bias_en = true;
    tdnn_ptr[MOD3_TDNN2L].relu_en = false;   
    tdnn_ptr[MOD3_TDNN2L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[0]; 
    tdnn_ptr[MOD3_TDNN2L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN2L].update_his_res_layer_idx_arr[0] = MOD3_TDNN1_B;	
    tdnn_ptr[MOD3_TDNN2L].res_update_info.start_frame = 0;
    tdnn_ptr[MOD3_TDNN2L].res_update_info.stride = 3; 

	input_layer_time_info_t tdnn2l_input_data[1] = {MOD3_TDNN1_B,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN2L].input_layer_time_info[0],tdnn2l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN2L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN2_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN2_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN2_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN2_A].tdnn_calc_frame_num = 3;
    tdnn_ptr[MOD3_TDNN2_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN2_A].relu_en = false;        
    tdnn_ptr[MOD3_TDNN2_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;
    tdnn_ptr[MOD3_TDNN2_A].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn2a_input_data[1] = {MOD3_TDNN2L,3,-1,0,1,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN2_A].input_layer_time_info[0],tdnn2a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN2_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN2_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN2_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN2_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN2_B].tdnn_calc_frame_num = 1;
    tdnn_ptr[MOD3_TDNN2_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN2_B].relu_en = true;        
    tdnn_ptr[MOD3_TDNN2_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;
    tdnn_ptr[MOD3_TDNN2_B].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn2b_input_data[1] = {MOD3_TDNN2_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN2_B].input_layer_time_info[0],tdnn2b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN2_B].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN3L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN3L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN3L].resdata_num = 1;
    tdnn_ptr[MOD3_TDNN3L].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN3L].bias_en = true;
    tdnn_ptr[MOD3_TDNN3L].relu_en = false;     
    tdnn_ptr[MOD3_TDNN3L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[1];    
    tdnn_ptr[MOD3_TDNN3L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN3L].update_his_res_layer_idx_arr[0] = MOD3_TDNN2_B;	    
    tdnn_ptr[MOD3_TDNN3L].res_update_info.start_frame = 1;
    tdnn_ptr[MOD3_TDNN3L].res_update_info.stride = 3; 

    input_layer_time_info_t tdnn3l_input_data[1] = {MOD3_TDNN2_B,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN3L].input_layer_time_info[0],tdnn3l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN3L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN3_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN3_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN3_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN3_A].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN3_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN3_A].relu_en = false; 
    tdnn_ptr[MOD3_TDNN3_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;     
    tdnn_ptr[MOD3_TDNN3_A].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn3a_input_data[1] = {MOD3_TDNN3L,2,0,1,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN3_A].input_layer_time_info[0],tdnn3a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN3_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN3_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN3_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN3_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN3_B].tdnn_calc_frame_num = 1;
    tdnn_ptr[MOD3_TDNN3_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN3_B].relu_en = true; 
    tdnn_ptr[MOD3_TDNN3_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;     
    tdnn_ptr[MOD3_TDNN3_B].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn3b_input_data[1] = {MOD3_TDNN3_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN3_B].input_layer_time_info[0],tdnn3b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN3_B].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN4L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN4L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN4L].resdata_num = 5;
    tdnn_ptr[MOD3_TDNN4L].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN4L].bias_en = true;
    tdnn_ptr[MOD3_TDNN4L].relu_en = false;      
    tdnn_ptr[MOD3_TDNN4L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN4L].update_his_res_layer_idx_arr[0] = MOD3_TDNN3_B;	    
    tdnn_ptr[MOD3_TDNN4L].res_update_info.start_frame = 2;
    tdnn_ptr[MOD3_TDNN4L].res_update_info.stride = 3; 
    tdnn_ptr[MOD3_TDNN4L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[2];    

	input_layer_time_info_t tdnn4l_input_data[1] = {MOD3_TDNN3_B,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN4L].input_layer_time_info[0],tdnn4l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN4L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN4_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN4_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN4_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN4_A].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN4_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN4_A].relu_en = false;    
    tdnn_ptr[MOD3_TDNN4_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;     
    tdnn_ptr[MOD3_TDNN4_A].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn4a_input_data[1] = {MOD3_TDNN4L,2,0,1,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN4_A].input_layer_time_info[0],tdnn4a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN4_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN4_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN4_B].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN4_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN4_B].tdnn_calc_frame_num = 1;
    tdnn_ptr[MOD3_TDNN4_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN4_B].relu_en = true;    
    tdnn_ptr[MOD3_TDNN4_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;     
    tdnn_ptr[MOD3_TDNN4_B].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn4b_input_data[1] = {MOD3_TDNN4_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN4_B].input_layer_time_info[0],tdnn4b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN4_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN5L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN5L].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN5L].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN5L].tdnn_calc_frame_num = 1;
    tdnn_ptr[MOD3_TDNN5L].bias_en = true;
    tdnn_ptr[MOD3_TDNN5L].relu_en = false;   
    tdnn_ptr[MOD3_TDNN5L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;   
    tdnn_ptr[MOD3_TDNN5L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN5L].update_his_res_layer_idx_arr[0] = MOD3_TDNN4_B;
	input_layer_time_info_t tdnn5l_input_data[1] = {MOD3_TDNN4_B,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN5L].input_layer_time_info[0],tdnn5l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN5L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN5_A].input_layer_time_info_num = 2;
    tdnn_ptr[MOD3_TDNN5_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN5_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN5_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN5_A].relu_en = false;  
    tdnn_ptr[MOD3_TDNN5_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;        
    tdnn_ptr[MOD3_TDNN5_A].update_his_res_layer_idx_nums = 2;
    tdnn_ptr[MOD3_TDNN5_A].update_his_res_layer_idx_arr[0] = MOD3_TDNN5L;
    tdnn_ptr[MOD3_TDNN5_A].update_his_res_layer_idx_arr[1] = MOD3_TDNN3L;
    tdnn_ptr[MOD3_TDNN5_A].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn5a_input_data[2] = {
    {MOD3_TDNN5L,1,0,0,0,false,0,0,false,0,0,true,1,0},\
    {MOD3_TDNN3L,1,0,0,0,false,0,0,true,1,0,true,3,1}};
    memcpy(tdnn_ptr[MOD3_TDNN5_A].input_layer_time_info,tdnn5a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN5_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN5_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN5_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN5_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN5_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN5_B].relu_en = true;  
    tdnn_ptr[MOD3_TDNN5_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;        
    tdnn_ptr[MOD3_TDNN5_B].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[MOD3_TDNN5_B].tdnn_calc_frame_num = 1;
	input_layer_time_info_t tdnn5b_input_data[1] = {MOD3_TDNN5_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(tdnn_ptr[MOD3_TDNN5_B].input_layer_time_info,tdnn5b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN5_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN6L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN6L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN6L].resdata_num = 6;
    tdnn_ptr[MOD3_TDNN6L].bias_en = true;
    tdnn_ptr[MOD3_TDNN6L].relu_en = false;      
    tdnn_ptr[MOD3_TDNN6L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN6L].update_his_res_layer_idx_arr[0] = MOD3_TDNN5_B;    
    tdnn_ptr[MOD3_TDNN6L].res_update_info.start_frame = 0;
    tdnn_ptr[MOD3_TDNN6L].res_update_info.stride = 1; 
    tdnn_ptr[MOD3_TDNN6L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[1];    

    tdnn_ptr[MOD3_TDNN6L].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn6l_input_data[1] = {MOD3_TDNN5_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN6L].input_layer_time_info[0],tdnn6l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN6L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN6_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN6_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN6_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN6_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN6_A].relu_en = false; 
    
    tdnn_ptr[MOD3_TDNN6_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;          
    tdnn_ptr[MOD3_TDNN6_A].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[MOD3_TDNN6_A].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn6a_input_data[1] = {MOD3_TDNN6L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN6_A].input_layer_time_info[0],tdnn6a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN6_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN6_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN6_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN6_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN6_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN6_B].relu_en = true; 
    
    tdnn_ptr[MOD3_TDNN6_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;          
    tdnn_ptr[MOD3_TDNN6_B].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[MOD3_TDNN6_B].tdnn_calc_frame_num = 1;
	input_layer_time_info_t tdnn6b_input_data[1] = {MOD3_TDNN6_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN6_B].input_layer_time_info[0],tdnn6b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN6_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN7L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN7L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN7L].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN7L].bias_en = true;
    tdnn_ptr[MOD3_TDNN7L].relu_en = false;  
    tdnn_ptr[MOD3_TDNN7L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;    
    tdnn_ptr[MOD3_TDNN7L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN7L].update_his_res_layer_idx_arr[0] = MOD3_TDNN6_B;
    tdnn_ptr[MOD3_TDNN7L].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn7l_input_data[1] = {MOD3_TDNN6_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN7L].input_layer_time_info[0],tdnn7l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN7L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN7_A].input_layer_time_info_num = 4;
    tdnn_ptr[MOD3_TDNN7_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN7_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN7_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN7_A].relu_en = false;     
    tdnn_ptr[MOD3_TDNN7_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;          
    tdnn_ptr[MOD3_TDNN7_A].update_his_res_layer_idx_nums = 2;
    tdnn_ptr[MOD3_TDNN7_A].update_his_res_layer_idx_arr[0] = MOD3_TDNN2L;
    tdnn_ptr[MOD3_TDNN7_A].update_his_res_layer_idx_arr[1] = MOD3_TDNN7L;
    tdnn_ptr[MOD3_TDNN7_A].tdnn_calc_frame_num = 5;
	input_layer_time_info_t tdnn7a_input_data[4] = { 
    {MOD3_TDNN7L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {MOD3_TDNN6L,1,0,0,0,false,1,0,true,1,4,true,1,0} ,\
    {MOD3_TDNN4L,1,0,0,0,false,0,0,true,1,2,true,3,2} ,\
    {MOD3_TDNN2L,1,0,0,0,false,0,0,true,1,0,true,3,0} };
    memcpy(tdnn_ptr[MOD3_TDNN7_A].input_layer_time_info,tdnn7a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN7_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN7_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN7_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN7_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN7_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN7_B].relu_en = true;     
    tdnn_ptr[MOD3_TDNN7_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;          
    tdnn_ptr[MOD3_TDNN7_B].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[MOD3_TDNN7_B].tdnn_calc_frame_num = 1;
	input_layer_time_info_t tdnn7b_input_data[1] = { MOD3_TDNN7_A,1,0,0,0,false,0,0,false,0,0,true,1,0 };
    memcpy(tdnn_ptr[MOD3_TDNN7_B].input_layer_time_info,tdnn7b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN7_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN8L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN8L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN8L].resdata_num = 4;
    tdnn_ptr[MOD3_TDNN8L].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN8L].bias_en = true;
    tdnn_ptr[MOD3_TDNN8L].relu_en = false;     
    tdnn_ptr[MOD3_TDNN8L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[MOD3_TDNN8L].update_his_res_layer_idx_arr[0] = MOD3_TDNN7_B;    
    tdnn_ptr[MOD3_TDNN8L].res_update_info.start_frame = 0;
    tdnn_ptr[MOD3_TDNN8L].res_update_info.stride = 1;  
    tdnn_ptr[MOD3_TDNN8L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[0];    

	input_layer_time_info_t tdnn8l_input_data[1] = {MOD3_TDNN7_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN8L].input_layer_time_info[0],tdnn8l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN8L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN8_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN8_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN8_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN8_A].tdnn_calc_frame_num = 2;  
    tdnn_ptr[MOD3_TDNN8_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN8_A].relu_en = false;  
    tdnn_ptr[MOD3_TDNN8_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;    
    tdnn_ptr[MOD3_TDNN8_A].update_his_res_layer_idx_nums = 0;  
	input_layer_time_info_t tdnn8a_input_data[1] = {MOD3_TDNN8L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN8_A].input_layer_time_info[0],tdnn8a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN8_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN8_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN8_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN8_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN8_B].tdnn_calc_frame_num = 1;  
    tdnn_ptr[MOD3_TDNN8_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN8_B].relu_en = true;  
    tdnn_ptr[MOD3_TDNN8_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;    
    tdnn_ptr[MOD3_TDNN8_B].update_his_res_layer_idx_nums = 0;  
	input_layer_time_info_t tdnn8b_input_data[1] = {MOD3_TDNN8_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN8_B].input_layer_time_info[0],tdnn8b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN8_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN9L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN9L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN9L].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN9L].tdnn_calc_frame_num = 2;
    tdnn_ptr[MOD3_TDNN9L].bias_en = true;
    tdnn_ptr[MOD3_TDNN9L].relu_en = false;  
    tdnn_ptr[MOD3_TDNN9L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;                  
    tdnn_ptr[MOD3_TDNN9L].update_his_res_layer_idx_nums = 1;    
    tdnn_ptr[MOD3_TDNN9L].update_his_res_layer_idx_arr[0] = MOD3_TDNN8_B;
	input_layer_time_info_t tdnn9l_input_data[1] = {MOD3_TDNN8_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN9L].input_layer_time_info[0],tdnn9l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN9L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN9_A].input_layer_time_info_num = 4;
    tdnn_ptr[MOD3_TDNN9_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN9_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN9_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN9_A].relu_en = false; 
    tdnn_ptr[MOD3_TDNN9_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;        
    tdnn_ptr[MOD3_TDNN9_A].update_his_res_layer_idx_nums = 2;    
    tdnn_ptr[MOD3_TDNN9_A].update_his_res_layer_idx_arr[0] = MOD3_TDNN4L;
    tdnn_ptr[MOD3_TDNN9_A].update_his_res_layer_idx_arr[1] = MOD3_TDNN9L;
    tdnn_ptr[MOD3_TDNN9_A].tdnn_calc_frame_num = 5;    
	input_layer_time_info_t tdnn9a_input_data[4] = { 
    {MOD3_TDNN9L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {MOD3_TDNN8L,1,0,0,0,false,1,0,true,1,2,true,1,0} ,\
    {MOD3_TDNN6L,1,0,0,0,false,1,0,true,1,2,true,1,0} ,\
    {MOD3_TDNN4L,1,0,0,0,false,0,0,true,1,0,true,3,2} };
    memcpy(tdnn_ptr[MOD3_TDNN9_A].input_layer_time_info,tdnn9a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN9_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN9_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN9_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN9_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN9_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN9_B].relu_en = true; 
    tdnn_ptr[MOD3_TDNN9_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;        
    tdnn_ptr[MOD3_TDNN9_B].update_his_res_layer_idx_nums = 0;    
    tdnn_ptr[MOD3_TDNN9_B].tdnn_calc_frame_num = 1;    
	input_layer_time_info_t tdnn9b_input_data[1] = { MOD3_TDNN9_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(tdnn_ptr[MOD3_TDNN9_B].input_layer_time_info,tdnn9b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN9_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN10L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN10L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN10L].resdata_num = 2;
	tdnn_ptr[MOD3_TDNN10L].bias_en = true;
    tdnn_ptr[MOD3_TDNN10L].relu_en = false;
    tdnn_ptr[MOD3_TDNN10L].update_his_res_layer_idx_nums = 1;  
    tdnn_ptr[MOD3_TDNN10L].update_his_res_layer_idx_arr[0] = MOD3_TDNN9_B;
    tdnn_ptr[MOD3_TDNN10L].tdnn_calc_frame_num = 2;   
    tdnn_ptr[MOD3_TDNN10L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[2];       
    tdnn_ptr[MOD3_TDNN10L].res_update_info.start_frame = 0;
    tdnn_ptr[MOD3_TDNN10L].res_update_info.stride = 1;        
	input_layer_time_info_t tdnn10l_input_data[1] = {MOD3_TDNN9_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN10L].input_layer_time_info[0],tdnn10l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN10L].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN10_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN10_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN10_A].resdata_num = 0;
	tdnn_ptr[MOD3_TDNN10_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN10_A].relu_en = false; 
    tdnn_ptr[MOD3_TDNN10_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;      
    tdnn_ptr[MOD3_TDNN10_A].update_his_res_layer_idx_nums = 0;  
    tdnn_ptr[MOD3_TDNN10_A].tdnn_calc_frame_num = 2;      
	input_layer_time_info_t tdnn10a_input_data[1] = {MOD3_TDNN10L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN10_A].input_layer_time_info[0],tdnn10a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN10_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_TDNN10_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN10_B].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN10_B].resdata_num = 0;
	tdnn_ptr[MOD3_TDNN10_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN10_B].relu_en = true; 
    tdnn_ptr[MOD3_TDNN10_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;      
    tdnn_ptr[MOD3_TDNN10_B].update_his_res_layer_idx_nums = 0;  
    tdnn_ptr[MOD3_TDNN10_B].tdnn_calc_frame_num = 1;      
	input_layer_time_info_t tdnn10b_input_data[1] = {MOD3_TDNN10_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN10_B].input_layer_time_info[0],tdnn10b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN10_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN11L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN11L].hisdata_num = 1;
    tdnn_ptr[MOD3_TDNN11L].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN11L].bias_en = true;
    tdnn_ptr[MOD3_TDNN11L].relu_en = false;  
    tdnn_ptr[MOD3_TDNN11L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;          
    tdnn_ptr[MOD3_TDNN11L].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[MOD3_TDNN11L].update_his_res_layer_idx_arr[0] = MOD3_TDNN10_B; 
    tdnn_ptr[MOD3_TDNN11L].tdnn_calc_frame_num = 2;     
	input_layer_time_info_t tdnn11l_input_data[1] = {MOD3_TDNN10_B,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_TDNN11L].input_layer_time_info[0],tdnn11l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN11L].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN11_A].input_layer_time_info_num = 4;
    tdnn_ptr[MOD3_TDNN11_A].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN11_A].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN11_A].bias_en = true;
    tdnn_ptr[MOD3_TDNN11_A].relu_en = false;  
    tdnn_ptr[MOD3_TDNN11_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;           
    tdnn_ptr[MOD3_TDNN11_A].update_his_res_layer_idx_nums = 4; 
    tdnn_ptr[MOD3_TDNN11_A].update_his_res_layer_idx_arr[0] = MOD3_TDNN6L; 
    tdnn_ptr[MOD3_TDNN11_A].update_his_res_layer_idx_arr[1] = MOD3_TDNN8L; 
    tdnn_ptr[MOD3_TDNN11_A].update_his_res_layer_idx_arr[2] = MOD3_TDNN10L; 
    tdnn_ptr[MOD3_TDNN11_A].update_his_res_layer_idx_arr[3] = MOD3_TDNN11L; 
    tdnn_ptr[MOD3_TDNN11_A].tdnn_calc_frame_num = 5;       
	input_layer_time_info_t tdnn11a_input_data[4] = { 
    {MOD3_TDNN11L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {MOD3_TDNN10L,1,0,0,0,false,1,0,true,1,0,true,1,0} ,\
    {MOD3_TDNN8L,1,0,0,0,false,1,0,true,1,0,true,1,0} ,\
    {MOD3_TDNN6L,1,0,0,0,false,1,0,true,1,0,true,1,0} };
    memcpy(tdnn_ptr[MOD3_TDNN11_A].input_layer_time_info,tdnn11a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN11_A].input_layer_time_info_num);


    tdnn_ptr[MOD3_TDNN11_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_TDNN11_B].hisdata_num = 0;
    tdnn_ptr[MOD3_TDNN11_B].resdata_num = 0;
    tdnn_ptr[MOD3_TDNN11_B].bias_en = true;
    tdnn_ptr[MOD3_TDNN11_B].relu_en = true;  
    tdnn_ptr[MOD3_TDNN11_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;           
    tdnn_ptr[MOD3_TDNN11_B].update_his_res_layer_idx_nums = 0; 
    tdnn_ptr[MOD3_TDNN11_B].tdnn_calc_frame_num = 1;       
	input_layer_time_info_t tdnn11b_input_data[1] = {MOD3_TDNN11_A,1,0,0,0,false,0,0,false,0,0,true,1,0 };
    memcpy(tdnn_ptr[MOD3_TDNN11_B].input_layer_time_info,tdnn11b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_TDNN11_B].input_layer_time_info_num);


    tdnn_ptr[MOD3_PREFINAL_L].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_PREFINAL_L].hisdata_num = 0;
    tdnn_ptr[MOD3_PREFINAL_L].resdata_num = 0;
    tdnn_ptr[MOD3_PREFINAL_L].bias_en = true;
    tdnn_ptr[MOD3_PREFINAL_L].relu_en = false;   
    tdnn_ptr[MOD3_PREFINAL_L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;    
    tdnn_ptr[MOD3_PREFINAL_L].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[MOD3_PREFINAL_L].update_his_res_layer_idx_arr[0] = MOD3_TDNN11_B; 
    tdnn_ptr[MOD3_PREFINAL_L].tdnn_calc_frame_num = 1;
	input_layer_time_info_t prefinal_l_input_data[1] = {MOD3_TDNN11_B,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_PREFINAL_L].input_layer_time_info[0],prefinal_l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_PREFINAL_L].input_layer_time_info_num);

    tdnn_ptr[MOD3_PREFINAL_XENT].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_PREFINAL_XENT].hisdata_num = 0;
    tdnn_ptr[MOD3_PREFINAL_XENT].resdata_num = 0;  
    tdnn_ptr[MOD3_PREFINAL_XENT].bias_en = true;
    tdnn_ptr[MOD3_PREFINAL_XENT].relu_en = true; 
    tdnn_ptr[MOD3_PREFINAL_XENT].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;                 
    tdnn_ptr[MOD3_PREFINAL_XENT].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[MOD3_PREFINAL_XENT].update_his_res_layer_idx_arr[0] = MOD3_PREFINAL_L;     
    tdnn_ptr[MOD3_PREFINAL_XENT].tdnn_calc_frame_num = 1; 
	input_layer_time_info_t prefinal_xent_input_data[1] = {MOD3_PREFINAL_L,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_PREFINAL_XENT].input_layer_time_info[0],prefinal_xent_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_PREFINAL_XENT].input_layer_time_info_num);

    tdnn_ptr[MOD3_OUTPUT_XENT_A].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_OUTPUT_XENT_A].hisdata_num = 0;
    tdnn_ptr[MOD3_OUTPUT_XENT_A].resdata_num = 0; 
    tdnn_ptr[MOD3_OUTPUT_XENT_A].bias_en = true;
    tdnn_ptr[MOD3_OUTPUT_XENT_A].relu_en = false; 
    tdnn_ptr[MOD3_OUTPUT_XENT_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;      
    tdnn_ptr[MOD3_OUTPUT_XENT_A].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[MOD3_OUTPUT_XENT_A].update_his_res_layer_idx_arr[0] = MOD3_PREFINAL_XENT;      
    tdnn_ptr[MOD3_OUTPUT_XENT_A].tdnn_calc_frame_num = 1;      
	input_layer_time_info_t output_xent_a_input_data[1] = {MOD3_PREFINAL_XENT,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_OUTPUT_XENT_A].input_layer_time_info[0],output_xent_a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_OUTPUT_XENT_A].input_layer_time_info_num);

    tdnn_ptr[MOD3_OUTPUT_XENT_B].input_layer_time_info_num = 1;
    tdnn_ptr[MOD3_OUTPUT_XENT_B].hisdata_num = 0;
    tdnn_ptr[MOD3_OUTPUT_XENT_B].resdata_num = 0; 
    tdnn_ptr[MOD3_OUTPUT_XENT_B].bias_en = true;
    tdnn_ptr[MOD3_OUTPUT_XENT_B].relu_en = false;  
    tdnn_ptr[MOD3_OUTPUT_XENT_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;            
    tdnn_ptr[MOD3_OUTPUT_XENT_B].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[MOD3_OUTPUT_XENT_B].update_his_res_layer_idx_arr[0] = MOD3_OUTPUT_XENT_A;       
    tdnn_ptr[MOD3_OUTPUT_XENT_B].tdnn_calc_frame_num = 1;   
	input_layer_time_info_t output_xent_b_input_data[1] = {MOD3_OUTPUT_XENT_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[MOD3_OUTPUT_XENT_B].input_layer_time_info[0],output_xent_b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[MOD3_OUTPUT_XENT_B].input_layer_time_info_num);

    return true;
}

/**
 * @brief mod2 mod4 mod5格式的模型，层信息初始化
 * 
 * @param tdnn_ptr TDNN 结构体指针
 * @param model_type 模型类型，MOD3
 * @param dnn_sys_param  dnn系统指针
 * @return bool true：成功；false 失败
 */
bool mod2_mod4_mod5_layer_info_init(TdnnCalcParamTypedef* tdnn_ptr,ModelType_t model_type,DnnSysParamTypedef *dnn_sys_param)
{
    tdnn_ptr[CNNFCOUT].input_layer_time_info_num = 0;
    tdnn_ptr[CNNFCOUT].hisdata_num = 2;
    tdnn_ptr[CNNFCOUT].resdata_num = 0;
    tdnn_ptr[CNNFCOUT].in_dim = 60;
    tdnn_ptr[CNNFCOUT].in_seg_num = 1;
    tdnn_ptr[CNNFCOUT].in_seg_dim = 60;
    tdnn_ptr[CNNFCOUT].tdnn_calc_frame_num = 3;
    tdnn_ptr[CNNFCOUT].tdnn_his_data_frame_size = 64;
    tdnn_ptr[CNNFCOUT].update_his_res_layer_idx_nums = 0;
    //tdnn_ptr[CNNFCOUT].cur_calc_para_frame = TDNN_PARA_FRAME;  
    tdnn_ptr[CNNFCOUT].dnn_load_model_param.w_bitwidth = DNN_DATA_BITWIDTH_8BIT;
    if(model_type == MOD4 || model_type == MOD5) 
    {
        tdnn_ptr[CNNFCOUT].dnn_load_model_param.w_bitwidth = DNN_DATA_BITWIDTH_4BIT;
    }
    tdnn_ptr[CNNFCOUT].addr_cur_outdata_ptr = dnn_sys_param->addr_out_vector_buf2_sram;

    tdnn_ptr[TDNN1].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN1].hisdata_num = 1;
    tdnn_ptr[TDNN1].resdata_num = 0;
    tdnn_ptr[TDNN1].tdnn_calc_frame_num = 3;
    tdnn_ptr[TDNN1].bias_en = true;
    tdnn_ptr[TDNN1].relu_en = true;
    tdnn_ptr[TDNN1].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;

    tdnn_ptr[TDNN1].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN1].update_his_res_layer_idx_arr[0] = CNNFCOUT;	
	input_layer_time_info_t tdnn1_input_data[1] = {CNNFCOUT,3,-1,0,1,true,1,0,false,0,0,true,1,0};
    memcpy(tdnn_ptr[TDNN1].input_layer_time_info,tdnn1_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN1].input_layer_time_info_num);

    tdnn_ptr[TDNN2L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN2L].hisdata_num = 2;
    tdnn_ptr[TDNN2L].resdata_num = 3;
    tdnn_ptr[TDNN2L].tdnn_calc_frame_num = 2;

    tdnn_ptr[TDNN2L].bias_en = true;
    tdnn_ptr[TDNN2L].relu_en = false;   
    tdnn_ptr[TDNN2L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[0]; 
    tdnn_ptr[TDNN2L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN2L].update_his_res_layer_idx_arr[0] = TDNN1;	
    tdnn_ptr[TDNN2L].res_update_info.start_frame = 0;
    tdnn_ptr[TDNN2L].res_update_info.stride = 3; 

	input_layer_time_info_t tdnn2l_input_data[1] = {TDNN1,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN2L].input_layer_time_info[0],tdnn2l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN2L].input_layer_time_info_num);

    tdnn_ptr[TDNN2].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN2].hisdata_num = 1;
    tdnn_ptr[TDNN2].resdata_num = 0;
    tdnn_ptr[TDNN2].tdnn_calc_frame_num = 3;
    tdnn_ptr[TDNN2].bias_en = true;
    tdnn_ptr[TDNN2].relu_en = true;        
    tdnn_ptr[TDNN2].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;
    tdnn_ptr[TDNN2].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn2_input_data[1] = {TDNN2L,3,-1,0,1,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN2].input_layer_time_info[0],tdnn2_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN2].input_layer_time_info_num);

    tdnn_ptr[TDNN3L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN3L].hisdata_num = 1;
    tdnn_ptr[TDNN3L].resdata_num = 1;
    tdnn_ptr[TDNN3L].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN3L].bias_en = true;
    tdnn_ptr[TDNN3L].relu_en = false;     
    tdnn_ptr[TDNN3L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[1];    
    tdnn_ptr[TDNN3L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN3L].update_his_res_layer_idx_arr[0] = TDNN2;	    
    tdnn_ptr[TDNN3L].res_update_info.start_frame = 1;
    tdnn_ptr[TDNN3L].res_update_info.stride = 3; 

    input_layer_time_info_t tdnn3l_input_data[1] = {TDNN2,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN3L].input_layer_time_info[0],tdnn3l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN3L].input_layer_time_info_num);

    tdnn_ptr[TDNN3].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN3].hisdata_num = 1;
    tdnn_ptr[TDNN3].resdata_num = 0;
    tdnn_ptr[TDNN3].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN3].bias_en = true;
    tdnn_ptr[TDNN3].relu_en = true; 
    tdnn_ptr[TDNN3].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;     
    tdnn_ptr[TDNN3].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn3_input_data[1] = {TDNN3L,2,0,1,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN3].input_layer_time_info[0],tdnn3_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN3].input_layer_time_info_num);

    tdnn_ptr[TDNN4L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN4L].hisdata_num = 1;
    tdnn_ptr[TDNN4L].resdata_num = 5;
    tdnn_ptr[TDNN4L].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN4L].bias_en = true;
    tdnn_ptr[TDNN4L].relu_en = false;      
    tdnn_ptr[TDNN4L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN4L].update_his_res_layer_idx_arr[0] = TDNN3;	    
    tdnn_ptr[TDNN4L].res_update_info.start_frame = 2;
    tdnn_ptr[TDNN4L].res_update_info.stride = 3; 
    tdnn_ptr[TDNN4L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[2];    

	input_layer_time_info_t tdnn4l_input_data[1] = {TDNN3,2,-1,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN4L].input_layer_time_info[0],tdnn4l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN4L].input_layer_time_info_num);

    tdnn_ptr[TDNN4].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN4].hisdata_num = 0;
    tdnn_ptr[TDNN4].resdata_num = 0;
    tdnn_ptr[TDNN4].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN4].bias_en = true;
    tdnn_ptr[TDNN4].relu_en = true;    
    tdnn_ptr[TDNN4].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;     
    tdnn_ptr[TDNN4].update_his_res_layer_idx_nums = 0;
	input_layer_time_info_t tdnn4_input_data[1] = {TDNN4L,2,0,1,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN4].input_layer_time_info[0],tdnn4_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN4].input_layer_time_info_num);

    tdnn_ptr[TDNN5L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN5L].hisdata_num = 0;
    tdnn_ptr[TDNN5L].resdata_num = 0;
    tdnn_ptr[TDNN5L].tdnn_calc_frame_num = 1;
    tdnn_ptr[TDNN5L].bias_en = true;
    tdnn_ptr[TDNN5L].relu_en = false;   
    tdnn_ptr[TDNN5L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;   
    tdnn_ptr[TDNN5L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN5L].update_his_res_layer_idx_arr[0] = TDNN4;
	input_layer_time_info_t tdnn5l_input_data[1] = {TDNN4,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN5L].input_layer_time_info[0],tdnn5l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN5L].input_layer_time_info_num);

    tdnn_ptr[TDNN5].input_layer_time_info_num = 2;
    tdnn_ptr[TDNN5].hisdata_num = 1;
    tdnn_ptr[TDNN5].resdata_num = 0;
    tdnn_ptr[TDNN5].bias_en = true;
    tdnn_ptr[TDNN5].relu_en = true;  
    tdnn_ptr[TDNN5].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;        
    tdnn_ptr[TDNN5].update_his_res_layer_idx_nums = 2;
    tdnn_ptr[TDNN5].update_his_res_layer_idx_arr[0] = TDNN5L;
    tdnn_ptr[TDNN5].update_his_res_layer_idx_arr[1] = TDNN3L;
    tdnn_ptr[TDNN5].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn5_input_data[2] = {
    {TDNN5L,1,0,0,0,false,0,0,false,0,0,true,1,0},\
    {TDNN3L,1,0,0,0,false,0,0,true,1,0,true,3,1}};
    memcpy(tdnn_ptr[TDNN5].input_layer_time_info,tdnn5_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN5].input_layer_time_info_num);

    tdnn_ptr[TDNN6L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN6L].hisdata_num = 1;
    tdnn_ptr[TDNN6L].resdata_num = 6;
    tdnn_ptr[TDNN6L].bias_en = true;
    tdnn_ptr[TDNN6L].relu_en = false;      
    tdnn_ptr[TDNN6L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN6L].update_his_res_layer_idx_arr[0] = TDNN5;    
    tdnn_ptr[TDNN6L].res_update_info.start_frame = 0;
    tdnn_ptr[TDNN6L].res_update_info.stride = 1; 
    tdnn_ptr[TDNN6L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[1];    

    tdnn_ptr[TDNN6L].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn6l_input_data[1] = {TDNN5,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN6L].input_layer_time_info[0],tdnn6l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN6L].input_layer_time_info_num);

    tdnn_ptr[TDNN6].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN6].hisdata_num = 1;
    tdnn_ptr[TDNN6].resdata_num = 0;
    tdnn_ptr[TDNN6].bias_en = true;
    tdnn_ptr[TDNN6].relu_en = true; 
    
    tdnn_ptr[TDNN6].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;          
    tdnn_ptr[TDNN6].update_his_res_layer_idx_nums = 0;
    tdnn_ptr[TDNN6].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn6_input_data[1] = {TDNN6L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN6].input_layer_time_info[0],tdnn6_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN6].input_layer_time_info_num);

    tdnn_ptr[TDNN7L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN7L].hisdata_num = 1;
    tdnn_ptr[TDNN7L].resdata_num = 0;
    tdnn_ptr[TDNN7L].bias_en = true;
    tdnn_ptr[TDNN7L].relu_en = false;  
    tdnn_ptr[TDNN7L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;    
    tdnn_ptr[TDNN7L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN7L].update_his_res_layer_idx_arr[0] = TDNN6;
    tdnn_ptr[TDNN7L].tdnn_calc_frame_num = 2;
	input_layer_time_info_t tdnn7l_input_data[1] = {TDNN6,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN7L].input_layer_time_info[0],tdnn7l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN7L].input_layer_time_info_num);

    tdnn_ptr[TDNN7].input_layer_time_info_num = 4;
    tdnn_ptr[TDNN7].hisdata_num = 1;
    tdnn_ptr[TDNN7].resdata_num = 0;
    tdnn_ptr[TDNN7].bias_en = true;
    tdnn_ptr[TDNN7].relu_en = true;     
    tdnn_ptr[TDNN7].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;          
    tdnn_ptr[TDNN7].update_his_res_layer_idx_nums = 2;
    tdnn_ptr[TDNN7].update_his_res_layer_idx_arr[0] = TDNN2L;
    tdnn_ptr[TDNN7].update_his_res_layer_idx_arr[1] = TDNN7L;
    tdnn_ptr[TDNN7].tdnn_calc_frame_num = 5;
	input_layer_time_info_t tdnn7_input_data[4] = { 
    {TDNN7L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {TDNN6L,1,0,0,0,false,1,0,true,1,4,true,1,0} ,\
    {TDNN4L,1,0,0,0,false,0,0,true,1,2,true,3,2} ,\
    {TDNN2L,1,0,0,0,false,0,0,true,1,0,true,3,0} };
    memcpy(tdnn_ptr[TDNN7].input_layer_time_info,tdnn7_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN7].input_layer_time_info_num);

    tdnn_ptr[TDNN8L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN8L].hisdata_num = 1;
    tdnn_ptr[TDNN8L].resdata_num = 4;
    tdnn_ptr[TDNN8L].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN8L].bias_en = true;
    tdnn_ptr[TDNN8L].relu_en = false;     
    tdnn_ptr[TDNN8L].update_his_res_layer_idx_nums = 1;
    tdnn_ptr[TDNN8L].update_his_res_layer_idx_arr[0] = TDNN7;    
    tdnn_ptr[TDNN8L].res_update_info.start_frame = 0;
    tdnn_ptr[TDNN8L].res_update_info.stride = 1;  
    tdnn_ptr[TDNN8L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[0];    

	input_layer_time_info_t tdnn8l_input_data[1] = {TDNN7,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN8L].input_layer_time_info[0],tdnn8l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN8L].input_layer_time_info_num);

    tdnn_ptr[TDNN8].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN8].hisdata_num = 1;
    tdnn_ptr[TDNN8].resdata_num = 0;
    tdnn_ptr[TDNN8].tdnn_calc_frame_num = 2;  
    tdnn_ptr[TDNN8].bias_en = true;
    tdnn_ptr[TDNN8].relu_en = true;  
    tdnn_ptr[TDNN8].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;    
    tdnn_ptr[TDNN8].update_his_res_layer_idx_nums = 0;  
	input_layer_time_info_t tdnn8_input_data[1] = {TDNN8L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN8].input_layer_time_info[0],tdnn8_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN8].input_layer_time_info_num);

    tdnn_ptr[TDNN9L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN9L].hisdata_num = 1;
    tdnn_ptr[TDNN9L].resdata_num = 0;
    tdnn_ptr[TDNN9L].tdnn_calc_frame_num = 2;
    tdnn_ptr[TDNN9L].bias_en = true;
    tdnn_ptr[TDNN9L].relu_en = false;  
    tdnn_ptr[TDNN9L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;                  
    tdnn_ptr[TDNN9L].update_his_res_layer_idx_nums = 1;    
    tdnn_ptr[TDNN9L].update_his_res_layer_idx_arr[0] = TDNN8;
	input_layer_time_info_t tdnn9l_input_data[1] = {TDNN8,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN9L].input_layer_time_info[0],tdnn9l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN9L].input_layer_time_info_num);

    tdnn_ptr[TDNN9].input_layer_time_info_num = 4;
    tdnn_ptr[TDNN9].hisdata_num = 1;
    tdnn_ptr[TDNN9].resdata_num = 0;
    tdnn_ptr[TDNN9].bias_en = true;
    tdnn_ptr[TDNN9].relu_en = true; 
    tdnn_ptr[TDNN9].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;        
    tdnn_ptr[TDNN9].update_his_res_layer_idx_nums = 2;    
    tdnn_ptr[TDNN9].update_his_res_layer_idx_arr[0] = TDNN4L;
    tdnn_ptr[TDNN9].update_his_res_layer_idx_arr[1] = TDNN9L;
    tdnn_ptr[TDNN9].tdnn_calc_frame_num = 5;    
	input_layer_time_info_t tdnn9_input_data[4] = { 
    {TDNN9L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {TDNN8L,1,0,0,0,false,1,0,true,1,2,true,1,0} ,\
    {TDNN6L,1,0,0,0,false,1,0,true,1,2,true,1,0} ,\
    {TDNN4L,1,0,0,0,false,0,0,true,1,0,true,3,2} };
    memcpy(tdnn_ptr[TDNN9].input_layer_time_info,tdnn9_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN9].input_layer_time_info_num);

    tdnn_ptr[TDNN10L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN10L].hisdata_num = 1;
    tdnn_ptr[TDNN10L].resdata_num = 2;
	tdnn_ptr[TDNN10L].bias_en = true;
    tdnn_ptr[TDNN10L].relu_en = false;
    tdnn_ptr[TDNN10L].update_his_res_layer_idx_nums = 1;  
    tdnn_ptr[TDNN10L].update_his_res_layer_idx_arr[0] = TDNN9;
    tdnn_ptr[TDNN10L].tdnn_calc_frame_num = 2;   
    tdnn_ptr[TDNN10L].addr_cur_outdata_ptr = dnn_sys_param->addr_resnet_buf[2];       
    tdnn_ptr[TDNN10L].res_update_info.start_frame = 0;
    tdnn_ptr[TDNN10L].res_update_info.stride = 1;        
	input_layer_time_info_t tdnn10l_input_data[1] = {TDNN9,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN10L].input_layer_time_info[0],tdnn10l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN10L].input_layer_time_info_num);

    tdnn_ptr[TDNN10].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN10].hisdata_num = 1;
    tdnn_ptr[TDNN10].resdata_num = 0;
	tdnn_ptr[TDNN10].bias_en = true;
    tdnn_ptr[TDNN10].relu_en = true; 
    tdnn_ptr[TDNN10].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;      
    tdnn_ptr[TDNN10].update_his_res_layer_idx_nums = 0;  
    tdnn_ptr[TDNN10].tdnn_calc_frame_num = 2;      
	input_layer_time_info_t tdnn10_input_data[1] = {TDNN10L,2,0,3,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN10].input_layer_time_info[0],tdnn10_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN10].input_layer_time_info_num);

    tdnn_ptr[TDNN11L].input_layer_time_info_num = 1;
    tdnn_ptr[TDNN11L].hisdata_num = 1;
    tdnn_ptr[TDNN11L].resdata_num = 0;
    tdnn_ptr[TDNN11L].bias_en = true;
    tdnn_ptr[TDNN11L].relu_en = false;  
    tdnn_ptr[TDNN11L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;          
    tdnn_ptr[TDNN11L].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[TDNN11L].update_his_res_layer_idx_arr[0] = TDNN10; 
    tdnn_ptr[TDNN11L].tdnn_calc_frame_num = 2;     
	input_layer_time_info_t tdnn11l_input_data[1] = {TDNN10,2,-3,0,0,true,1,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[TDNN11L].input_layer_time_info[0],tdnn11l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN11L].input_layer_time_info_num);


    tdnn_ptr[TDNN11].input_layer_time_info_num = 4;
    tdnn_ptr[TDNN11].hisdata_num = 0;
    tdnn_ptr[TDNN11].resdata_num = 0;
    tdnn_ptr[TDNN11].bias_en = true;
    tdnn_ptr[TDNN11].relu_en = true;  
    tdnn_ptr[TDNN11].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;           
    tdnn_ptr[TDNN11].update_his_res_layer_idx_nums = 4; 
    tdnn_ptr[TDNN11].update_his_res_layer_idx_arr[0] = TDNN6L; 
    tdnn_ptr[TDNN11].update_his_res_layer_idx_arr[1] = TDNN8L; 
    tdnn_ptr[TDNN11].update_his_res_layer_idx_arr[2] = TDNN10L; 
    tdnn_ptr[TDNN11].update_his_res_layer_idx_arr[3] = TDNN11L; 
    tdnn_ptr[TDNN11].tdnn_calc_frame_num = 5;       
	input_layer_time_info_t tdnn11_input_data[4] = { 
    {TDNN11L,2,0,3,0,true,1,0,false,0,0,true,1,0} ,\
    {TDNN10L,1,0,0,0,false,1,0,true,1,0,true,1,0} ,\
    {TDNN8L,1,0,0,0,false,1,0,true,1,0,true,1,0} ,\
    {TDNN6L,1,0,0,0,false,1,0,true,1,0,true,1,0} };
    memcpy(tdnn_ptr[TDNN11].input_layer_time_info,tdnn11_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[TDNN11].input_layer_time_info_num);

    tdnn_ptr[PREFINAL_L].input_layer_time_info_num = 1;
    tdnn_ptr[PREFINAL_L].hisdata_num = 0;
    tdnn_ptr[PREFINAL_L].resdata_num = 0;
    tdnn_ptr[PREFINAL_L].bias_en = true;
    tdnn_ptr[PREFINAL_L].relu_en = false;   
    tdnn_ptr[PREFINAL_L].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;    
    tdnn_ptr[PREFINAL_L].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[PREFINAL_L].update_his_res_layer_idx_arr[0] = TDNN11; 
    tdnn_ptr[PREFINAL_L].tdnn_calc_frame_num = 1;
	input_layer_time_info_t prefinal_l_input_data[1] = {TDNN11,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[PREFINAL_L].input_layer_time_info[0],prefinal_l_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[PREFINAL_L].input_layer_time_info_num);

    tdnn_ptr[PREFINAL_XENT].input_layer_time_info_num = 1;
    tdnn_ptr[PREFINAL_XENT].hisdata_num = 0;
    tdnn_ptr[PREFINAL_XENT].resdata_num = 0;  
    tdnn_ptr[PREFINAL_XENT].bias_en = true;
    tdnn_ptr[PREFINAL_XENT].relu_en = true; 
    tdnn_ptr[PREFINAL_XENT].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;                 
    tdnn_ptr[PREFINAL_XENT].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[PREFINAL_XENT].update_his_res_layer_idx_arr[0] = PREFINAL_L;     
    tdnn_ptr[PREFINAL_XENT].tdnn_calc_frame_num = 1; 
	input_layer_time_info_t prefinal_xent_input_data[1] = {PREFINAL_L,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[PREFINAL_XENT].input_layer_time_info[0],prefinal_xent_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[PREFINAL_XENT].input_layer_time_info_num);

    tdnn_ptr[OUTPUT_XENT_A].input_layer_time_info_num = 1;
    tdnn_ptr[OUTPUT_XENT_A].hisdata_num = 0;
    tdnn_ptr[OUTPUT_XENT_A].resdata_num = 0; 
    if(model_type == MOD4 ) 
    {
        tdnn_ptr[OUTPUT_XENT_A].bias_en = false;
    }
    if(model_type == MOD5 || model_type == MOD2) 
    {
        tdnn_ptr[OUTPUT_XENT_A].bias_en = true;
    }
    tdnn_ptr[OUTPUT_XENT_A].relu_en = false; 
    tdnn_ptr[OUTPUT_XENT_A].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt2_tcm;      
    tdnn_ptr[OUTPUT_XENT_A].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[OUTPUT_XENT_A].update_his_res_layer_idx_arr[0] = PREFINAL_XENT;      
    tdnn_ptr[OUTPUT_XENT_A].tdnn_calc_frame_num = 1;      
	input_layer_time_info_t output_xent_a_input_data[1] = {PREFINAL_XENT,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[OUTPUT_XENT_A].input_layer_time_info[0],output_xent_a_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[OUTPUT_XENT_A].input_layer_time_info_num);

    tdnn_ptr[OUTPUT_XENT_B].input_layer_time_info_num = 1;
    tdnn_ptr[OUTPUT_XENT_B].hisdata_num = 0;
    tdnn_ptr[OUTPUT_XENT_B].resdata_num = 0; 
    tdnn_ptr[OUTPUT_XENT_B].bias_en = true;
    tdnn_ptr[OUTPUT_XENT_B].relu_en = false;  
    tdnn_ptr[OUTPUT_XENT_B].addr_cur_outdata_ptr = dnn_sys_param->addr_cur_rslt1_tcm;            
    tdnn_ptr[OUTPUT_XENT_B].update_his_res_layer_idx_nums = 1; 
    tdnn_ptr[OUTPUT_XENT_B].update_his_res_layer_idx_arr[0] = OUTPUT_XENT_A;       
    tdnn_ptr[OUTPUT_XENT_B].tdnn_calc_frame_num = 1;   
	input_layer_time_info_t output_xent_b_input_data[1] = {OUTPUT_XENT_A,1,0,0,0,false,0,0,false,0,0,true,1,0};
    memcpy(&tdnn_ptr[OUTPUT_XENT_B].input_layer_time_info[0],output_xent_b_input_data,sizeof(input_layer_time_info_t)*tdnn_ptr[OUTPUT_XENT_B].input_layer_time_info_num);

    return true;
}

/**
 * @brief TDNN模型参数解析
 * 
 * @param dnn_task_pram_ptr DNN任务参数结构体
 * @return true:成功 flase:失败 
 */
bool tdnn_model_param_parse(DnnTaskParamTypedef *dnn_task_pram_ptr, ModelType_t model_type)
{
    uint32_t dsize_max = 0;
    uint32_t in_seg_dim_max = 0;
    uint32_t in_seg_num_max = 0;
    uint32_t calc_farme_max = 0;
    uint32_t offset_tmp = 0;
    uint32_t model_layer_size = 0; //每一层模型的大小
    uint32_t mode_addr = dnn_task_pram_ptr->addr_model_flash_start;
    CI_ASSERT(dnn_task_pram_ptr->addr_model_flash_start, "addr_model_flash_start NULL");
    CnnCalcParamTypedef *cnn_calc_param_ptr = dnn_task_pram_ptr->cnn_calc_param_ptr;
    CI_ASSERT(dnn_task_pram_ptr->cnn_calc_param_ptr, "err");
    DnnModuleParamTypedef *pDnnModuleParam = get_dnn_module_param();
    uint8_t fc_idx = dnn_task_pram_ptr->cnn_layer_number;
    CI_ASSERT(fc_idx, "err");
  
    /****读取dnn固件 头信息***/
    DnnModelHeaderParamTypedef dnn_model_head;
    memset(&dnn_model_head, 0, sizeof(DnnModelHeaderParamTypedef));
    flash_manage_read(&dnn_model_head, mode_addr, sizeof(dnn_model_head));
  
    /***读取ftdn固件信息并得到计算参数***/
    TdnnModuleParamTypedef ftnn_model_head;
	uint32_t model_head_size = 0;
    uint16_t valid_layer_num = 0;
    TdnnCalcParamTypedef *tdnn_ptr = dnn_task_pram_ptr->tdnn_calc_param_ptr;
    if(model_type != dnn_task_pram_ptr->asr_model_type)
    {
        // 先释放之前内存
        if(dnn_task_pram_ptr->tdnn_calc_param_ptr)
        {
            for (int i = 0; i < dnn_task_pram_ptr->tdnn_layer_number; i++)
            {
                if(tdnn_ptr[i].tdnn_his_data_sram_ptr) 
                {
                    bnpu_remote_free(tdnn_ptr[i].tdnn_his_data_sram_ptr);
                    tdnn_ptr[i].tdnn_his_data_sram_ptr = NULL;
                    tdnn_ptr[i].tdnn_layer_his_data_sram_size = 0;
                }
                if(tdnn_ptr[i].tdnn_res_data_sram_ptr)
                {
                    bnpu_remote_free(tdnn_ptr[i].tdnn_res_data_sram_ptr);
                    tdnn_ptr[i].tdnn_res_data_sram_ptr = NULL;
                    tdnn_ptr[i].tdnn_layer_res_data_sram_size = 0;
                }
            }
        }
    }
    dnn_task_pram_ptr->asr_model_type = model_type;
    if((model_type == MOD3) || (model_type == MOD4) ||(model_type == MOD5)) 
    {
        model_head_size = sizeof(TdnnModuleParamTypedef);
        
        mod3_mod4_mod5_read_flash_init_model_head(&ftnn_model_head,mode_addr + dnn_model_head.tdnn_offset,&valid_layer_num);
    } 
    else if(model_type == MOD2) 
    {
        model_head_size = 3*1024;
        mod2_read_flash_init_model_head(&ftnn_model_head,mode_addr + dnn_model_head.tdnn_offset,&valid_layer_num);
    } 
    else
    {
        CI_ASSERT(0,"model_type");
    }
    
	CI_ASSERT(valid_layer_num > 0 ,"valid_layer_num");
	dnn_task_pram_ptr->tdnn_layer_number = valid_layer_num + 1;
    DnnModuleParamTypedef* sgDnnModuleParam_ptr = get_dnn_module_param();

    
    if((!dnn_task_pram_ptr->tdnn_calc_param_ptr) || (dnn_task_pram_ptr->tdnn_layer_number > dnn_task_pram_ptr->tdnn_calc_param_num))
    {
        if(dnn_task_pram_ptr->tdnn_calc_param_ptr)
        {
            bnpu_remote_free(dnn_task_pram_ptr->tdnn_calc_param_ptr);
        }
        dnn_task_pram_ptr->tdnn_calc_param_ptr = (TdnnCalcParamTypedef*)ci_algbuf_malloc(sizeof(TdnnCalcParamTypedef) * dnn_task_pram_ptr->tdnn_layer_number);
        CI_ASSERT(dnn_task_pram_ptr->tdnn_calc_param_ptr, "tdnn_calc_param_ptr NULL");
        tdnn_ptr = dnn_task_pram_ptr->tdnn_calc_param_ptr;
        memset(tdnn_ptr, 0, sizeof(TdnnCalcParamTypedef) * dnn_task_pram_ptr->tdnn_layer_number);
        dnn_task_pram_ptr->tdnn_calc_param_num = dnn_task_pram_ptr->tdnn_layer_number;
    } 
    
    dnn_task_pram_ptr->output_layer_index = valid_layer_num;
    dnn_task_pram_ptr->last_his_res_layer_cmpt_out_nums = 0;
    if ((model_type == MOD2) || (model_type == MOD4) || (model_type == MOD5)) 
    {
        mod2_mod4_mod5_layer_info_init(tdnn_ptr,model_type,&sgDnnModuleParam_ptr->dnn_sys_param);
        dnn_task_pram_ptr->susample_start_index = TDNN4;
        dnn_task_pram_ptr->left_context = MOD2_MOD3_MOD4_MOD5_LEFT_CONTEXT ;
        dnn_task_pram_ptr->last_his_res_layer_index = TDNN11;
    } 
    else if (model_type == MOD3)
    {
        mod3_layer_info_init(tdnn_ptr,model_type,dnn_task_pram_ptr->tdnn_layer_number,&sgDnnModuleParam_ptr->dnn_sys_param);
        dnn_task_pram_ptr->susample_start_index = MOD3_TDNN4_A;
        dnn_task_pram_ptr->left_context = MOD2_MOD3_MOD4_MOD5_LEFT_CONTEXT ;
        dnn_task_pram_ptr->last_his_res_layer_index = MOD3_TDNN11_A;
    }
    else 
    {
        CI_ASSERT(0,"");
    }
    if((!tdnn_ptr[0].tdnn_his_data_sram_ptr) || (tdnn_ptr[0].hisdata_num*tdnn_ptr[0].tdnn_his_data_frame_size > tdnn_ptr[0].tdnn_layer_his_data_sram_size))
    {
        CI_ASSERT(tdnn_ptr[0].hisdata_num > 0,"");
        CI_ASSERT(tdnn_ptr[0].tdnn_his_data_frame_size > 0,"");
        if(tdnn_ptr[0].tdnn_his_data_sram_ptr)
        {
            bnpu_remote_free(tdnn_ptr[0].tdnn_his_data_sram_ptr);
        }
        tdnn_ptr[0].tdnn_his_data_sram_ptr = (uint8_t*)ci_algbuf_malloc(tdnn_ptr[0].hisdata_num*tdnn_ptr[0].tdnn_his_data_frame_size);
        CI_ASSERT(tdnn_ptr[0].tdnn_his_data_sram_ptr, "his_data NULL");
        tdnn_ptr[0].tdnn_layer_his_data_sram_size = tdnn_ptr[0].hisdata_num*tdnn_ptr[0].tdnn_his_data_frame_size;
    }
  
    tdnn_ptr[0].tdnn_layer_idx = 0;
    tdnn_ptr[0].in_dqt_mode = true;
    tdnn_ptr[0].out_dqt_mode = true;
    for (int i = 1; i < dnn_task_pram_ptr->tdnn_layer_number; i++)
    {

        tdnn_ptr[i].tdnn_layer_idx = i;
        tdnn_ptr[i].in_dqt_mode = true;
        tdnn_ptr[i].out_dqt_mode = true;

        tdnn_ptr[i].out_dim = ftnn_model_head.tdnn_layer_param[i - 1].layer_dim;
        tdnn_ptr[i].out_seg_num = ftnn_model_head.tdnn_layer_param[i - 1].layer_seg;
        tdnn_ptr[i].out_seg_dim = tdnn_ptr[i].out_dim / tdnn_ptr[i].out_seg_num;

        if (i == 1)
        {
            tdnn_ptr[i].in_dim = cnn_calc_param_ptr[fc_idx].out_channel * tdnn_ptr[i].tdnn_calc_frame_num;
            tdnn_ptr[i].in_seg_num = 1;
            tdnn_ptr[i].in_seg_dim = cnn_calc_param_ptr[fc_idx].out_channel;
            tdnn_ptr[i].dnn_load_model_param.load_model_layer_base_flash_addr = 
                mode_addr + dnn_model_head.tdnn_offset + model_head_size;
        }
        else
        {
            tdnn_ptr[i].in_dim = tdnn_ptr[i - 1].out_dim ;
            tdnn_ptr[i].in_seg_num = tdnn_ptr[i - 1].out_seg_num;
            tdnn_ptr[i].in_seg_dim = tdnn_ptr[i].in_dim / tdnn_ptr[i].in_seg_num;
            if(tdnn_ptr[i - 1].dnn_load_model_param.w_bitwidth == DNN_DATA_BITWIDTH_4BIT)
            {
                tdnn_ptr[i].dnn_load_model_param.load_model_layer_base_flash_addr = 
                    tdnn_ptr[i - 1].dnn_load_model_param.load_model_layer_base_flash_addr + 
                    tdnn_ptr[i - 1].dnn_load_model_param.dnn_layer_weight_src_size;
            }
            else if(tdnn_ptr[i - 1].dnn_load_model_param.w_bitwidth == DNN_DATA_BITWIDTH_8BIT)
            {
                tdnn_ptr[i].dnn_load_model_param.load_model_layer_base_flash_addr = 
                    tdnn_ptr[i - 1].dnn_load_model_param.load_model_layer_base_flash_addr + 
                    tdnn_ptr[i - 1].dnn_load_model_param.dnn_layer_weight_size;
            }
        }
        tdnn_ptr[i].stride_frame = ((i == dnn_task_pram_ptr->susample_start_index) ? TDNN_STRIDE_FRAME : 1); 
 
        tdnn_ptr[i].in_data_bitwidth = DNN_DATA_BITWIDTH_8BIT;
        tdnn_ptr[i].out_data_bitwidth = DNN_DATA_BITWIDTH_8BIT;

        if (tdnn_ptr[i].in_dqt_mode) //分段量化
        {
            if (tdnn_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
            {
                tdnn_ptr[i].tdnn_his_data_frame_size = (tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].out_data_bitwidth + sizeof(float)* sizeof(int8_t))*tdnn_ptr[i].out_seg_num ;
            }
            else if (tdnn_ptr[i].in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
            {
                tdnn_ptr[i].tdnn_his_data_frame_size = (tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].out_data_bitwidth + sizeof(float) * sizeof(int16_t))*tdnn_ptr[i].out_seg_num  ;
            }

            tdnn_ptr[i].in_vector_wsize = (tdnn_ptr[i].in_seg_dim*tdnn_ptr[i].in_data_bitwidth+sizeof(float))*tdnn_ptr[i].in_seg_num \
            *tdnn_ptr[i].tdnn_calc_frame_num + ((tdnn_ptr[i].bias_en?1:0)+(tdnn_ptr[i].relu_en?1:0))*sizeof(float);
            
            tdnn_ptr[i].in_vector_src_wsize = ((tdnn_ptr[i].in_seg_dim-4)/2 + 4*tdnn_ptr[i].in_data_bitwidth +sizeof(float))*tdnn_ptr[i].in_seg_num \
            *tdnn_ptr[i].tdnn_calc_frame_num + ((tdnn_ptr[i].bias_en?1:0)+(tdnn_ptr[i].relu_en?1:0))*sizeof(float);
        }
        else //固定量化
        {
            tdnn_ptr[i].tdnn_his_data_frame_size = tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].out_data_bitwidth*tdnn_ptr[i].out_seg_num ;
            // tdnn_ptr[i].in_vector_wsize 暂时未实现
        }
        tdnn_ptr[i].in_vector_dsize = tdnn_ptr[i - 1].tdnn_his_data_frame_size * tdnn_ptr[i].tdnn_calc_frame_num;
        if(((!tdnn_ptr[i].tdnn_his_data_sram_ptr) && (tdnn_ptr[i].hisdata_num*tdnn_ptr[i].tdnn_his_data_frame_size) )|| (tdnn_ptr[i].hisdata_num*tdnn_ptr[i].tdnn_his_data_frame_size > tdnn_ptr[i].tdnn_layer_his_data_sram_size))
        {
            CI_ASSERT(tdnn_ptr[i].tdnn_his_data_frame_size > 0 ,"");
            if(tdnn_ptr[i].tdnn_his_data_sram_ptr)
            {
                bnpu_remote_free(tdnn_ptr[i].tdnn_his_data_sram_ptr);
            }
            tdnn_ptr[i].tdnn_his_data_sram_ptr =  (int8_t *)ci_algbuf_malloc(tdnn_ptr[i].hisdata_num*tdnn_ptr[i].tdnn_his_data_frame_size);
            tdnn_ptr[i].tdnn_layer_his_data_sram_size = tdnn_ptr[i].hisdata_num*tdnn_ptr[i].tdnn_his_data_frame_size;
            CI_ASSERT(tdnn_ptr[i].tdnn_his_data_sram_ptr, "his_data NULL");
        }
        if(((!tdnn_ptr[i].tdnn_res_data_sram_ptr)&&(tdnn_ptr[i].resdata_num*tdnn_ptr[i].tdnn_his_data_frame_size)) || (tdnn_ptr[i].resdata_num*tdnn_ptr[i].tdnn_his_data_frame_size > tdnn_ptr[i].tdnn_layer_res_data_sram_size))
        {
            CI_ASSERT(tdnn_ptr[i].tdnn_his_data_frame_size > 0 ,"");
            if(tdnn_ptr[i].tdnn_res_data_sram_ptr) 
            {
                bnpu_remote_free(tdnn_ptr[i].tdnn_res_data_sram_ptr);
            }
            tdnn_ptr[i].tdnn_res_data_sram_ptr = (int8_t *)ci_algbuf_malloc(tdnn_ptr[i].resdata_num*tdnn_ptr[i].tdnn_his_data_frame_size);
            CI_ASSERT(tdnn_ptr[i].tdnn_res_data_sram_ptr, "res_data NULL");
            tdnn_ptr[i].tdnn_layer_res_data_sram_size = tdnn_ptr[i].resdata_num*tdnn_ptr[i].tdnn_his_data_frame_size;
        }
        tdnn_ptr[i].dnn_load_model_param.w_bitwidth = ftnn_model_head.is_4bit_model[i - 1]?DNN_W_BITWIDTH_4BIT:DNN_W_BITWIDTH_8BIT;
        //每层模型大小计算
        tdnn_ptr[i].dnn_load_model_param.dnn_layer_weight_size = tdnn_ptr[i].in_vector_wsize * tdnn_ptr[i].out_dim;
        tdnn_ptr[i].dnn_load_model_param.dnn_layer_weight_src_size = tdnn_ptr[i].in_vector_src_wsize * tdnn_ptr[i].out_dim;

        //计算每层模型搬运批次数与每批模型大小
        if (A_B_BUF_SIZE >= tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].in_vector_wsize) 
        {
            tdnn_ptr[i].dnn_load_model_param.load_one_batch_dim = tdnn_ptr[i].out_seg_dim;
            tdnn_ptr[i].dnn_load_model_param.load_batch_num = tdnn_ptr[i].out_seg_num;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size = tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].in_vector_wsize;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size = tdnn_ptr[i].out_seg_dim * tdnn_ptr[i].in_vector_src_wsize;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last = 0;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size_last = 0;
        }
        else 
        {
            uint32_t batch_dim = A_B_BUF_SIZE / tdnn_ptr[i].in_vector_wsize;
            uint32_t tmp32_cont = tdnn_ptr[i].out_seg_dim / batch_dim;
            uint32_t last_dim = tdnn_ptr[i].out_seg_dim - batch_dim*tmp32_cont;

            while(batch_dim-1 >= last_dim+(1*tmp32_cont))
            {
                batch_dim = batch_dim - 1;
                last_dim = last_dim + 1*tmp32_cont;
            }
            
            tdnn_ptr[i].dnn_load_model_param.load_one_batch_dim = batch_dim;
            tdnn_ptr[i].dnn_load_model_param.load_batch_num = tdnn_ptr[i].out_seg_dim / batch_dim;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size = batch_dim * tdnn_ptr[i].in_vector_wsize;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size = batch_dim * tdnn_ptr[i].in_vector_src_wsize;
            if(last_dim == batch_dim)
            {
                last_dim = 0;
            }
            tdnn_ptr[i].dnn_load_model_param.load_last_batch_dim = last_dim; //待验证**************
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last = last_dim * tdnn_ptr[i].in_vector_wsize;
            tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size_last = last_dim * tdnn_ptr[i].in_vector_src_wsize;
            if(tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last > 0)
            {
                tdnn_ptr[i].dnn_load_model_param.load_batch_num++;
            }

            tdnn_ptr[i].dnn_load_model_param.load_batch_num = tdnn_ptr[i].out_seg_num*tdnn_ptr[i].dnn_load_model_param.load_batch_num;
            if(tdnn_ptr[i].resdata_num)
            {
                if(tdnn_ptr[i].in_seg_dim > tdnn_ptr[i].out_seg_dim)
                {
                    dnn_task_pram_ptr->dnnMemManageParam.resnet_buf_tdnn = (tdnn_ptr[i].in_seg_dim+sizeof(float))*tdnn_ptr[i].out_seg_num*DNN_TASK_PARA_FRAME_MAX;
                }
                else
                {
                    dnn_task_pram_ptr->dnnMemManageParam.resnet_buf_tdnn = (tdnn_ptr[i].out_seg_dim+sizeof(float))*tdnn_ptr[i].out_seg_num*DNN_TASK_PARA_FRAME_MAX;
                }
            }
            
            if(dsize_max<tdnn_ptr[i].in_vector_dsize)
            {
                dsize_max = tdnn_ptr[i].in_vector_dsize;
                
                in_seg_dim_max = tdnn_ptr[i].in_seg_dim;
                in_seg_num_max = tdnn_ptr[i].in_seg_num;
                calc_farme_max = tdnn_ptr[i].tdnn_calc_frame_num;
                dnn_task_pram_ptr->dnnMemManageParam.max_rslt_tdnn = (in_seg_dim_max+sizeof(float))*in_seg_num_max*DNN_TASK_PARA_FRAME_MAX; 
                dnn_task_pram_ptr->dnnMemManageParam.max_in_vector_tdnn = ((in_seg_dim_max+sizeof(float)))*in_seg_num_max*calc_farme_max; 
                if(tdnn_ptr[i].in_seg_dim > tdnn_ptr[i].out_seg_dim)
                {
                    dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_tdnn = tdnn_ptr[i].in_seg_dim*sizeof(float)*DNN_TASK_PARA_FRAME_MAX;
                }
                else
                {
                    dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_tdnn = tdnn_ptr[i].out_seg_dim*sizeof(float)*DNN_TASK_PARA_FRAME_MAX;
                }
                
            }
        }
#if DEBUG_DNN_PRINTF
        mprintf("\r\n tdnn:%d \r\n", i);        
        mprintf("resdata_num:%d \r\n", tdnn_ptr[i].resdata_num);
        mprintf("in_dim:%d,in_seg_dim:%d,in_seg_num:%d\r\n", tdnn_ptr[i].in_dim, tdnn_ptr[i].in_seg_dim, tdnn_ptr[i].in_seg_num);
        mprintf("out_dim:%d,out_seg_dim:%d,out_seg_num:%d\r\n", tdnn_ptr[i].out_dim, tdnn_ptr[i].out_seg_dim, tdnn_ptr[i].out_seg_num);
        mprintf("tdnn_his_data_frame_size[%d] %d \r\n", i, tdnn_ptr[i].tdnn_his_data_frame_size);
        mprintf("tdnn_calc_frame_num:%d \r\n", tdnn_ptr[i].tdnn_calc_frame_num);     
        mprintf("in_vector_dsize:%d \r\n", tdnn_ptr[i].in_vector_dsize);
        mprintf("in_vector_wsize:%d \r\n", tdnn_ptr[i].in_vector_wsize); 
        mprintf("relu_en:%d,bias_en:%d \r\n", tdnn_ptr[i].relu_en,tdnn_ptr[i].bias_en); 
        mprintf("in_vector_src_wsize:%d \r\n", tdnn_ptr[i].in_vector_src_wsize);         
        mprintf("in_data_bitwidth:%d \r\n", tdnn_ptr[i].in_data_bitwidth); 
        mprintf("out_data_bitwidth:%d \r\n", tdnn_ptr[i].out_data_bitwidth); 
        mprintf("w_bitwidth:%d \r\n", tdnn_ptr[i].dnn_load_model_param.w_bitwidth); 
        mprintf("dnn_layer_weight_size:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_layer_weight_size); 
        mprintf("dnn_layer_weight_src_size:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_layer_weight_src_size);
        mprintf("load_one_batch_dim:%d \r\n", tdnn_ptr[i].dnn_load_model_param.load_one_batch_dim);    
        mprintf("load_last_batch_dim:%d \r\n", tdnn_ptr[i].dnn_load_model_param.load_last_batch_dim); 
        mprintf("load_batch_num:%d \r\n", tdnn_ptr[i].dnn_load_model_param.load_batch_num);        
        mprintf("dnn_weight_seg_size:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size);        
        mprintf("dnn_weight_seg_4bit_size:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size);  
        mprintf("dnn_weight_seg_size_last:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_size_last);        
        mprintf("dnn_weight_seg_4bit_size_last:%d \r\n", tdnn_ptr[i].dnn_load_model_param.dnn_weight_seg_4bit_size_last); 

#endif
    }
#if DEBUG_DNN_PRINTF
    mprintf("\r\n max_rslt_tdnn:%d,max_in_vector_tdnn:%d,max_out_vector_tdnn:%d,resnet_buf_tdnn:%d,dsize_max:%d,in_seg_dim_max:%d,in_seg_num_max:%d,calc_farme_max:%d \r\n",\
    dnn_task_pram_ptr->dnnMemManageParam.max_rslt_tdnn,dnn_task_pram_ptr->dnnMemManageParam.max_in_vector_tdnn,dnn_task_pram_ptr->dnnMemManageParam.max_out_vector_tdnn,dnn_task_pram_ptr->dnnMemManageParam.resnet_buf_tdnn,dsize_max,in_seg_dim_max,in_seg_num_max,calc_farme_max);
#endif
    tdnn_outbuf_init(&(dnn_task_pram_ptr->result_buf), dnn_task_pram_ptr->tdnn_para_frame_max / TDNN_STRIDE_FRAME);
    /***************************************************/
	return true;
}



/**
 * @brief  获取ASR 模型信息-包括模型参数获取，解析
 * 
 * @param  dnn_task_pram_ptr  DNN 任务参数结构体
 * @return true:成功 flase:失败
 */
bool get_asr_dnn_model_info(DnnTaskParamTypedef *dnn_task_pram_ptr)
{
    ModelType_t model_type ;
    //cnn模型解析
    if(!cnn_model_param_parse(dnn_task_pram_ptr,&model_type))
    {
        CI_ASSERT(0,"");
        return false;
    }  

    //tdnn 模型解析
    if(!tdnn_model_param_parse(dnn_task_pram_ptr,model_type))
    {
        CI_ASSERT(0,"");
        return false;
    }
    return true;    
}
#endif