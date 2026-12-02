#include "dnn_task_manage.h"
#include "dnn_model_load.h"
//#include "asr_dnn_task.h"
#include "status_share.h"
#include "dnn_cbb.h"
//#include "ci130x_base_algebra_instr.h"
//#include "dnn_debug.h"

/**
  ******************************************************************************
  * @文件    dnn_task_manage.c
  * @版本    V1.0.1
  * @日期    2026-01-25
  * @概要    DNN任务管理接口文件
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */

static DnnModuleParamTypedef sg_dnn_module_param;    //DNN模块参数定义

#if 0
/**
 * @brief 根据任务编号，得到任务参数
 * 
 * @param task_number  任务编号
 * @return DnnTaskParamTypedef * 对应任务编号的任务参数地址
 */
DnnTaskParamTypedef *get_task_param_by_task_number(uint8_t task_number)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        if (sg_dnn_module_param.dnn_res_info[i].task_number == task_number)
        {
            return (DnnTaskParamTypedef *)(sg_dnn_module_param.dnn_res_info[i].task_param_addr);
        }
    }
    return NULL;
}

/**
 * @brief 根据任务类型，得到任务参数
 * 
 * @param dnn_task_type  任务类型
 * @return DnnTaskParamTypedef * 对应任务编号的任务参数地址
 */
DnnTaskParamTypedef *get_task_param_by_task_type(DnnTaskType_t dnn_task_type)
{
    switch (dnn_task_type)
    {
    case DNN_TASK_TYPE_ASR:
        return get_asr_task_param();
        break;
    case DNN_TASK_TYPE_DENOISE:
        break;
    case DNN_TASK_TYPE_VPR:
        break;
    case DNN_TASK_TYPE_DOA:
        break;
    default:
        break;
    }
    return NULL;
}
#endif

/**
 * @brief 获取DNN模块参数函数
 * 
 * @param task_number  任务编号
 * @return DnnModuleParamTypedef * 返回dnn模块参数
 */
DnnModuleParamTypedef *get_dnn_module_param(void)
{
    return &sg_dnn_module_param;
}

#if 0
/**
 * @brief DNN任务编号资源初始化
 * 
 * @param 无
 * @return void
 */
void dnn_task_number_init(void)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        sg_dnn_module_param.dnn_res_info[i].task_number = i + 1; //编号
        sg_dnn_module_param.dnn_res_info[i].reg_flag = false;    //空闲
    }
}

/**
 * @brief DNN任务编号资源申请
 * 
 * @param 无
 * @return uint8_t 0-申请失败 非0-申请成功
 */
uint8_t dnn_req_task_number(void)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        if (!sg_dnn_module_param.dnn_res_info[i].reg_flag)
        {
            sg_dnn_module_param.dnn_res_info[i].reg_flag = true;     //编号资源占用
            return sg_dnn_module_param.dnn_res_info[i].task_number;
        }
    }
    return 0;
}

/**
 * @brief DNN任务编号资源释放
 * 
 * @param dnn_task_number 已经绑定的任务编号
 * @return bool true-释放成功 false-释放失败
 */
bool dnn_free_task_number(uint8_t dnn_task_number)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        if (sg_dnn_module_param.dnn_res_info[i].task_number == dnn_task_number)
        {
            sg_dnn_module_param.dnn_res_info[i].reg_flag = false; //释放
            DnnTaskParamTypedef *ptr = (DnnTaskParamTypedef *)(sg_dnn_module_param.dnn_res_info[i].task_param_addr);
            bnpu_remote_free(ptr);
            ptr = NULL;
            return true;
        }
    }
    return false;
}


/**
 * @brief DNN任务编号资源释放
 * 
 * @param task_number: 任务编号  task_param_addr:任务参数地址
 * @return bool true-绑定成功 false-绑定失败
 */
bool bind_task_number_and_param(uint8_t task_number, uint32_t task_param_addr)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        if (!sg_dnn_module_param.dnn_res_info[i].reg_flag) //任务未注册
        {
            sg_dnn_module_param.dnn_res_info[i].reg_flag = true;
            sg_dnn_module_param.dnn_res_info[i].task_number = task_number;
            sg_dnn_module_param.dnn_res_info[i].task_param_addr = task_param_addr;
            return true;
        }
    }
    return false;
}

/**
 * @brief 根据DNN任务类型获取任务编号的函数
 * 
 * @param dnn_task_type: dnn任务类型
 * @return 0-获取失败 非0-获取成功,得到对应的任务编号
 */
uint8_t get_dnn_task_number(DnnTaskType_t dnn_task_type)
{
    for (int i = 0; i < DNN_TASK_MAX_NUMBER; i++)
    {
        if (sg_dnn_module_param.dnn_res_info[i].reg_flag)
        {
            DnnTaskParamTypedef *ptr = (DnnTaskParamTypedef *)(sg_dnn_module_param.dnn_res_info[i].task_param_addr);
            if (ptr->dnn_task_type == dnn_task_type)
            {
                return ptr->dnn_task_number;
            }
        }
    }
    return 0;
}

/**
 * @brief 任务状态管理
 * 
 * @param 无
 * @return 无
 */
void dnn_task_state_manage(void *ptr)
{
    DnnFeDataParamTypedef pmsg;
    while(1)
    {
        xQueueReceive(sg_dnn_module_param.dnn_sys_param.dnn_fe_msg_queue, &pmsg, portMAX_DELAY);
        if (pmsg.task_type == DNN_TASK_TYPE_ASR) //识别任务
        {
            DnnTaskParamTypedef *ptr = get_task_param_by_task_type(DNN_TASK_TYPE_ASR);
            if (ptr)
            {

                switch (pmsg.dnn_task_run_state)
                {
                case DNN_TASK_RUN_STATE_IDLE:
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_IDLE;
                    ciss_set(CI_SS_DNN_RUN_STATE,DNN_TASK_RUN_STATE_IDLE);
                 break;
                case DNN_TASK_RUN_STATE_START:
                    DNN_SYS_DEBUG_INFO("DNN_TASK_RUN_STATE_START\r\n ");
                    if(ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_STOP || ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_PARAM_INIT || ptr->dnn_task_run_state == DNN_TASK_PARAM_CONFIG)
                    {
                        break;
                    }
                    //1.看是否参数需要重置？
                    ptr->dnn_fe_data_param.data_handle1_ptr = pmsg.data_handle1_ptr;
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_START;
                    ciss_set(CI_SS_DNN_RUN_STATE,DNN_TASK_RUN_STATE_START);
                    break;
                case DNN_TASK_RUN_STATE_RUNNING: // feture_data_is_last_flag在该类型传递
                    if(ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_STOP || ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_PARAM_INIT || ptr->dnn_task_run_state == DNN_TASK_PARAM_CONFIG)
                    {
                        break;
                    }
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_RUNNING;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_RUNNING);
                    break;
                case DNN_TASK_RUN_STATE_PAUSE:
                    if(ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_STOP || ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_PARAM_INIT || ptr->dnn_task_run_state == DNN_TASK_PARAM_CONFIG)
                    {
                        break;
                    }
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_PAUSE;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_PAUSE);
                    break;
                case DNN_TASK_RUN_STATE_RESUME:
                    DNN_SYS_DEBUG_INFO("ptr->dnn_task_run_state = %d\r\n ",ptr->dnn_task_run_state);
                    if(ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_STOP || ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_PARAM_INIT || ptr->dnn_task_run_state == DNN_TASK_PARAM_CONFIG)
                    {
                        break;
                    }
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_RESUME;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_RESUME);
                    break;
                case DNN_TASK_RUN_STATE_END:
                    if(ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_STOP || ptr->dnn_task_run_state == DNN_TASK_RUN_STATE_PARAM_INIT || ptr->dnn_task_run_state == DNN_TASK_PARAM_CONFIG)
                    {
                        break;
                    }
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_END;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_END);
                    break;
                case DNN_TASK_RUN_STATE_STOP: //立即停止不进行计算
                    DNN_SYS_DEBUG_INFO("ptr->dnn_task_run_state = %d\r\n ", ptr->dnn_task_run_state);
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_STOP;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_STOP);
                    break;
                case DNN_TASK_RUN_STATE_DEINIT: //退出任务
                    ptr->dnn_task_run_state = DNN_TASK_RUN_STATE_DEINIT;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_RUN_STATE_DEINIT);
                    break;
                case DNN_TASK_PARAM_CONFIG:
                    DNN_SYS_DEBUG_INFO("ptr->dnn_task_run_state = %d\r\n ", ptr->dnn_task_run_state);
                    ptr->dnn_task_run_state = DNN_TASK_PARAM_CONFIG;
                    ptr->addr_model_flash_start = pmsg.addr_model_flash_start;
                    ptr->result_buf.pruned_tab = pmsg.pruned_tab;
                    ptr->result_buf.pruned_tab_valid_num = pmsg.pruned_tab_valid_num;
                    ptr->result_buf.use_cwsl = pmsg.cwsl_en;
                    ptr->result_buf.prior_addr = pmsg.prior_addr;
                    ciss_set(CI_SS_DNN_RUN_STATE, DNN_TASK_PARAM_CONFIG);
                    break;
                }
            }
        }
        else if (pmsg.task_type == DNN_TASK_TYPE_DENOISE) //降噪任务
        {
        }
    }
}
#endif

#if 0
//如果涉及到多模型切换，每次执行分配，耗时46us
bool dnn_mem_init(void)
{
    DnnTaskParamTypedef *ptr = get_asr_task_param();
    CI_ASSERT(ptr, "ERR");
#if !DEBUG_DENOISE_NN
    //先释放tcm空间
    if(ptr->dnnMemManageParam.addr_cur_rslt1_tcm_size > ptr->dnnMemManageParam.addr_cur_rslt1_tcm_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm)
        {
            bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm);
        }
        sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm = (uint32_t)tcm_buffer_alloc(ptr->dnnMemManageParam.addr_cur_rslt1_tcm_size);
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm, "");
        ptr->dnnMemManageParam.addr_cur_rslt1_tcm_back_size =  ptr->dnnMemManageParam.addr_cur_rslt1_tcm_size;
    }
    if(ptr->dnnMemManageParam.addr_cur_rslt2_tcm_size > ptr->dnnMemManageParam.addr_cur_rslt2_tcm_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm)
        {
            bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm);
        }
        sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm = (uint32_t)tcm_buffer_alloc(ptr->dnnMemManageParam.addr_cur_rslt2_tcm_size); 
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm, "");
        ptr->dnnMemManageParam.addr_cur_rslt2_tcm_back_size = ptr->dnnMemManageParam.addr_cur_rslt2_tcm_size;        
    }
    if(ptr->dnnMemManageParam.addr_in_vector_tcm_size > ptr->dnnMemManageParam.addr_in_vector_tcm_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm)
        {
            bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm);
        }
        sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm = (uint32_t)tcm_buffer_alloc(ptr->dnnMemManageParam.addr_in_vector_tcm_size);  
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm, "");   

         if(sg_dnn_module_param.dnn_sys_param.addr_in_dnn_fe_sram)
        {
            bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.addr_in_dnn_fe_sram);
        }
        sg_dnn_module_param.dnn_sys_param.addr_in_dnn_fe_sram =  (uint32_t)ci_algbuf_malloc( ptr->dnnMemManageParam.addr_in_vector_tcm_size);   
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_in_dnn_fe_sram, "");
        ptr->dnnMemManageParam.addr_in_vector_tcm_back_size = ptr->dnnMemManageParam.addr_in_vector_tcm_size;
    }
    if(ptr->dnnMemManageParam.addr_out_vector_buf1_tcm_size > ptr->dnnMemManageParam.addr_out_vector_buf1_tcm_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm)
        {
            bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm);
        }
        sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm = (uint32_t)tcm_buffer_alloc(ptr->dnnMemManageParam.addr_out_vector_buf1_tcm_size);
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm, "");       
        ptr->dnnMemManageParam.addr_out_vector_buf1_tcm_back_size = ptr->dnnMemManageParam.addr_out_vector_buf1_tcm_size;
    }
    #if DNN_REDUCE_MEM_EN
    if(ptr->dnnMemManageParam.resnet_buf_is_in_tcm_back)
    {
        if(ptr->dnnMemManageParam.resnet_buf_tcm_size > ptr->dnnMemManageParam.resnet_buf_tcm_back_size)
        {
            for(int i = 0; i < 3; i++)
            {
                if(sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i])
                {
                    bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i]);
                }
            }
        }
        
    }
    #endif
                   
    if(ptr->dnnMemManageParam.addr_out_vector_buf2_sram_size > ptr->dnnMemManageParam.addr_out_vector_buf2_sram_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram)
        {
            bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram);
        }
        sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram = (uint32_t)ci_algbuf_malloc(ptr->dnnMemManageParam.addr_out_vector_buf2_sram_size);      //sram
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram, "");
        ptr->dnnMemManageParam.addr_out_vector_buf2_sram_back_size = ptr->dnnMemManageParam.addr_out_vector_buf2_sram_size;
    }
    if(ptr->dnnMemManageParam.cnn_out_sram_size > ptr->dnnMemManageParam.cnn_out_sram_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram)
        {
            bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram);
        }
        sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram = (uint32_t)ci_algbuf_malloc(ptr->dnnMemManageParam.cnn_out_sram_size); 
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram, "");
        ptr->dnnMemManageParam.cnn_out_sram_size = ptr->dnnMemManageParam.cnn_out_sram_back_size;
    }
	
    if(ptr->dnnMemManageParam.resnet_buf_is_in_tcm)
    {
        if(ptr->dnnMemManageParam.resnet_buf_tcm_size > ptr->dnnMemManageParam.resnet_buf_tcm_back_size)
        {
            for(int i = 0; i < 3; i++)
            {
                sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i] = (uint32_t)tcm_buffer_alloc(ptr->dnnMemManageParam.resnet_buf_tcm_size);
                CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i], "");
            }
        }
        ptr->dnnMemManageParam.resnet_buf_tcm_back_size = ptr->dnnMemManageParam.resnet_buf_tcm_size;
        ptr->dnnMemManageParam.resnet_buf_is_in_tcm_back = true; 
    }
    else
    {   
        if(ptr->dnnMemManageParam.resnet_buf_tcm_size > ptr->dnnMemManageParam.resnet_buf_tcm_back_size)
        {
            for(int i = 0; i < 3; i++)
            {
                if(sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i])
                {
                    bnpu_remote_free((void *)sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i]);
                }
                sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i] = (uint32_t)ci_algbuf_malloc(ptr->dnnMemManageParam.resnet_buf_tcm_size);
                CI_ASSERT(sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i], "");
            }
            ptr->dnnMemManageParam.resnet_buf_tcm_back_size = ptr->dnnMemManageParam.resnet_buf_tcm_size;
            ptr->dnnMemManageParam.resnet_buf_is_in_tcm_back = false;
        }
        
    }
    if(ptr->dnnMemManageParam.fe_data_buf_sram_size > ptr->dnnMemManageParam.fe_data_buf_sram_back_size)
    {
        if(sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr)
        {
            bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr);
        }
        sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr =  (int8_t *)ci_algbuf_malloc(ptr->dnnMemManageParam.fe_data_buf_sram_size);
        CI_ASSERT(sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr, "");
        ptr->dnnMemManageParam.fe_data_buf_sram_back_size = ptr->dnnMemManageParam.fe_data_buf_sram_size;
    }
    if(!sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm || !sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm || \
       !sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm || !sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram || \
       !sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm || !sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr || \
       !sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[0] || !sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[1] || \
       !sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[2] || !sg_dnn_module_param.dnn_sys_param.addr_in_dnn_fe_sram || \
       !sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram) 
    {
        goto DNN_MODULE_ERR;
    }
    ptr->dnnMemManageParam.dnn_mem_is_init = true;
    ptr->dnnMemManageParam.dnn_mem_is_remalloc = true;
#endif
    mprintf("dnn mem init ok\r\n");
    return true;
DNN_MODULE_ERR:
    DNN_SYS_DEBUG_ERR("dnn_module_init err\r\n");
    if(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm)
    {
        bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm);
        sg_dnn_module_param.dnn_sys_param.addr_cur_rslt1_tcm = 0;
    }
    if(sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm)
    {
        bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm);
        sg_dnn_module_param.dnn_sys_param.addr_cur_rslt2_tcm = 0;
    }
    if(sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm)
    {
        bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm);
        sg_dnn_module_param.dnn_sys_param.addr_in_vector_tcm = 0;
    }
    if(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm)
    {
        bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm);
        sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf1_tcm = 0;
    }
    if(sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram )
    {
        bnpu_remote_free((void *)sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram);
        sg_dnn_module_param.dnn_sys_param.addr_out_vector_buf2_sram = 0;
    }
    if(sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr)
    {
        bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr);
        sg_dnn_module_param.dnn_sys_param.fe_data_buf_sram_ptr = NULL;
    }
    for(int i = 0;  i < 3; i ++)
    {
        if(sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i])
        {
            if(ptr->dnnMemManageParam.resnet_buf_is_in_tcm)
            {
                bnpu_free_in_tcm((void *)sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i]);
            }
            else
            {
                bnpu_remote_free((void *)sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i]);
            }
            sg_dnn_module_param.dnn_sys_param.addr_resnet_buf[i] = 0;
        }
    }
    if(sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram)
    {
        bnpu_remote_free(sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram);
        sg_dnn_module_param.dnn_sys_param.addr_cnn_out_sram = NULL;
    }
    CI_ASSERT(0, "err");
    return false;
}

/**
 * @brief dnn模块初始化
 * 
 * @param 无
 * @return bool true:初始化成功 false:初始化失败
 */
bool dnn_module_init(void)
{
    //初始化npu
    npu_init();
    DnnTaskParamTypedef *ptr = get_task_param_by_task_type(DNN_TASK_TYPE_ASR);
    memset(ptr, 0, sizeof(DnnModuleParamTypedef));
    memset(&sg_dnn_module_param, 0, sizeof(DnnModuleParamTypedef));
    mprintf("npu_init");
    //内存分配
    uint32_t dnn_model_addr[DNN_NUM_CHECK_MAX] = {0};
    for(int i = 0; i < DNN_NUM_CHECK_MAX; i++)
    {
        switch(i)
        {
            case 0:
                dnn_model_addr[0] = ciss_get(CI_SS_DNN_MODEL_FLASH_ADDR1);
                break;
            case 1:
                dnn_model_addr[1] = ciss_get(CI_SS_DNN_MODEL_FLASH_ADDR2);
                break;
            case 2:
                dnn_model_addr[2] = ciss_get(CI_SS_DNN_MODEL_FLASH_ADDR3);
                break;
            case 3:
                dnn_model_addr[3] = ciss_get(CI_SS_DNN_MODEL_FLASH_ADDR4);
                break;
            case 4:
                dnn_model_addr[4] = ciss_get(CI_SS_DNN_MODEL_FLASH_ADDR5);
                break;
        }
    }
    ptr->dnnMemManageParam.dnn_model_num = 0;
    for(int i = 0; i < DNN_NUM_CHECK_MAX; i++)
    {
        if(dnn_model_addr[i] > FLASH_CPU_READ_BASE_ADDR)
        {
            ptr->dnnMemManageParam.dnn_model_num++;
        }
    }
    //初始化dnn消息队列
    sg_dnn_module_param.dnn_sys_param.dnn_fe_msg_queue = xQueueCreate(4, sizeof(DnnFeDataParamTypedef));
    //任务编号资源初始化
    dnn_task_number_init();
    if (xTaskCreate(dnn_task_state_manage, "dnn_task_state_manage", 300, NULL, 4, NULL) != pdPASS) //任务状态管理任务创建
    {
        return false;
    }
    DNN_SYS_DEBUG_DEBUG("dnn_module_init ok\r\n");
    return true;

}


/**
 * @brief 根据用户配置初始化dnn模块注册
 * 
 * @param 无
 * @return bool true:初始化成功 false:初始化失败
 */
bool dnn_module_reg_by_user_cfg(void)
{
    //等待用户对DNN配置完成
    while (!ciss_get(CI_SS_DNN_HOST_CFG_READY))
    {
        vTaskDelay(pdMS_TO_TICKS(1));
    }
    if (!ciss_get(CI_SS_DNN_TASK_ASR_REG_EN) && !ciss_get(CI_SS_DNN_TASK_DENOISE_REG_EN) && !ciss_get(CI_SS_DNN_TASK_DOA_REG_EN) && !ciss_get(CI_SS_DNN_TASK_VPR_REG_EN))
    {
        DNN_SYS_DEBUG_ERR("ERR\r\n");
        return false;
    }
     //DNN模块初始化
    if (!dnn_module_init())
    {
        DNN_SYS_DEBUG_ERR("ERR\r\n");
        return false;
    }  
    //获取任务配置是否使能不同类型的NN任务
    if (ciss_get(CI_SS_DNN_TASK_ASR_REG_EN)) 
    {
        //注册NN ASR任务
        bool ret = asr_dnn_task_init_callback(DNN_TASK_TYPE_ASR);
        DnnTaskParamTypedef *ptr = get_asr_task_param();
        //DNN任务初始化回调函数执行
        if (ret && ptr)
        {
            if (xTaskCreate(asr_task_create_callback, ptr->dnn_task_name, ptr->dnn_task_stack_size, NULL, ptr->dnn_task_parity, NULL) != pdPASS)
            {  
                DNN_SYS_DEBUG_ERR("ERR\r\n");
                return false;
            }
        }
    }
    if (ciss_get(CI_SS_DNN_TASK_DENOISE_REG_EN)) //注册NN 降噪任务
    {
    }
    if (ciss_get(CI_SS_DNN_TASK_DOA_REG_EN)) //注册NN 声源定位任务
    {
    }
    if (ciss_get(CI_SS_DNN_TASK_VPR_REG_EN)) //注册NN 声纹任务
    {
    }
    return true;
}
#endif


