#ifndef __DNN_TASK_MANAGE_H__
#define __DNN_TASK_MANAGE_H__

#include "dnn_cbb.h"
#include "dnn_model_load.h"

/*********************结构体定义******************/
//DNN注册资源信息结构体
typedef struct
{ 
    uint8_t     task_number;        //任务编号
	bool        reg_flag;           //是否注册过
	uint32_t    task_param_addr;    //任务参数地址 
}DnnResInfoTypedef;

//DNN系统参数结构体
typedef struct 
{
    QueueHandle_t  dnn_fe_msg_queue;                   //fe交互数据队列
    uint8_t        dnn_task_reg_cnt;                   //dnn任务注册成功计数
    uint32_t       addr_out_vector_buf1_tcm;           //计算结果在tcm buf1
    uint32_t       addr_out_vector_buf2_sram;           //计算结果在tcm buf2
    uint32_t       addr_cur_rslt1_tcm;                 //存储特征数据计算后的结果数据地址1?类型
    uint32_t       addr_cur_rslt2_tcm;                 //存储特征数据计算后的结果数据地址2 ?类型
    uint32_t       addr_in_vector_tcm;                 //存储mac运算浮点数据tcm地址
    uint32_t       addr_cnn_out_sram;                  //临时存储mac运算浮点数据从tcm缓存到sram
    uint32_t       addr_resnet_buf[3];            //需要被残差层引用层的输入输出buffer地址
    int8_t*        fe_data_buf_sram_ptr;               //fe数据buffer地址
    uint32_t       addr_in_dnn_fe_sram;	               //cnn数据组织到sram地址 -----?地址名要改     
    ci_npu_w_buffer_index_t cur_load_model_wtcm_index;  //当前模型加载到了哪个BANK
	ci_npu_w_buffer_index_t w_a_buf_state;             //A buf加载状态
	ci_npu_w_buffer_index_t w_b_buf_state;             //B buf加载状态
    uint8_t        load_a_b_index[2];                  //模拟队列记录权重A B bufer加载状态，先进先出
}DnnSysParamTypedef;

//CNN与TDNN，BUFFER大小结构体
typedef struct 
{
    uint8_t  dnn_model_num;            //nn模型个数
    uint32_t max_rslt_cnn;             // 对应addr_cur_rslt1_tcm addr_cur_rslt2_tcm分配空间 TCM
    uint32_t max_rslt_tdnn;            // 对应addr_cur_rslt1_tcm addr_cur_rslt2_tcm分配空间分配空间 TCM
    uint32_t max_in_vector_cnn;        //对应 addr_in_vector_tcm分配空间 TCM
    uint32_t max_in_vector_tdnn;       //对应 addr_in_vector_tcm分配空间 TCM
    uint32_t max_out_vector_cnn;       //对应addr_out_vector_buf1_tcm分配空间 TCM
    uint32_t max_out_vector_tdnn;      //对应addr_out_vector_buf1_tcm分配空间 TCM
    uint32_t max_out_vector2_cnn;      //CNN固定 对应addr_out_vector_buf2_tcm分配空间 TCM
    uint32_t cnn_out_sram;	           //CNN固定，对应addr_cnn_out_sram分配空间 SRAM
    uint32_t resnet_buf_tdnn;          //TDNN残差固定 ，对应addr_resnet_buf_tcm分配空间 SRAM

	uint32_t addr_cur_rslt1_tcm_size;
    uint32_t addr_cur_rslt1_tcm_back_size;
	uint32_t addr_cur_rslt2_tcm_size;
    uint32_t addr_cur_rslt2_tcm_back_size;
	uint32_t addr_in_vector_tcm_size;
    uint32_t addr_in_vector_tcm_back_size;
	uint32_t addr_out_vector_buf1_tcm_size;
    uint32_t addr_out_vector_buf1_tcm_back_size;
	uint32_t addr_out_vector_buf2_sram_size;
    uint32_t addr_out_vector_buf2_sram_back_size;
	uint32_t cnn_out_sram_size;
    uint32_t cnn_out_sram_back_size;
	uint32_t resnet_buf_tcm_size;
    uint32_t resnet_buf_tcm_back_size;   //残差buf size备份
    uint32_t fe_data_buf_sram_size;
    uint32_t fe_data_buf_sram_back_size;
    uint32_t in_dnn_fe_sram_size;
    uint32_t in_dnn_fe_sram_back_size;
	uint8_t  cnn_para_frame;
	bool     resnet_buf_is_in_tcm;
    bool     resnet_buf_is_in_tcm_back;
	bool     dnn_mem_is_init;  
    bool     dnn_mem_is_remalloc;   
    
}DnnASRMemManageTypedef;
#if 0
//DNN任务参数结构体
typedef struct
{
    EventGroupHandle_t    dnn_task_state_event_group;//dnn任务工作状态事件
    char                  dnn_task_name[16];         //dnn任务名称最大长度16字节
    uint32_t              dnn_task_stack_size;       //任务栈空间大小
    uint8_t               dnn_task_parity;           //任务优先级
    uint8_t               dnn_task_number;           //任务编号
    DnnTaskType_t         dnn_task_type;             //任务类型
    DnnTaskRunState_t     dnn_task_run_state;        //任务运行状态
    bool                  dnn_vad_end_flag;          //vad 结束标记
    uint8_t               dnn_para_frame_max;        //dnn最大并行帧数
    uint8_t               dnn_para_frame_min;        //dnn最小并行帧数
    bool                  is_para_task_flag;         //是否为并行任务
    uint8_t               dnn_task_bind_ch_number;   //任务绑定的通道数
    uint8_t               dnn_task_run_ch_number;    //任务运行的通道数
    uint8_t               dnn_cur_para_frame;        //dnn当前并行帧数,时间维度上
    uint8_t               dnn_skip_frame;            //当前跳帧
    bool                  dnn_task_init_flag;        //dnn task 初始化标记--未使用
    uint32_t              addr_model_flash_start;    //dnn模型在flash中的起始地址

    uint8_t               cnn_layer_number;          //cnn总层数
    uint8_t               cnn_para_frame_max;        //cnn运算最大并行帧数
    uint8_t               cnn_para_frame_min;        //cnn运算最小并行帧数
    uint8_t               cnn_cur_para_frame_number; //cnn当前并行帧数
    uint16_t              cnn_para_frame_cal_cnt;    //cnn一共计算了多少帧
    uint8_t               cnn_calc_layer_idx;        //cnn当前计算到哪一层
    uint16_t              para_frame_out_offset;     //初始为0，计算完一次并行帧以后，记录addr_cur_rslt_buf2所需偏移；CNN所有并行帧计算完成后重新置0
    CnnCalcParamTypedef   *cnn_calc_param_ptr;       //cnn计算参数
    uint8_t                cnn_calc_param_num;       //cnn计算参数 buf数量

    uint8_t               tdnn_para_frame_max;      //tdnn运算最大并行帧数
    uint8_t               tdnn_para_frame_min;      //tdnn运算最小并行帧数
    uint8_t               tdnn_cur_para_frame;      //tdnn当前并行帧数
 
    uint8_t               tdnn_layer_number;        //tdnn总层数
    uint8_t               tdnn_calc_layer_idx;      //tdnn当前计算到哪一层
    uint8_t               in_fe_data_bitwidth;       //输入数据位宽 数据8bit =1；数据16bit=2,针对特征数据
    bool                  in_fe_dqt_mode;            //根据dqt_mode是固定量化还是分段量化,取dqt参数，针对特征数据
    TdnnCalcParamTypedef *tdnn_calc_param_ptr;      //tdnn计算参数
    uint8_t               tdnn_calc_param_num;      //tdnn计算参数buf 个数
    bool                  cnn_init_flag;             //CNN初始化标记
    bool                  tdnn_init_flag;           //FDNN初始化使能标记
    uint32_t              addr_cur_calc_w_tcm;       //当前计算的w tcm地址
    DnnFeDataParamTypedef dnn_fe_data_param;         //feature数据参数结构体
    ci_npu_w_buffer_index_t cur_calc_w_tcm_index;    //当前计算数据在A B哪个buffer
    result_buf_t          result_buf;	             //输出结果的 BUF
    uint8_t               left_context;              //左上文帧数
    uint8_t               output_layer_index;        //输出层的索引
    uint8_t               susample_start_index;      //开始下采样层索引
    uint8_t               last_his_res_layer_index;  //最后带有历史或残差缓存的层索引
    uint16_t              last_his_res_layer_cmpt_out_nums;          //当前段计算输出帧数   
    uint8_t               asr_model_type;            //ASR 模型类型
    DnnASRMemManageTypedef dnnMemManageParam;        //dnn内存管理参数 
}DnnTaskParamTypedef;
#endif

//DNN模块参数结构体
typedef struct 
{
    DnnResInfoTypedef      dnn_res_info[DNN_TASK_MAX_NUMBER];          //DNN模块任务资源参数
    DnnSysParamTypedef     dnn_sys_param;                              //DNN模块系统参数
   // DnnChParamTypedef      dnn_ch_param[DNN_TASK_CH_MAX_NUMBER];       //DNN模块通道信息参数
   ci_npu_w_buffer_index_t cur_use_w_tcm_index;                        //NN降噪一次性加载3层时，每层当前使用的AB索引
} DnnModuleParamTypedef;

/*********************函数声明******************/
bool dnn_mem_init(void);                                                            //dnn 内存初始化
DnnModuleParamTypedef* get_dnn_module_param(void);                                  //获取DNN模块参数函数
void dnn_task_number_init(void);                                                    //DNN任务编号资源初始化
uint8_t dnn_req_task_number(void);                                                  //DNN任务编号资源申请
bool dnn_free_task_number(uint8_t dnn_task_number);                                 //DNN任务编号资源释放
bool bind_task_number_and_param(uint8_t task_number, uint32_t task_param_addr);     //绑定任务编号和任务参数
#if 0
uint8_t get_dnn_task_number(DnnTaskType_t dnn_task_type);                           //根据DNN任务类型获取任务编号的函数
DnnTaskParamTypedef *get_task_param_by_task_type(DnnTaskType_t dnn_task_type);      //根据任务类型获取任务参数
DnnTaskParamTypedef *get_task_param_by_task_number(uint8_t asr_task_number);        //根据任务编号获取任务类型
#endif
void dnn_task_reg_manage(void *ptr);                                                     //DNN任务注册管理
void dnn_task_state_manage(void *ptr);                                                   //各个DNN任务状态管理
bool dnn_module_init(void);                                                         //DNN模块模块初始化
bool dnn_module_reg_by_user_cfg(void);                                              //根据用户配置注册DNN功能

#endif
