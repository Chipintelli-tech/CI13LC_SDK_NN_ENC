
#ifndef __DNN_MODEL_LOAD_H__
#define __DNN_MODEL_LOAD_H__

/**
  ******************************************************************************
  * @文件    dnn_model_load.c
  * @版本    V1.0.1
  * @日期    2026-01-23
  * @概要  DNN模型加载、计算头文件
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */ 
// #include "vad_fe_manage.h"
#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"
#include "croutine.h"
#include "semphr.h"
#include "event_groups.h"
#include "ci_log.h"
#include "ci_system_info.h"
#include "ci13lc_dma.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "sdk_default_config.h"

//#include "flash_manage_outside_port.h"
//#include "romlib_runtime.h"
#include "ci_assert.h"
#include "ci13lc_npu.h"
// #include "dnn_cbb.h"

#define W_BUF_LOAD_TIME_CNT_MAX    1000            //模型加载超时时间1S
#define A_B_BUF_SIZE            (8U*1024U)        // 权重A/B BUFFER字节大小

//dnn任务类型
typedef enum
{
    DNN_TASK_TYPE_ASR,            //NN识别任务
    DNN_TASK_TYPE_DENOISE,        //NN降噪任务
    DNN_TASK_TYPE_VPR,            //NN声纹
    DNN_TASK_TYPE_DOA             //NN声源定位
}DnnTaskType_t;

//dnnc错误类型
typedef enum
{
    DNN_NO_ERR,         //没有错误
    DNN_TDNN_CACL_ERR,  //TDNN计算错误
    DNN_CNN_CALC_ERR,   //CNN计算错误
}DnnErrType_t;

//dnn任务运行状态
typedef enum
{
    DNN_TASK_RUN_STATE_PARAM_INIT,      //参数初始化
    DNN_TASK_RUN_STATE_IDLE,            //任务空闲
    DNN_TASK_RUN_STATE_START,           //任务开始
    DNN_TASK_RUN_STATE_RUNNING,         //任务运行
    DNN_TASK_RUN_STATE_PAUSE,           //任务暂停
    DNN_TASK_RUN_STATE_RESUME,          //任务恢复
    DNN_TASK_RUN_STATE_END,             //本次数据处理后再停止
    DNN_TASK_RUN_STATE_STOP,            //任务立即停止,启动任务必须先设置为idle
    DNN_TASK_RUN_STATE_DEINIT,          //任务注销
    DNN_TASK_PARAM_CONFIG,              //DNN参数配置
} DnnTaskRunState_t;

//dnn数据位宽
typedef enum
{
    DNN_DATA_BITWIDTH_4BIT  = 0,
    DNN_DATA_BITWIDTH_8BIT  = 1,
    DNN_DATA_BITWIDTH_16BIT = 2,
    DNN_DATA_BITWIDTH_32BIT = 4,
} DnnDataBitWidth_t;

typedef enum {
    DNN_TASK_CLEAR_DONE_EVENT = 1<<0,
    DNN_TASK_SUSPEND_DONE_EVENT = 1<<1,
    DNN_TASK_RELEASE_DONE_EVENT = 1<<2,
    DNN_TASK_CONFIG_DONE_EVENT = 1<<3,
}dnn_task_state_event_t;


/*********************枚举定义******************/
//模型加载源数据类型
typedef enum
{
    LOAD_MODEL_FROM_FLASH = 1,    //从flash 加载模型
    LOAD_MODEL_FROM_SRAM = 2,     //从sram 加载模型
} LoadModelFromType_t;
//权重BUFFER当前状态
typedef enum
{
	W_BUF_STATE_ERR = 0,
	W_BUF_STATE_IDLE,
	W_BUF_STATE_LOADING,
	W_BUF_STATE_LOADDONE
}WBufState_t;

//DNN权重位宽类型(当前不管数据是8bit还是16bit, 权重都是采用8bit)
typedef enum
{
	DNN_W_BITWIDTH_4BIT = 0,
    DNN_W_BITWIDTH_8BIT = 1,
    DNN_W_BITWIDTH_16BIT = 2,
	DNN_W_BITWIDTH_32BIT = 4,
} DnnWBitWidth_t;

/*********************结构体******************/
//权重BUFFER状态结构体
typedef struct
{
	WBufState_t w_a_buf_state;
	WBufState_t w_b_buf_state;
}WBufTcmStateTypedef;


//cnn层参数结构体
typedef struct 
{
	uint8_t in_channel;
	uint8_t out_channel;
	uint8_t in_height;
	uint8_t out_height;
	uint8_t stride;
}CnnLayerParamTypedef;

//cnn模块参数结构体
typedef struct 
{
	uint8_t  cnn_layer_number;
	CnnLayerParamTypedef *pcnn_layer_param;   //减去fc层
	uint16_t fc_indim;
	uint16_t fc_outdim;
}CnnModuleParamTypedef;


//Dnn层参数结构体 适用mod3 4 5
typedef struct
{
	uint16_t layer_dim;
	uint16_t layer_seg;
}TdnnLayerParamTypedef;


// //TDNN模块参数结构体 MOD3 MOD4 MOD5 格式头消息
// typedef struct 
// {
//     TdnnLayerParamTypedef tdnn_layer_param[TDNN_LAYER_MAX_NUM];   //每一层模型的参数
// 	uint16_t reserve1[TDNN_LAYER_MAX_NUM];
// 	uint8_t  is_4bit_model[TDNN_LAYER_MAX_NUM];                     //模型类型flash中读出值1-4bit  0-8bit
// 	uint8_t  reserve2[TDNN_LAYER_MAX_NUM];
// 	uint32_t reserve3[TDNN_LAYER_MAX_NUM];
// 	uint16_t model_format;                                          //模型格式   
// 	uint8_t	lut_size;                                               //查找表大小
// 	bool 	is_use_lut;                                             //是否有查找表
// }TdnnModuleParamTypedef;


//MOD2格式模型头信息
// typedef struct  
// {
//     char rev1[18];
//     uint16_t output_dim;
//     char rev2[6];
//     uint16_t in_seg_dim;
//     uint16_t out_seg_dim;
//     char rev3[42];
// }mod2_bin_t;


//DNN模型加载参数结构体
typedef struct
{
	uint32_t load_model_layer_base_flash_addr;   //每层模型加载基地址
	uint32_t load_model_layer_flash_addr_offset; //每层模型当前加载地址
	uint32_t load_model_layer_cur_sram_addr;     //重排的加载数据sram地址, 预留，后续用上需要分配内存
	uint32_t dnn_dst_wt_offset;                  //模型加载偏移
	DnnWBitWidth_t  w_bitwidth;            	     //模型的数据位宽
	uint32_t load_batch_num;              	     //每层加载的总批次数，每层一样
	uint16_t load_one_batch_dim;      			 //每批加载的dim数(维度)，每层不一样
	uint16_t load_last_batch_dim;				 //最后一批加载的dim数(维度)，每层不一样
	uint32_t load_batch_cnt;        		     //每层当前加载的批次计数，每层开始清零
	uint16_t out_channel_seg;       	         //CNN分批加载时，每批输出通道数 , CNN第1到5层 = out_channel;第6层 =out_channel/2=32 FC层=out_dim/2=30
	uint32_t dnn_weight_seg_4bit_size;       	 //分批加载时，每批加载4bit的模型大小 dnn_weight_seg_4bit_size=in_vector_src_wsize*load_one_batch_dim 
	uint32_t dnn_weight_seg_size;      	 		 //分批加载时，每批加载8bit的模型大小 dnn_weight_seg_size=in_vector_wsize*load_one_batch_dim
	uint32_t dnn_weight_seg_4bit_size_last;   	 //分批加载4bit时,最后一批的模型大小
	uint32_t dnn_weight_seg_size_last;       	 //分批加载8bit时,最后一批的模型大小
	uint32_t weight_seg_size;       	         //分批加载时，每次加载模型大小，每次计算加载模型时用的大小
	uint32_t dnn_layer_weight_size;			     //当前层模型大小(解压后的)
	uint32_t dnn_layer_weight_src_size;		     //当前层模型原始的大小(4bit/8bit)
	LoadModelFromType_t	load_model_from_type;    //load的数据从flash还是sram
}DnnLoadModelParamTypedef;

/*********************函数声明******************/
ci_npu_w_buffer_index_t get_aviable_w_buf(void);
WBufState_t get_w_buf_state(ci_npu_w_buffer_index_t w_buf_index);
bool set_w_buf_state(ci_npu_w_buffer_index_t w_buf_index, WBufState_t w_buf_state);
bool wait_w_buf_load_done(ci_npu_w_buffer_index_t w_buf_index);
void dnn_load_model_irq_callback(WBufState_t load_state);  
ci_npu_w_buffer_index_t get_calc_w_buf_index(void);

#endif  //__DNN_MODEL_LOAD_H__