#ifndef __CI_NN_DENOISE_MODEL_LOAD_H__
#define __CI_NN_DENOISE_MODEL_LOAD_H__
#include "stdint.h"
#include <stdbool.h>
#include "ci_nn_denoise.h"

typedef enum
{
	// UNK_MODE = 0,
	ENC1 = 1, //降噪49K 数据16bit分段量化
	ENC2,
	ENC3,
} DpcrnModelType_t;

//dpcrn模型头信息结构体
#pragma pack(1)
typedef struct
{
	uint16_t in_dim;
	uint16_t in_height;
	uint8_t w_bitwidth;
} LayerNormHeadTypedef;

typedef struct 
{
	uint16_t in_dim;
	uint16_t in_height;
	uint8_t w_bitwidth;
} BatchNormHeadTypedef;

typedef struct 
{
	uint8_t in_channel;
	uint8_t out_channel;
	uint16_t in_height;
	uint16_t out_height;
	uint8_t stride_height;
	uint8_t kernel_frame;
	uint8_t kernel_height;
	uint8_t w_bitwidth;
	uint8_t is_relu;
	uint8_t in_seg_dim;
	uint8_t out_seg_dim;
	uint8_t pad_head;
	uint8_t pad_tail;
} CnnLayerHeadTypedef;

typedef struct
{
	uint16_t in_dim;
	uint16_t in_height;
	uint8_t w_bitwidth;
} PreluLayerHeadTypedef;

typedef struct
{
	uint16_t fz_in_dim;	  //前向更新门输入维度
	uint16_t fz_lstm_dim; //前向更新门循环维度
	uint16_t fz_out_dim;  //前向更新门段数
	uint16_t fr_in_dim;	  //前向重置门输入维度
	uint16_t fr_lstm_dim; //前向重置门循环维度
	uint16_t fr_out_dim;  //前向重置门段数
	uint16_t fh_in_dim;	  //前向隐藏门输入维度
	uint16_t fh_lstm_dim; //前向隐藏门循环维度
	uint16_t fh_out_dim;  //前向隐藏门段数
	uint16_t bz_in_dim;	  //后向更新门输入维度
	uint16_t bz_lstm_dim; //后向更新门循环维度
	uint16_t bz_out_dim;  //后向更新门段数
	uint16_t br_in_dim;	  //后向重置门输入维度
	uint16_t br_lstm_dim; //后向重置门循环维度
	uint16_t br_out_dim;  //后向重置门段数
	uint16_t bh_in_dim;	  //后向隐藏门输入维度
	uint16_t bh_lstm_dim; //后向隐藏门循环维度
	uint16_t bh_out_dim;  //后向隐藏门段数
	uint16_t in_height;	  //输入height数
	uint8_t w_bitwidth;
	uint8_t is_relu;
} GruLayerHead;

typedef struct
{
	uint16_t in_dim;
	uint16_t out_dim;
	uint8_t in_seg_num;
	uint8_t out_seg_num;
	uint16_t in_height;
	uint8_t w_bitwidth;
	uint8_t is_relu;
} DenseHeadTypedef;

typedef struct
{
	uint8_t in_channel;
	uint8_t out_channel;
	uint16_t in_height;
	uint16_t out_height;
	uint8_t expand_height;
	uint8_t stride_height;
	uint8_t kernel_frame;
	uint8_t kernel_height;
	uint8_t w_bitwidth;
	uint8_t is_relu;
	uint8_t in_seg_dim;
	uint8_t out_seg_dim;
	uint8_t pad_head;
	uint8_t pad_tail;
} TransCnnLayerHeadTypedef;

typedef struct
{

	char mode_type[4];
	uint32_t model_weight_offset;
	uint8_t cnn_layer[2];
} DpcrnModelInfoHeadTypedef;

typedef struct
{
    DpcrnModelInfoHeadTypedef head_info;
    BatchNormHeadTypedef layer_norm_1;
	CnnLayerHeadTypedef cnn_layer_2;
	PreluLayerHeadTypedef prelu_layer_3;
	CnnLayerHeadTypedef cnn_layer_4;
	PreluLayerHeadTypedef prelu_layer_5;
	CnnLayerHeadTypedef cnn_layer_6;
	PreluLayerHeadTypedef prelu_layer_7;
	GruLayerHead bigru_layer_8;
	DenseHeadTypedef dense_layer_9;
	LayerNormHeadTypedef layer_norm_10;
	GruLayerHead sigru_layer_11;
	DenseHeadTypedef dense_layer_12;
	LayerNormHeadTypedef layer_norm_13;
	TransCnnLayerHeadTypedef trans_conv_layer_14;
	PreluLayerHeadTypedef prelu_layer_15;
	TransCnnLayerHeadTypedef trans_conv_layer_16;
	PreluLayerHeadTypedef prelu_layer_17;
	TransCnnLayerHeadTypedef trans_conv_layer_18;
} DpcrnModelHeadTypedef;

typedef struct
{
    DpcrnModelInfoHeadTypedef head_info;
    BatchNormHeadTypedef batch_norm_1;
	CnnLayerHeadTypedef cnn_layer_2;
	PreluLayerHeadTypedef prelu_layer_3;
	CnnLayerHeadTypedef cnn_layer_4;
	PreluLayerHeadTypedef prelu_layer_5;
	CnnLayerHeadTypedef cnn_layer_6;
	PreluLayerHeadTypedef prelu_layer_7;
	CnnLayerHeadTypedef cnn_layer_8;
	PreluLayerHeadTypedef prelu_layer_9;
	CnnLayerHeadTypedef cnn_layer_10;
	PreluLayerHeadTypedef prelu_layer_11;
	GruLayerHead bigru_layer_12;
	DenseHeadTypedef dense_layer_13;
	LayerNormHeadTypedef layer_norm_14;
	GruLayerHead sigru_layer_15;
	DenseHeadTypedef dense_layer_16;
	LayerNormHeadTypedef layer_norm_17;
	TransCnnLayerHeadTypedef trans_conv_layer_18;
	PreluLayerHeadTypedef prelu_layer_19;
	TransCnnLayerHeadTypedef trans_conv_layer_20;
	PreluLayerHeadTypedef prelu_layer_21;
	TransCnnLayerHeadTypedef trans_conv_layer_22;
	PreluLayerHeadTypedef prelu_layer_23;
	TransCnnLayerHeadTypedef trans_conv_layer_24;
	PreluLayerHeadTypedef prelu_layer_25;
	TransCnnLayerHeadTypedef trans_conv_layer_26;
	TransCnnLayerHeadTypedef trans_conv_layer_27;
	BatchNormHeadTypedef batch_norm_28;
}ENC2ModelHeadTypedef;

typedef struct
{
	uint32_t res1_sram_size;
	uint32_t res2_sram_size;
	uint32_t res3_sram_size;
	uint32_t res4_sram_size;
	uint32_t res5_sram_size;
	uint32_t quant_sram_size;
	uint32_t in_vect_tcm_size;
	uint32_t out_vect_tcm_size;
	uint32_t rstl_1_tcm_size;
	uint32_t rstl_2_tcm_size;
	uint32_t rstl_2_sram_size;
	uint32_t bigru_hstate_size;
	uint32_t sigru_hstate_size;
	uint32_t arrange_size;

	uint32_t res1_sram_addr;
	uint32_t res2_sram_addr;
	uint32_t res3_sram_addr;
	uint32_t res4_sram_addr;
	uint32_t res5_sram_addr;
	uint32_t quant_sram_addr;
	uint32_t bigru_hstate_addr;
	uint32_t sigru_hstate_addr;
	uint32_t in_vect_tcm_addr;
	uint32_t out_vect_tcm_addr;
	uint32_t rstl_1_tcm_addr;
	uint32_t rstl_2_tcm_addr;
	uint32_t rstl_2_sram_addr;
	uint32_t max_para_fram;
} DpcrnMemParamTypedef;

#pragma pack()

bool get_nn_denoise_model_info(uint32_t dnn_task_pram_ptr);
extern DpcrnMemParamTypedef *get_dpcrn_mem_param(void);
#endif