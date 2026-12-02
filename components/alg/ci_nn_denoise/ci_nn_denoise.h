#ifndef __CI_NN_DENOISE_H__
#define __CI_NN_DENOISE_H__

#include "stdint.h"
#include "dnn_model_load.h"
// #include "ci130x_base_algebra_instr.h"

#define CNN_LAYER_NUM 5
#define DECNN_LAYER_NUM 6

#define NN_DENOISE_PARA_FRAME 1

#define IN_DATA_CHECK 0

#define LAYER_NORMAL_STATE 1

typedef struct
{
	bool noise_est_debug;
}noise_est_config_t;

typedef struct
{
	int denoise_mode; 
	int denoise_version; 
	float denoise_beta;
	float denoise_ratio_upper_limit;
	float denoise_ratio_lower_limit;
	bool denoise_beta_adaptive_mode; 
	float denoise_highest_ratio;
	float denoise_sec_highest_ratio;
    float denoise_sec_lowest_ratio;
    float denoise_lowest_ratio;
	float denoise_energy_highest_thr;
	float denoise_energy_sec_highest_thr;
    float denoise_energy_sec_lowest_thr;
	float denoise_energy_lowest_thr;
    float denoise_beta_enable_thr;
}nn_denoise_param_config_t;

typedef enum
{
    DATA_IN_TCM = 1,
    DATA_IN_SRAM
} e_data_save_type;

typedef struct
{
    uint32_t load_model_layer_base_flash_addr;   //每层模型加载基地址
    uint32_t load_model_layer_flash_addr_offset; //每层模型当前加载地址,跟分批有关，不分批则为0
    uint32_t load_model_layer_cur_sram_addr;     //加载权重到sram地址, 预留，后续用上需要分配内存
    uint32_t dnn_dst_wt_offset;                  //模型加载偏移
    DnnWBitWidth_t w_bitwidth;                   //模型的数据位宽
    uint32_t load_batch_num;                     //每层加载的总批次数，每层一样
    uint16_t load_one_batch_dim;                 //每批加载的dim数(维度)，每层不一样
    uint16_t load_last_batch_dim;                //最后一批加载的dim数(维度)，每层不一样
    uint32_t load_batch_cnt;                     //每层当前加载的批次计数，每层开始清零
    uint32_t dnn_weight_seg_size;                //分批加载时，每批加载8bit的模型大小 dnn_weight_seg_size=in_vector_wsize*load_one_batch_dim
    uint32_t dnn_weight_seg_size_last;           //分批加载8bit时,最后一批的模型大小
    uint32_t weight_seg_size;                    //分批加载时，每次加载模型大小，每次计算加载模型时用的大小
    LoadModelFromType_t load_model_from_type;    //load的数据从flash还是sram
    uint32_t dnn_layer_weight_offset;            //当前层权重在AB-buffer的偏移
    uint32_t dnn_load_weight_size;               //当前层需要加载的权重大小(为0时则当前层不需要加载，可能会提前加载后面几层权重，注意跟dnn_layer_weight_size区分)
    uint32_t dnn_layer_weight_size;              //当前层模型大小(解压后的)
                                                 // ci_npu_w_buffer_index_t cur_tcm_aviable_index; //当前模型存放于哪个tcm （ab）buffer中
} DpcrnLoadModelParamTypedef;

typedef struct
{
    uint16_t in_dim;
    uint16_t in_height;
    DpcrnLoadModelParamTypedef dpcrn_load_model_param;
} PreluCalcParamTypedef;

typedef struct
{
    bool in_dqt_mode;              //输入量化模式 False固定量化，True分段量化
    bool out_dqt_mode;             //输出量化模式 False固定量化，True分段量化
    uint8_t in_data_bitwidth;      //输入数据的位宽, 1 是8比特，2是16比特
    uint8_t out_data_bitwidth;     //输出数据位宽(量化):1 是8比特，2是16比特
    uint16_t in_channel;           //输入层卷积通道数
    uint16_t out_channel;          //输出层卷积通道数
    uint16_t in_height;            //输入height维度(频率维度)大小
    uint16_t out_height;           //输出height维度大小
    uint8_t stride_height;         //height维度方向的步长
    uint8_t kernel_height;         //height方向卷积核kernel大小
    uint8_t kernel_frame;          //帧方向卷积核大小
    uint8_t pad_head;              //首位补零个数
    uint8_t pad_tail;              //末位补零个数
    uint16_t in_seg_dim;           //输入分段维度
    uint16_t out_seg_dim;          //输出分度维度
    uint16_t in_seg_num;           //输入分段数量
    uint16_t out_seg_num;          //输出分段数量
    uint16_t seg_frame_size;       //输入分段数据长度
    uint16_t in_vector_dsize;      //每次mac计算需要的数据长度
    uint16_t in_vector_wsize;      //每次mac计算需要的权重长度
    uint16_t data_frame_size;      //每层单帧数据大小（带dqt）
    bool res_layer;                //是否为残差层标志
    uint32_t addr_cur_indata_ptr;  //输入数据地址
    uint32_t addr_cur_outdata_ptr; //输出数据地址
    uint32_t addr_cur_sram_indata_ptr; //输出数据地址
    // uint32_t res_data_sram_ptr;     //残差数据地址
    e_data_save_type in_data_save_type;  //输入数据存储位置
    e_data_save_type out_data_save_type; //输出数据存储位置
    bool bias_en;
    bool relu_en;
    uint16_t clac_height; //第一层卷积模型参数展开，按照一次mac运算输出多个height

    PreluCalcParamTypedef prelu_typedef;
    DpcrnLoadModelParamTypedef dpcrn_load_model_param;
} DpcrnCnnCalcParamTypedef;

typedef struct
{
    uint32_t gamma;
    uint32_t gamma_dqt;
    uint32_t beta;
    uint32_t beta_dqt;
} LayerNormWeigght;

typedef struct
{
    bool in_dqt_mode;              //输入量化模式 False固定量化，True分段量化
    bool out_dqt_mode;             //输出量化模式 False固定量化，True分段量化
    uint8_t in_data_bitwidth;      //输入数据的位宽, 1 是8比特，2是16比特
    uint8_t out_data_bitwidth;     //输出数据位宽(量化):1 是8比特，2是16比特
    uint16_t in_dim;               //输入数据通道维度
    uint16_t in_height;            //输入数据height/频率维度
    uint32_t addr_cur_indata_ptr;  //输入数据地址
    uint32_t addr_cur_outdata_ptr; //输出数据地址
    uint16_t data_frame_size;      //每层单帧数据大小（带dqt）
    DpcrnLoadModelParamTypedef dpcrn_load_model_param;
    LayerNormWeigght layer_norm_weight;
} DpcrnLayerNormalCalcParamTypedef;

typedef struct
{
    bool in_dqt_mode;             //输入量化模式 False固定量化，True分段量化
    bool out_dqt_mode;            //输出量化模式 False固定量化，True分段量化
    uint8_t in_data_bitwidth;     //输入数据的位宽, 1 是8比特，2是16比特
    uint8_t out_data_bitwidth;    //输出数据位宽(量化):1 是8比特，2是16比特
    uint16_t in_dim;              //输入维度
    uint16_t in_seg_dim;          //输入分段维度
    uint16_t in_seg_num;          //输入分段数
    uint16_t hid_dim;             //隐藏层维度
    uint8_t gru_gate_num;         //gru门数量，默认为3
    uint32_t addr_cur_indata_ptr; //输入数据地址
    uint32_t addr_cur_inresdata_ptr;
    uint32_t in_resdata_num;
    uint32_t in_vector_dsize;
    uint32_t in_vector_wsize;
    uint32_t seg_frame_size;       //一段输入MAC数据大小
    uint32_t data_frame_size;      //一帧数据大小
    uint32_t addr_cur_outdata_ptr; //输出数据地址
    uint16_t fz_in_dim;            //前向更新门输入维度
    uint16_t fz_lstm_dim;          //前向更新门循环维度
    uint16_t fz_out_dim;           //前向更新门段数
    uint16_t fr_in_dim;            //前向重置门输入维度
    uint16_t fr_lstm_dim;          //前向重置门循环维度
    uint16_t fr_out_dim;           //前向重置门段数
    uint16_t fh_in_dim;            //前向隐藏门输入维度
    uint16_t fh_lstm_dim;          //前向隐藏门循环维度
    uint16_t fh_out_dim;           //前向隐藏门段数
    uint16_t bz_in_dim;            //后向更新门输入维度
    uint16_t bz_lstm_dim;          //后向更新门循环维度
    uint16_t bz_out_dim;           //后向更新门段数
    uint16_t br_in_dim;            //后向重置门输入维度
    uint16_t br_lstm_dim;          //后向重置门循环维度
    uint16_t br_out_dim;           //后向重置门段数
    uint16_t bh_in_dim;            //后向隐藏门输入维度
    uint16_t bh_lstm_dim;          //后向隐藏门循环维度
    uint16_t bh_out_dim;           //后向隐藏门段数
    uint16_t in_height;            //输入height数
    bool res_layer;                //输出是否为残差层
    bool relu_en;
    bool bias_en;

    DpcrnLoadModelParamTypedef dpcrn_load_model_param;

} DpcrnGruCalcParamTypedef;
typedef struct
{
    bool in_dqt_mode;          //输入量化模式 False固定量化，True分段量化
    bool out_dqt_mode;         //输出量化模式 False固定量化，True分段量化
    uint8_t in_data_bitwidth;  //输入数据的位宽, 1 是8比特，2是16比特
    uint8_t out_data_bitwidth; //输出数据位宽(量化):1 是8比特，2是16比特
    uint16_t in_dim;           //输入数据维度
    uint16_t in_seg_dim;       //输入分段维度
    uint16_t in_seg_num;       //输入分段数
    uint16_t out_dim;          //输出数据维度
    uint16_t out_seg_dim;      //输出数据分段长度
    uint16_t out_seg_num;      //输出数据分段数量
    uint16_t in_height;
    uint32_t addr_cur_indata_ptr;  //输入数据地址
    uint32_t addr_cur_outdata_ptr; //输出数据地址
    uint16_t in_vector_dsize;      //每次mac计算需要的数据长度
    uint16_t in_vector_wsize;      //每次mac计算需要的权重长度
    uint16_t seg_frame_size;       //每段数据大小
    uint16_t data_frame_size;      //每层一帧数据大小
    bool bias_en;
    bool relu_en;
    DpcrnLoadModelParamTypedef dpcrn_load_model_param;

} DpcrnDenseCalcParamTypedef;

typedef struct
{
    bool in_dqt_mode;                     //输入量化模式 False固定量化，True分段量化
    bool out_dqt_mode;                    //输出量化模式 False固定量化，True分段量化
    uint8_t in_data_bitwidth;             //输入数据的位宽, 1 是8比特，2是16比特
    uint8_t out_data_bitwidth;            //输出数据位宽(量化):1 是8比特，2是16比特
    uint16_t in_channel;                  //输入层卷积通道数
    uint16_t out_channel;                 //输出层卷积通道数
    uint16_t in_height;                   //输入height维度(频率维度)大小
    uint16_t out_height;                  //输出height维度大小
    uint8_t stride_height;                //height维度方向的步长
    uint8_t expand_height;                //height维度方向的膨胀系数
    uint8_t kernel_height;                //height方向卷积核kernel大小
    uint8_t kernel_frame;                 //帧方向卷积核大小
    uint8_t pad_head;                     //首位补零个数
    uint8_t pad_tail;                     //末位补零个数
    uint16_t in_seg_dim;                  //输入分段维度
    uint16_t out_seg_dim;                 //输出分度维度
    uint16_t in_seg_num;                  //输入分段数量
    uint16_t out_seg_num;                 //输出分段数量
    uint16_t seg_frame_size;              //输入分段数据长度
    uint16_t in_vector_dsize;             //每次mac计算需要的数据长度
    uint16_t in_vector_wsize;             //每次mac计算需要的权重长度
    uint16_t data_frame_size;             //每层单帧数据大小（带dqt）
    bool res_layer;                       //是否为残差层标志
    uint32_t out_data_res_num;            //输出浮点数据时，需要多少层的残差数据相加
    uint32_t addr_cur_indata_ptr;         //输入数据地址
    uint32_t addr_cur_inresdata_ptr;      //输入残差数据地址
    uint32_t addr_cur_outdata_ptr;        //输出数据地址
    uint32_t addr_cur_indata_arrange_ptr; //输入数据重排地址

    e_data_save_type in_data_save_type;  //输入数据存储位置
    e_data_save_type out_data_save_type; //输出数据存储位置
    bool bias_en;
    bool relu_en;
    bool quant_en;
    PreluCalcParamTypedef prelu_typedef;
    DpcrnLoadModelParamTypedef dpcrn_load_model_param;
} DpcrnDcnnCalcParamTypedef;

typedef struct
{
    DpcrnLayerNormalCalcParamTypedef layer_norm_1;

    //DPCRN 的卷积 的每一层参数的数组
    DpcrnCnnCalcParamTypedef *conv_layer;

    DpcrnGruCalcParamTypedef bigru_l5;
    DpcrnDenseCalcParamTypedef dense_l6;
    DpcrnLayerNormalCalcParamTypedef layer_norm_l7;

    DpcrnGruCalcParamTypedef sigru_l8;
    DpcrnDenseCalcParamTypedef dense_l9;
    DpcrnLayerNormalCalcParamTypedef layer_norm_l10;

    //DPCRN 的反卷积 的每一层参数的数组
    DpcrnDcnnCalcParamTypedef *deconv_layer;
} Dpcrn49kModelTyedef;


typedef struct 
{
    DpcrnLayerNormalCalcParamTypedef batch_norm_1;

    //DPCRN 的卷积 的每一层参数的数组
    DpcrnCnnCalcParamTypedef *conv_layer;

    DpcrnGruCalcParamTypedef bigru;
    DpcrnDenseCalcParamTypedef dense_1;
    DpcrnLayerNormalCalcParamTypedef layer_norm_1;

    DpcrnGruCalcParamTypedef sigru;
    DpcrnDenseCalcParamTypedef dense_2;
    DpcrnLayerNormalCalcParamTypedef layer_norm_2;

    //DPCRN 的反卷积 的每一层参数的数组
    DpcrnDcnnCalcParamTypedef *deconv_layer;
    DpcrnLayerNormalCalcParamTypedef batch_norm_2;

    //降噪参数
    nn_denoise_param_config_t nn_denosie_param;

}Dpcrn80kModelTyedef;
/**
 * @brief gru 1个height3门（更新门、隐藏门、重置门）计算的接口
 * 
 * @param gru_ptr gru层信息结构体指针
 * @param input_addr 输入数据地址
 * @param input_dim 输入数据维度
 * @param h_state_addr 隐藏层数据地址
 * @param h_state_dim 隐藏层维度
 * @param in_vect_tcm MAC计算x数据存放TCM地址
 * @param in_vect_sram 量化的SRAM地址
 * @param addr_wtcm MAC计算w模型存放TCM地址
 * @param z_out_dim 更新门输出维度
 * @param r_out_dim 隐藏门输出维度
 * @param h_out_dim 重置门输出维度
 * @param out_vector_addr MAC计算结果存放TCM地址
 * @return  false:失败  true:成功
 */
bool bigru_process(DpcrnGruCalcParamTypedef *bigru_ptr,
                   uint32_t input_addr,
                   uint32_t input_dim,
                   uint32_t h_state_addr,
                   uint32_t h_state_dim,
                   uint32_t in_vect_tcm,
                   uint32_t in_vect_sram,
                   uint32_t addr_wtcm,
                   uint32_t z_out_dim,
                   uint32_t r_out_dim,
                   uint32_t h_out_dim,
                   uint32_t out_vector_addr);

/**
 * @brief gru 1个height3门（更新门、隐藏门、重置门）计算的接口
 * 
 * @param gru_ptr gru层信息结构体指针
 * @param input_addr 输入数据地址
 * @param input_dim 输入数据维度
 * @param h_state_addr 隐藏层数据地址
 * @param h_state_dim 隐藏层维度
 * @param in_vect_tcm MAC计算x数据存放TCM地址
 * @param in_vect_sram 量化的SRAM地址
 * @param addr_wtcm MAC计算w模型存放TCM地址
 * @param z_out_dim 更新门输出维度
 * @param r_out_dim 隐藏门输出维度
 * @param h_out_dim 重置门输出维度
 * @param out_vector_addr MAC计算结果存放TCM地址
 * @return  false:失败  true:成功
 */
bool sigru_process(DpcrnGruCalcParamTypedef *sigru_ptr,
                   uint32_t input_addr,
                   uint32_t input_dim,
                   uint32_t h_state_addr,
                   uint32_t h_state_dim,
                   uint32_t in_vect_tcm,
                   uint32_t in_vect_sram,
                   ci_npu_w_buffer_index_t *w_buffer_list,
                   uint32_t z_out_dim,
                   uint32_t r_out_dim,
                   uint32_t h_out_dim,
                   uint32_t out_vector_addr);

/**
 * @brief 支持分批搬运模型、并行计算多帧bigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param w_buffer_index A/B TCM BUFFER编号
 * @param frame_cnt 帧计数
 * @param load_batch_cnt 模型加载计数
 * @param load_batch_num 模型加载总次数
 */
void dpcrn_bigru_frame_process(DpcrnGruCalcParamTypedef *bigru_ptr,
                               ci_npu_w_buffer_index_t w_buffer_index,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num);

void dpcrn_bigru(DpcrnGruCalcParamTypedef *bigru_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr);

/**
 * @brief 支持分批搬运模型、并行计算多帧bigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param w_buffer_index A/B TCM BUFFER编号
 * @param frame_cnt 帧计数
 * @param load_batch_cnt 模型加载计数
 * @param load_batch_num 模型加载总次数
 */
void dpcrn_sigru_frame_process(DpcrnGruCalcParamTypedef *sigru_ptr,
                               ci_npu_w_buffer_index_t *w_buffer_list,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num);

/**
 * @brief 支持分批搬运模型、并行计算多帧sigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param gru_next_ptr 下一层的参数信息
 */
void dpcrn_sigru(DpcrnGruCalcParamTypedef *sigru_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr);

void dpcrn_dense_frame_process(DpcrnDenseCalcParamTypedef *dense_ptr,
                               ci_npu_w_buffer_index_t w_buffer_index,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num);

/**
 * @brief 支持分批搬运模型、并行计算多帧dense的接口
 * 
 * @param dense_ptr 当前层的参数信息
 * @param dense_next_ptr 下一层的参数信息
 */
void dpcrn_dense(DpcrnDenseCalcParamTypedef *dense_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr);

void *ci_nn_denoise_create(void *module_config);
int ci_nn_denoise_version(void);
bool ci_nn_denoise_deal(void *handle, float *fft_in, float *fft_out, float noise_log_energy);

bool dpcrn_model_load(DpcrnLoadModelParamTypedef *dpcrnLoadModeParam_ptr);
void load_bigru_model();

bool input_layernormal(DpcrnLayerNormalCalcParamTypedef *p_ln, float *fft_in);
bool gru_layernormal_v2(DpcrnLayerNormalCalcParamTypedef *p_ln);
bool gru_layernormal(DpcrnLayerNormalCalcParamTypedef *p_ln);

bool prelu_process(PreluCalcParamTypedef *prelu_ptr, uint32_t data_addr);
bool prelu_process_cnnlayer1(PreluCalcParamTypedef *prelu_ptr, uint32_t data_addr, uint16_t clac_height);

void cnn_layer_0_process(DpcrnCnnCalcParamTypedef *ptr);
bool cnn_layer1_process(DpcrnCnnCalcParamTypedef *ptr,int cnn_idx);
bool cnn_layer_process(DpcrnCnnCalcParamTypedef *ptr,int cnn_idx);

void decnn_layer_0_process(DpcrnDcnnCalcParamTypedef *ptr);
bool decnn_layer_process(Dpcrn80kModelTyedef *ptr, uint8_t deconv_layer);
bool decnn_layer_process_v2(Dpcrn80kModelTyedef *ptr, uint8_t deconv_layer);

void dpcrn_add_layernorml7_with_convlayer3(DpcrnCnnCalcParamTypedef *conv_layer,
                                           DpcrnLayerNormalCalcParamTypedef *ln_ptr);

void dpcrn_add_layernorml10_with_convlayer3(DpcrnCnnCalcParamTypedef *conv_layer,
                                            DpcrnLayerNormalCalcParamTypedef *ln_ptr);
#endif