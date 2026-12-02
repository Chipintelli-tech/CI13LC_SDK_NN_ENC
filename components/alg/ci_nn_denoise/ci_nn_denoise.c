#include "ci_nn_denoise.h"
#include "ci_nn_denoise_model_load.h"
#include "ci_nn_denoise_test_audio.h"
#include "ci13lc_nn_cbb.h"
#include "dnn_task_manage.h"
#include "string.h"
#include "ci_flash_data_info.h"

#define LN1_DEBUG 0
#define CNN1_DEBUG 0
#define DCNN_LAYER_DEBUG 0
#define DENUG_DPCRN_CNN 1
#define DENUG_DPCRN_DECNN 1
#define DENUG_DPCRN_GRU_NN 1
#define DENUG_GRU_DENSE_NN 1
#define DENUG_GRU_NORMAL_NN 1
#define DENUG_GRU_ADD_NN 1
#define DENUG_GRU_PRINT 0
#define DENUG_GRU_MODEL_PRINT 0
#define DCNN_LAYER_NUM 6

#define FIX_FFT_DPCRN 0
#define MAX_QUENT_LEN 128

#define NPU_CMPT_IN_BUFFER_ADDR (0x1fff8000) //NPU的TCM从哪个地址开始
#define FRM_SHIFT (256)
#define FREQ_SIZE (FRM_SHIFT + 1)
#define EPSILON (0.001f)
#define WIDTH (32)
#define CHANNELS (48)
#define SCALES_INT (1024.0f)
#define DQT_FAETURE (0.0009765625f) //(1.0f/SCALES_INT)
#define CI_NN_DENOISE_VERSION (20008)
#define DIV_SCALE (3.0518509475997192297128208258309e-5f) //(1.0f/32767.0f)
#define PRELU_DQT (1.0f / 127.0f)
#define MAX_VAL (31.999f)
#define MIN_VAL (-32.0f)

#define MAX_VAL_INT16 (32767.0f)
#define MIN_VAL_INT16 (-32768.0f)
// #define MAX_NPU_FLOAT_TO_INT16_NUM  (256)//每次float到int只能最多256个
#define TIME_CONT_EN        0
#define TIME_ALL_CONT_EN    0
#define USE_DPCRN_TANH_TAB 0 //开启后多耗时100us

typedef struct
{
    uint8_t buffer_num;
    uint8_t layer_num_of_model;
    unsigned short size;
} ci_denoise_nn_model_load_info;

ci_denoise_nn_model_load_info model_load_info;
ci_denoise_nn_model_load_info model_load_done_info;
uint8_t buffer_num_denoise_nn_load = 0;
float fix_dqt[2] = {0.00097656, 0.00097656};

volatile int g_nn_denoise_enable = 1;

//nn降噪使能
void ci_nn_denoise_set_enable(int enable)
{
    g_nn_denoise_enable = enable;
}

/**
 * @brief 转置卷积第6层BN
 * 
 * @param p_ln BN层权重
 * @param deconv_layer 转置卷积结构体
 * @return  false:失败  true:成功
 */
#pragma GCC optimize("O3")
bool dcnn6_bn_process(DpcrnLayerNormalCalcParamTypedef *p_ln, DpcrnDcnnCalcParamTypedef *deconv_layer)
{
    
    const float *w = p_ln->layer_norm_weight.gamma;
    const float *b = p_ln->layer_norm_weight.beta;
    float *fft_bn = (float *)deconv_layer->addr_cur_outdata_ptr;
    uint16_t dims = deconv_layer->out_height;

    for (int i = 0; i < dims; i++)
    {
        fft_bn[i] = fft_bn[i] * w[i] + b[i];
        #if  DCNN_LAYER_DEBUG
        mprintf(" i %d %d \r\n", i, (int)(fft_bn[i]*10000));
        #endif
    }  

    return true;
}

float Softplus(float *x)
{
    for (int i = 0; i < FREQ_SIZE; i++)
    {
        x[i] = logf(1.0f + npu_exp(x[i])); //exp
    }
}
/**
 * @brief 最后一层mask计算
 * 
 * @param fft_in 原始输入fft
 * @param demask 转置卷积输出mask
 * @param fft_out 输出ft
 * @param frame_cnt 并行帧数
 * @return  false:失败  true:成功
 */
bool finnal_mask_process(float *fft_in, float *demask, float *fft_out, uint32_t frame_cnt)
{
    if (fft_in == NULL || demask == NULL || fft_out == NULL)
    {
        return false;
    }
    for (int i = 0; i < FREQ_SIZE * frame_cnt; i++)
    {
        float tmp1 = fft_in[2 * i] * demask[2 * i] - fft_in[2 * i + 1] * demask[2 * i + 1];
        float tmp2 = fft_in[2 * i] * demask[2 * i + 1] + fft_in[2 * i + 1] * demask[2 * i];
        fft_out[2 * i] = tmp1 * 32767.0f;
        fft_out[2 * i + 1] = tmp2 * 32767.0f;
    }
    return true;
}

int ci_nn_denoise_version(void)
{
    return CI_NN_DENOISE_VERSION;
}

static inline float ci_sqrt_f32(float x)
{
    register float y;
    asm volatile("fsqrt.s %0,%1"
                 : "=f"(y)
                 : "f"(x));
    return y;
}


#if USE_DPCRN_TANH_TAB
//x取值0~1，步长为0.01
float dpcrn_tansig_table[101] =
{
    0.000000, 0.009999, 0.019997, 0.029991, 0.039979, 0.049958, 0.059927, 0.069883, 0.079823, 0.089746,
    0.099668, 0.109557, 0.119430, 0.129276, 0.139093, 0.148878, 0.158630, 0.168347, 0.178028, 0.187670,
    0.197273, 0.206835, 0.216353, 0.225827, 0.235255, 0.244635, 0.253967, 0.263248, 0.272478, 0.281655,
    0.290778, 0.299846, 0.308858, 0.317812, 0.327349, 0.336371, 0.345327, 0.354215, 0.363033, 0.371779,
    0.380452, 0.389050, 0.397571, 0.406014, 0.414377, 0.422659, 0.430859, 0.438975, 0.447006, 0.454951,
    0.462117, 0.470572, 0.478303, 0.485947, 0.493506, 0.500979, 0.508367, 0.515670, 0.522889, 0.530024,
    0.537075, 0.544044, 0.550931, 0.557736, 0.564460, 0.571104, 0.577669, 0.585435, 0.592190, 0.598871,
    0.605447, 0.611927, 0.618311, 0.624598, 0.630787, 0.636878, 0.642871, 0.648766, 0.654563, 0.660262,
    0.665864, 0.671369, 0.676777, 0.682089, 0.687306, 0.692428, 0.697456, 0.702391, 0.707233, 0.711984,
    0.716644, 0.721214, 0.725695, 0.730088, 0.734394, 0.738613, 0.742747, 0.746797, 0.750763, 0.754646,
    0.761594
};
#endif

static float tansig_table[201] = {
0.000000f, 0.039979f, 0.079830f, 0.119427f, 0.158649f,
0.197375f, 0.235496f, 0.272905f, 0.309507f, 0.345214f,
0.379949f, 0.413644f, 0.446244f, 0.477700f, 0.507977f,
0.537050f, 0.564900f, 0.591519f, 0.616909f, 0.641077f,
0.664037f, 0.685809f, 0.706419f, 0.725897f, 0.744277f,
0.761594f, 0.777888f, 0.793199f, 0.807569f, 0.821040f,
0.833655f, 0.845456f, 0.856485f, 0.866784f, 0.876393f,
0.885352f, 0.893698f, 0.901468f, 0.908698f, 0.915420f,
0.921669f, 0.927473f, 0.932862f, 0.937863f, 0.942503f,
0.946806f, 0.950795f, 0.954492f, 0.957917f, 0.961090f,
0.964028f, 0.966747f, 0.969265f, 0.971594f, 0.973749f,
0.975743f, 0.977587f, 0.979293f, 0.980869f, 0.982327f,
0.983675f, 0.984921f, 0.986072f, 0.987136f, 0.988119f,
0.989027f, 0.989867f, 0.990642f, 0.991359f, 0.992020f,
0.992631f, 0.993196f, 0.993718f, 0.994199f, 0.994644f,
0.995055f, 0.995434f, 0.995784f, 0.996108f, 0.996407f,
0.996682f, 0.996937f, 0.997172f, 0.997389f, 0.997590f,
0.997775f, 0.997946f, 0.998104f, 0.998249f, 0.998384f,
0.998508f, 0.998623f, 0.998728f, 0.998826f, 0.998916f,
0.999000f, 0.999076f, 0.999147f, 0.999213f, 0.999273f,
0.999329f, 0.999381f, 0.999428f, 0.999472f, 0.999513f,
0.999550f, 0.999585f, 0.999617f, 0.999646f, 0.999673f,
0.999699f, 0.999722f, 0.999743f, 0.999763f, 0.999781f,
0.999798f, 0.999813f, 0.999828f, 0.999841f, 0.999853f,
0.999865f, 0.999875f, 0.999885f, 0.999893f, 0.999902f,
0.999909f, 0.999916f, 0.999923f, 0.999929f, 0.999934f,
0.999939f, 0.999944f, 0.999948f, 0.999952f, 0.999956f,
0.999959f, 0.999962f, 0.999965f, 0.999968f, 0.999970f,
0.999973f, 0.999975f, 0.999977f, 0.999978f, 0.999980f,
0.999982f, 0.999983f, 0.999984f, 0.999986f, 0.999987f,
0.999988f, 0.999989f, 0.999990f, 0.999990f, 0.999991f,
0.999992f, 0.999992f, 0.999993f, 0.999994f, 0.999994f,
0.999994f, 0.999995f, 0.999995f, 0.999996f, 0.999996f,
0.999996f, 0.999997f, 0.999997f, 0.999997f, 0.999997f,
0.999997f, 0.999998f, 0.999998f, 0.999998f, 0.999998f,
0.999998f, 0.999998f, 0.999999f, 0.999999f, 0.999999f,
0.999999f, 0.999999f, 0.999999f, 0.999999f, 0.999999f,
0.999999f, 0.999999f, 0.999999f, 0.999999f, 0.999999f,
1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f,
1.000000f, 1.000000f, 1.000000f, 1.000000f, 1.000000f,
1.000000f,
};


//浮点符号注入
static inline float ci_fsgnj_f32(float x, float sign_f)
{
    register float y;
    asm volatile("fsgnj.s %0,%1,%2"
                 : "=f"(y)
                 : "f"(x), "f"(sign_f));
    return y;
}

//浮点符号注入
static inline float ci_fmin_f32(float x1, float x2)
{
    register float min;
    asm volatile("fmin.s %0,%1,%2"
                 : "=f"(min)
                 : "f"(x1), "f"(x2));
    return min;
}

static inline float ci_fmax_f32(float x1, float x2)
{
    register float max;
    asm volatile("fmax.s %0,%1,%2"
                 : "=f"(max)
                 : "f"(x1), "f"(x2));
    return max;
}

//浮点四舍五入到int32
#define __RV_FLOAT_COV_TO_INT_RNE(f)      \
    ({                                    \
        int32_t result;                   \
        float __f = (float)f;             \
        asm volatile("fcvt.w.s %0,%1,rne" \
                     : "=r"(result)       \
                     : "f"(f));           \
        result;                           \
    })

static inline float tansig_approx(float x)
{
    int i;
    float y, dy;
    float sign = 1.0f;
/* Tests are reversed to catch NaNs */


    float abs_x = fabsf(x) / 8.0f;
    abs_x = ci_fmin_f32(abs_x, 1.0f);
#if USE_DPCRN_TANH_TAB
    if (abs_x <= 0.125)
    {
        abs_x = dpcrn_tansig_table[(int)(800.0f * abs_x + 0.5f)];
    }
    else
#endif
    {
        abs_x = tansig_table[(int)(200.0f * abs_x + 0.5f)];
    }

    y = ci_fsgnj_f32(abs_x, x);
    return y;
}

static inline float one_float_saturate(float f_src, float min, float max)
{
    float f_tmp = ci_fmin_f32(f_src, max);
    f_tmp = ci_fmax_f32(f_tmp, min);
    return f_tmp;
}

static float hard_sigmoid(float x)
{
    float r = 0.0f;
    float abs_x = fabsf(x) * 0.2f;
    abs_x = ci_fmin_f32(abs_x, 0.5f);
    r = ci_fsgnj_f32(abs_x, x) + 0.5f;
    return r;
}

static float sigmoid_table[201] =
{
    0.000045f, 0.000050f, 0.000055f, 0.000061f, 0.000068f,
    0.000075f, 0.000083f, 0.000091f, 0.000101f, 0.000112f,
    0.000123f, 0.000136f, 0.000151f, 0.000167f, 0.000184f,
    0.000203f, 0.000225f, 0.000248f, 0.000275f, 0.000303f,
    0.000335f, 0.000371f, 0.000410f, 0.000453f, 0.000500f,
    0.000553f, 0.000611f, 0.000675f, 0.000746f, 0.000824f,
    0.000911f, 0.001007f, 0.001113f, 0.001229f, 0.001359f,
    0.001501f, 0.001659f, 0.001833f, 0.002025f, 0.002238f,
    0.002473f, 0.002732f, 0.003018f, 0.003335f, 0.003684f,
    0.004070f, 0.004496f, 0.004967f, 0.005486f, 0.006060f,
    0.006693f, 0.007392f, 0.008163f, 0.009013f, 0.009952f,
    0.010987f, 0.012128f, 0.013387f, 0.014774f, 0.016302f,
    0.017986f, 0.019840f, 0.021881f, 0.024127f, 0.026597f,
    0.029312f, 0.032295f, 0.035571f, 0.039166f, 0.043107f,
    0.047426f, 0.052154f, 0.057324f, 0.062973f, 0.069138f,
    0.075858f, 0.083173f, 0.091123f, 0.099750f, 0.109097f,
    0.119203f, 0.130108f, 0.141851f, 0.154465f, 0.167982f,
    0.182426f, 0.197816f, 0.214165f, 0.231475f, 0.249740f,
    0.268941f, 0.289050f, 0.310026f, 0.331812f, 0.354344f,
    0.377541f, 0.401312f, 0.425557f, 0.450166f, 0.475021f,
    0.500000f, 0.524979f, 0.549834f, 0.574443f, 0.598688f,
    0.622459f, 0.645656f, 0.668188f, 0.689974f, 0.710950f,
    0.731059f, 0.750260f, 0.768525f, 0.785835f, 0.802184f,
    0.817574f, 0.832018f, 0.845535f, 0.858149f, 0.869892f,
    0.880797f, 0.890903f, 0.900250f, 0.908877f, 0.916827f,
    0.924142f, 0.930862f, 0.937027f, 0.942676f, 0.947846f,
    0.952574f, 0.956893f, 0.960834f, 0.964429f, 0.967705f,
    0.970688f, 0.973403f, 0.975873f, 0.978119f, 0.980160f,
    0.982014f, 0.983698f, 0.985226f, 0.986613f, 0.987872f,
    0.989013f, 0.990048f, 0.990987f, 0.991837f, 0.992608f,
    0.993307f, 0.993940f, 0.994514f, 0.995033f, 0.995504f,
    0.995930f, 0.996316f, 0.996665f, 0.996982f, 0.997268f,
    0.997527f, 0.997762f, 0.997975f, 0.998167f, 0.998341f,
    0.998499f, 0.998641f, 0.998771f, 0.998887f, 0.998993f,
    0.999089f, 0.999176f, 0.999254f, 0.999325f, 0.999389f,
    0.999447f, 0.999500f, 0.999547f, 0.999590f, 0.999629f,
    0.999665f, 0.999697f, 0.999725f, 0.999752f, 0.999775f,
    0.999797f, 0.999816f, 0.999833f, 0.999849f, 0.999864f,
    0.999877f, 0.999888f, 0.999899f, 0.999909f, 0.999917f,
    0.999925f, 0.999932f, 0.999939f, 0.999945f, 0.999950f,
    0.999955f
};

static inline float ci_sigmoid(float x)
{
    float y;
    int index = (int)(100.5f + 10.0f * x);
    if (index < 0)
    {
        index = 0;
    }
    else if (index > 200)
    {
        index = 200;
    }
    y = sigmoid_table[index];
    return y;
    
}

/**
 * @brief DNN模型加载函数
 * @param dpcrnLoadModeParam_ptr DNN模型加载参数结构体指针
 * @return true:成功 flase:失败 
 */
bool dpcrn_model_load(DpcrnLoadModelParamTypedef *dpcrnLoadModeParam_ptr)
{
    // npu_init();
    DnnLoadModelParamTypedef dnnLoadModeParam_ptr;
    dnnLoadModeParam_ptr.weight_seg_size = dpcrnLoadModeParam_ptr->dnn_load_weight_size;
    dnnLoadModeParam_ptr.load_model_from_type = dpcrnLoadModeParam_ptr->load_model_from_type;
    dnnLoadModeParam_ptr.load_model_layer_base_flash_addr = dpcrnLoadModeParam_ptr->load_model_layer_base_flash_addr + 0x50000000;
    dnnLoadModeParam_ptr.load_model_layer_flash_addr_offset = dpcrnLoadModeParam_ptr->load_model_layer_flash_addr_offset;
    dnnLoadModeParam_ptr.load_model_layer_cur_sram_addr = NULL;
    dnnLoadModeParam_ptr.dnn_dst_wt_offset = dpcrnLoadModeParam_ptr->dnn_dst_wt_offset;
#if DENUG_GRU_MODEL_PRINT
    mprintf("dnnLoadModeParam_ptr.weight_seg_size:%d\r\n", dnnLoadModeParam_ptr.weight_seg_size);
    mprintf("dnnLoadModeParam_ptr.load_model_from_type:%d\r\n", dnnLoadModeParam_ptr.load_model_from_type);
    mprintf("dnnLoadModeParam_ptr.load_model_layer_base_flash_addr:%x\r\n", dpcrnLoadModeParam_ptr->load_model_layer_base_flash_addr);
    // mprintf("dnnLoadModeParam_ptr.load_model_layer_base_flash_addr:%x\r\n", dnnLoadModeParam_ptr.load_model_layer_base_flash_addr);
    mprintf("dnnLoadModeParam_ptr.load_model_layer_flash_addr_offset:%x\r\n", dnnLoadModeParam_ptr.load_model_layer_flash_addr_offset);
    mprintf("load_cnt:%d\r\n", load_cnt++);
#endif
    dnn_model_load(&dnnLoadModeParam_ptr);

    return true;
}

/**
 * @brief 第一层Layernorm计算
 * 
 * @param p_ln layernorm参数结构体
 * @param fft_in 浮点fft
 * @return  false:失败  true:成功
 */
bool input_layernormal(DpcrnLayerNormalCalcParamTypedef *p_ln, float *fft_in)
{
    //使用固定layer norm0输出进行fix量化
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    uint32_t out_vect_tcm_addr = dpcrn_mem_param->out_vect_tcm_addr;
    uint32_t quant_sram_addr = dpcrn_mem_param->quant_sram_addr;
    uint32_t addr_cur_outdata_ptr = p_ln->addr_cur_outdata_ptr;

    int len_unit = p_ln->in_dim * p_ln->in_height;
    int quant_size = p_ln->in_dim * p_ln->in_height * p_ln->out_data_bitwidth;
    int8_t *gamma = (int8_t *)p_ln->layer_norm_weight.gamma;
    float *g_dqt = (float *)(p_ln->layer_norm_weight.gamma_dqt);
    int8_t *beta = (int8_t *)(p_ln->layer_norm_weight.beta);
    float *b_dqt = (float *)(p_ln->layer_norm_weight.beta_dqt);
#if 1
    float fix_scale = 1024.0;
    float fix_dqt[2] = {0.0009765625, 0.0}; // 1/1024
    uint32_t i = 0;
    float sum_layer = 0.0f;
    float sum_var = 0.0f;
    float mean_layer;
    float var_layer;
    float tmp1, tmp2;

    for (i = 0; i < len_unit; i++)
    {
        sum_layer += fft_in[i];
    }

    mean_layer = sum_layer / len_unit;

    for (i = 0; i < len_unit; i += 2)
    {
        sum_var += fft_in[i] * fft_in[i];
        sum_var += fft_in[i + 1] * fft_in[i + 1];
    }

    var_layer = sum_var / len_unit - mean_layer * mean_layer;

    float tmp3 = 1.0f / ci_sqrt_f32(var_layer + EPSILON);

#if LN1_DEBUG
    mprintf("fft_in %d %d %d\r\n", (int)(fft_in[0] * 1000), (int)(fft_in[1] * 1000), (int)(fft_in[2] * 1000));
    mprintf("sum_layer %d\r\n", (int)(sum_layer * 1000));
    mprintf("mean_layer %d\r\n", (int)(mean_layer * 1000));
    mprintf("sum_var %d\r\n", (int)(sum_var * 1000));
    mprintf("sum_var_layervar %d\r\n", (int)(var_layer * 1000));
    mprintf("tmp3 %d\r\n", (int)(tmp3 * 1000));
    mprintf("mean_layer %d\r\n", (int)(mean_layer * 1000));
    mprintf("gamma %d %d \r\n", gamma[0], gamma[1]);
    mprintf("gamma_dqt %d \r\n", (g_dqt[0] * 1000));
#endif

    float *f_data = (float *)out_vect_tcm_addr;
    for (i = 0; i < p_ln->in_height; i++)
    {
        int idx = i * 2;
        tmp1 = (fft_in[idx] - mean_layer) * gamma[idx] * g_dqt[0];
        tmp2 = (fft_in[idx + 1] - mean_layer) * gamma[idx + 1] * g_dqt[0];
        tmp1 = tmp1 * tmp3 + beta[idx] * b_dqt[0];
        tmp2 = tmp2 * tmp3 + beta[idx + 1] * b_dqt[0];
        f_data[idx] = tmp1;
        f_data[idx + 1] = tmp2;
#if LN1_DEBUG
        mprintf(" %d %d ", (int)(f_data[idx] * 10000), (int)(f_data[idx + 1] * 10000));
#endif
    }
    /* 第一层采用固16bit定量化 */
    if (p_ln->out_dqt_mode == false)
    {
        /* 参考该量化函数进行实现 , 需要先将addr_out_vector_buf1_tcm使用指令store_tcm_to_sram到sram*/
        //store_tcm_to_sram(out_vect_tcm_addr, quant_sram_addr, len_unit * sizeof(float));
        npu_store(quant_sram_addr, (uint16_t)out_vect_tcm_addr, len_unit * sizeof(float));
        /* 固定量化将sram数据量化到tcm*/
        fix_quant(quant_sram_addr, addr_cur_outdata_ptr, len_unit, fix_scale, CI_NPU_BATCH_OUT_16BIT);

        /*末尾拼接两个dqt*/
        memcpy((void *)(addr_cur_outdata_ptr + quant_size), &fix_dqt, 2 * sizeof(float));
    }
    else
    {
        mprintf("ptr->layer_norm_1 is not support dynamic quant \r\n");
    }
#endif
#if LN1_DEBUG
    int16_t *addr_cur_outdata = (int16_t *)addr_cur_outdata_ptr;
    mprintf("quant data * dqt\r\n");
    for (int i = 0; i < 514; i++)
    {
        mprintf(" %d ", (int)(addr_cur_outdata[i] * 0.0009765625 * 10000));
    }
#endif
    return true;
}
#if LAYER_NORMAL_STATE
/**
 * @brief 其他层Layernorm计算 更节约内存
 * 
 * @param p_ln layernorm参数结构体
 * @param fft_in 浮点fft
 * @return  false:失败  true:成功
 */
bool gru_layernormal_v2(DpcrnLayerNormalCalcParamTypedef *p_ln)
{
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    int layernormal_frame_number = dpcrn_mem_param->max_para_fram;

    uint32_t dqt_size = 2 * sizeof(float);
    //一帧的输入数据大小
    uint32_t input_one_frame_size = p_ln->in_height * (p_ln->in_dim * p_ln->in_data_bitwidth + dqt_size);
    //一帧的输出数据大小
    uint32_t output_one_frame_size = input_one_frame_size;
    // uint32_t out_vect_tcm_addr = p_ln->addr_cur_indata_ptr + NN_DENOISE_PARA_FRAME * input_one_frame_size; //量化前的浮点结果存到这里rstl_1_tcm_addr输入的后面
    uint32_t out_vect_tcm_addr = dpcrn_mem_param->rstl_1_tcm_addr; //量化前的浮点结果存到这里rstl_1_tcm_addr
    uint32_t quant_sram_addr = dpcrn_mem_param->quant_sram_addr;
    uint32_t addr_cur_outdata_ptr = p_ln->addr_cur_outdata_ptr; //量化后的16bit也到这里rstl_2_tcm_addr，使用不同的地址偏移
    int len_unit = p_ln->in_dim * p_ln->in_height;
    int quant_size = p_ln->in_dim * p_ln->in_height * p_ln->out_data_bitwidth;
    int8_t *gamma = (int8_t *)p_ln->layer_norm_weight.gamma;
    float *g_dqt = (float *)(p_ln->layer_norm_weight.gamma_dqt);
    int8_t *beta = (int8_t *)(p_ln->layer_norm_weight.beta);
    float *b_dqt = (float *)(p_ln->layer_norm_weight.beta_dqt);

    float fix_scale = 1024.0;
    float fix_dqt[2] = {0.0009765625, 0.0}; // 1/1024
    uint32_t i = 0, j = 0;
    float sum_layer = 0.0f;
    float sum_var = 0.0f;
    float mean_layer;
    float var_layer;
    float tmp1, tmp2, tmp4, tmp5;
    uint32_t dqt_type = CI_NPU_BATCH_OUT_16BIT;

    //并行帧
    for (int layernormal_frame_cnt = 0; layernormal_frame_cnt < layernormal_frame_number; layernormal_frame_cnt++)
    {
        uint32_t cur_frame_indata_addr = p_ln->addr_cur_indata_ptr + layernormal_frame_cnt * input_one_frame_size;
        uint32_t cur_outdata_addr = addr_cur_outdata_ptr + layernormal_frame_cnt * output_one_frame_size;
        for (int height_cnt = 0; height_cnt < p_ln->in_height; height_cnt++)
        {
            int16_t *in_data = (int16_t *)(cur_frame_indata_addr+height_cnt*(p_ln->in_dim * p_ln->in_data_bitwidth + dqt_size));
            float *in_dqt = (float *)(in_data + p_ln->in_dim);

            sum_layer = 0;
            sum_var = 0;
            float *f_data = (float *)out_vect_tcm_addr;
            for (int dim_cnt = 0; dim_cnt < p_ln->in_dim; dim_cnt+=4)
            {
                f_data[dim_cnt] = in_data[dim_cnt] * in_dqt[0];
                f_data[dim_cnt + 1] = in_data[dim_cnt + 1] * in_dqt[0];
                f_data[dim_cnt + 2] = in_data[dim_cnt + 2] * in_dqt[0];
                f_data[dim_cnt + 3] = in_data[dim_cnt + 3] * in_dqt[0];
                sum_layer += f_data[dim_cnt] + f_data[dim_cnt + 1] + f_data[dim_cnt + 2] + f_data[dim_cnt + 3];
            }
            mean_layer = sum_layer / p_ln->in_dim;

            for (int dim_cnt = 0; dim_cnt < p_ln->in_dim; dim_cnt+=4)
            {
                sum_var += f_data[dim_cnt] * f_data[dim_cnt];
                sum_var += f_data[dim_cnt + 1] * f_data[dim_cnt + 1];
                sum_var += f_data[dim_cnt + 2] * f_data[dim_cnt + 2];
                sum_var += f_data[dim_cnt + 3] * f_data[dim_cnt + 3];
            }
            var_layer = sum_var / (float)p_ln->in_dim - mean_layer * mean_layer;

            float tmp3 = 1.0f / ci_sqrt_f32(var_layer + 1e-8f);
            for (int dim_cnt = 0; dim_cnt < p_ln->in_dim; dim_cnt+=4)
            {
                tmp1 = (f_data[dim_cnt] - mean_layer) * gamma[dim_cnt] * g_dqt[0];
                tmp2 = (f_data[dim_cnt + 1] - mean_layer) * gamma[dim_cnt + 1] * g_dqt[0];
                tmp4 = (f_data[dim_cnt + 2] - mean_layer) * gamma[dim_cnt + 2] * g_dqt[0];
                tmp5 = (f_data[dim_cnt + 3] - mean_layer) * gamma[dim_cnt + 3] * g_dqt[0];
                f_data[dim_cnt] = tmp1 * tmp3 + beta[dim_cnt] * b_dqt[0];
                f_data[dim_cnt + 1] = tmp2 * tmp3 + beta[dim_cnt + 1] * b_dqt[0];
                f_data[dim_cnt + 2] = tmp4 * tmp3 + beta[dim_cnt + 2] * b_dqt[0];
                f_data[dim_cnt + 3] = tmp5 * tmp3 + beta[dim_cnt + 3] * b_dqt[0];
            }

            //npu_store(quant_sram_addr, (uint16_t)out_vect_tcm_addr, p_ln->in_dim * sizeof(float));
            volatile uint32_t quant_out_addr = cur_outdata_addr + height_cnt * (p_ln->in_dim * p_ln->out_data_bitwidth + dqt_size);
            //接口内已经拷贝了dqt
            relu_quant(out_vect_tcm_addr, quant_out_addr, p_ln->in_dim, &fix_dqt[0], dqt_type);
            
            // if(height_cnt==0)
            // {
            //     uint16_t* quant_out = (uint16_t*)quant_out_addr;
            //     mprintf("layer dqt=%d, idx= %d, quant_out_float: \r\n", (int)(fix_dqt[0] * 100000), height_cnt);
            //     for (int i = 0; i < p_ln->in_dim; i++)
            //     {
            //         mprintf(" %d,", (int)(quant_out[i] * (fix_dqt[0]) * 100000));
            //     }
            //     mprintf("\r\n");
            // }
        }

    }
    return true;
}

#else

/**
 * @brief 其他层Layernorm计算
 * 
 * @param p_ln layernorm参数结构体
 * @param fft_in 浮点fft
 * @return  false:失败  true:成功
 */
bool gru_layernormal(DpcrnLayerNormalCalcParamTypedef *p_ln)
{
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();

    //一帧的输入数据大小
    uint32_t input_one_frame_size = p_ln->in_height * (p_ln->in_dim * p_ln->in_data_bitwidth + sizeof(float) * p_ln->in_data_bitwidth);
    uint32_t out_vect_tcm_addr = p_ln->addr_cur_indata_ptr + NN_DENOISE_PARA_FRAME * input_one_frame_size; //量化前的浮点结果存到这里rstl_1_tcm_addr输入的后面
    uint32_t quant_sram_addr = dpcrn_mem_param->quant_sram_addr;
    uint32_t addr_cur_outdata_ptr = p_ln->addr_cur_outdata_ptr; //量化后的16bit也到这里rstl_2_tcm_addr，使用不同的地址偏移
    int len_unit = p_ln->in_dim * p_ln->in_height;
    int quant_size = p_ln->in_dim * p_ln->in_height * p_ln->out_data_bitwidth;
    int8_t *gamma = (int8_t *)p_ln->layer_norm_weight.gamma;
    float *g_dqt = (float *)(p_ln->layer_norm_weight.gamma_dqt);
    int8_t *beta = (int8_t *)(p_ln->layer_norm_weight.beta);
    float *b_dqt = (float *)(p_ln->layer_norm_weight.beta_dqt);

    float fix_scale = 1024.0;
    float fix_dqt[2] = {0.0009765625, 0.0}; // 1/1024
    uint32_t i = 0, j = 0;
    float sum_layer = 0.0f;
    float sum_var = 0.0f;
    float mean_layer;
    float var_layer;
    float tmp1, tmp2;
    uint32_t dqt_size = 2 * sizeof(float);
    uint32_t dqt_type = CI_NPU_BATCH_OUT_16BIT;
    int16_t *in_data;
    if (p_ln->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        in_data = (int16_t *)p_ln->addr_cur_indata_ptr;
        dqt_size = 2 * sizeof(float);
        dqt_type = CI_NPU_BATCH_OUT_16BIT;
    }
    else if (p_ln->out_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        // volatile int8_t *in_data = (volatile int8_t *)p_ln->addr_cur_indata_ptr;
        // dqt_size = sizeof(float);
        // dqt_type = CI_NPU_BATCH_OUT_8BIT;
    }
    float *f_data = (float *)out_vect_tcm_addr;
    if (p_ln->in_dqt_mode == true)
    {
        float *in_dqt = (float *)(in_data + p_ln->in_dim);
        for (i = 0; i < p_ln->in_height; i++)
        {
            for (j = 0; j < p_ln->in_dim; j++)
            {
                f_data[j] = in_data[j] * in_dqt[0];
                sum_layer += f_data[j];
            }
            in_data += p_ln->in_dim + dqt_size / p_ln->in_data_bitwidth;
            f_data += p_ln->in_dim;
            in_dqt = (float *)(in_data + p_ln->in_dim);
        }
    }
    else
    {
        float *in_dqt = (float *)(in_data + len_unit); // 如果是固定值就改为固定值
        for (i = 0; i < len_unit; i++)
        {
            f_data[i] = in_data[i] * in_dqt[0];
            sum_layer += f_data[i];
        }
    }
    f_data = (float *)out_vect_tcm_addr;
    mean_layer = sum_layer / len_unit;
    for (i = 0; i < len_unit; i++)
    {
        tmp1 = f_data[i] - mean_layer;
        tmp2 = tmp1 * tmp1;
        sum_var += tmp2;
    }

    var_layer = sum_var / (float)len_unit;

    float tmp3 = 1.0f / ci_sqrt_f32(var_layer + EPSILON);
    for (i = 0; i < len_unit; i++)
    {
        tmp1 = (f_data[i] - mean_layer) * gamma[i] * g_dqt[0];
        tmp1 = tmp1 * tmp3 + beta[i] * b_dqt[0];
        f_data[i] = tmp1;
    }

    if (p_ln->out_dqt_mode == false)
    {
        /* 参考该量化函数进行实现 , 需要先将addr_out_vector_buf1_tcm使用指令store_tcm_to_sram到sram*/
        //store_tcm_to_sram(out_vect_tcm_addr, quant_sram_addr, len_unit * sizeof(float));
        npu_store(quant_sram_addr, (uint16_t)out_vect_tcm_addr, len_unit * sizeof(float));
        /* 固定量化将sram数据量化到tcm*/
        fix_quant(quant_sram_addr, addr_cur_outdata_ptr, len_unit, fix_scale, dqt_type);
        /*末尾拼接两个dqt*/
        memcpy((void *)(addr_cur_outdata_ptr + quant_size), &fix_dqt, dqt_size);
    }
    else
    {
        for (i = 0; i < p_ln->in_height; i++)
        {
            volatile uint32_t f_data_addr = out_vect_tcm_addr + i * (p_ln->in_dim * sizeof(float));
            //store_tcm_to_sram(f_data_addr, quant_sram_addr, p_ln->in_dim * sizeof(float));
            npu_store(quant_sram_addr, (uint16_t)f_data_addr, p_ln->in_dim * sizeof(float));
            volatile uint32_t quant_out_addr = addr_cur_outdata_ptr + i * (p_ln->in_dim * p_ln->out_data_bitwidth + dqt_size);
            //接口内已经拷贝了dqt
            relu_quant(quant_sram_addr, quant_out_addr, p_ln->in_dim, &fix_dqt[0], dqt_type);
            //mprintf("f_data_addr %x,quant_sram_addr %x\n",f_data_addr,quant_sram_addr);
        }
    }
    return true;
}

#endif
/**
 * @brief prelu 计算一个height维度的prelu结果
 * 
 * @param prelu_ptr 每层CNN对应的prelu参数结构体
 * @param out_data_addr 浮点输入数据地址
 * @return  false:失败  true:成功
 */
bool prelu_process(PreluCalcParamTypedef *prelu_ptr, uint32_t data_addr)
{
    float *data_ptr = (float *)data_addr;
    uint16_t in_channel = prelu_ptr->in_dim;
    float *prelu_weight = (float *)(prelu_ptr->dpcrn_load_model_param.load_model_layer_cur_sram_addr);
    for (int i = 0; i < in_channel; i += 4)
    {
        data_ptr[i] = data_ptr[i] < 0 ? (data_ptr[i] * prelu_weight[i]) : data_ptr[i];
        data_ptr[i + 1] = data_ptr[i + 1] < 0 ? (data_ptr[i + 1] * prelu_weight[i + 1]) : data_ptr[i + 1];
        data_ptr[i + 2] = data_ptr[i + 2] < 0 ? (data_ptr[i + 2] * prelu_weight[i + 2]) : data_ptr[i + 2];
        data_ptr[i + 3] = data_ptr[i + 3] < 0 ? (data_ptr[i + 3] * prelu_weight[i + 3]) : data_ptr[i + 3];
    }
    return true;
}
/**
 * @brief prelu 针对第一层cnn两个height一起mac运算时，调用这个prelu
 * 
 * @param prelu_ptr 每层CNN对应的prelu参数结构体
 * @param out_data_addr 浮点输入数据地址
 * @param clac_height mac运算一次输出多个height
 * @return  false:失败  true:成功
 */
bool prelu_process_cnnlayer1(PreluCalcParamTypedef *prelu_ptr, uint32_t data_addr, uint16_t clac_height)
{
    uint16_t in_channel = prelu_ptr->in_dim;
    float *prelu_weight = (float *)(prelu_ptr->dpcrn_load_model_param.load_model_layer_cur_sram_addr);
    float *data_ptr;
    for (int clac_height_cnt = 0; clac_height_cnt < clac_height; clac_height_cnt++)
    {
        data_ptr = (float *)(data_addr + clac_height_cnt * in_channel * sizeof(float));
        for (int i = 0; i < in_channel; i += 4)
        {
            data_ptr[i] = data_ptr[i] < 0 ? (data_ptr[i] * prelu_weight[i]) : data_ptr[i];
            data_ptr[i + 1] = data_ptr[i + 1] < 0 ? (data_ptr[i + 1] * prelu_weight[i + 1]) : data_ptr[i + 1];
            data_ptr[i + 2] = data_ptr[i + 2] < 0 ? (data_ptr[i + 2] * prelu_weight[i + 2]) : data_ptr[i + 2];
            data_ptr[i + 3] = data_ptr[i + 3] < 0 ? (data_ptr[i + 3] * prelu_weight[i + 3]) : data_ptr[i + 3];
        }
    }
    return true;
}

static void load_in_data_2_in_vec_buf(uint32_t src_addr, uint32_t des_addr, uint32_t size, e_data_save_type type)
{
    // tcm2tcm
    if (DATA_IN_TCM == type)
    {
        mov_tcm_to_tcm(src_addr, des_addr, size);
        // memcpy((void *)des_addr, (void *)src_addr, size);
    }
    else if (DATA_IN_SRAM == type) //sram2tcm
    {
        load_fe_from_sram_to_tcm(src_addr, des_addr, size);
        // npu_load((uint16_t)des_addr, src_addr, size);
    }
}
#if DENUG_DPCRN_CNN
void cnn_layer_0_process(DpcrnCnnCalcParamTypedef *ptr)
{
    DpcrnCnnCalcParamTypedef *cnn_ptr = ptr;
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();
    dnn_module_param_ptr->dnn_sys_param.load_a_b_index[0] = 0;
    dnn_module_param_ptr->dnn_sys_param.load_a_b_index[1] = 0;
    // 设置 a b buffer为空闲状态
    set_w_buf_state(CI_NPU_W_BUFFER_INDEX_A, W_BUF_STATE_IDLE);
    set_w_buf_state(CI_NPU_W_BUFFER_INDEX_B, W_BUF_STATE_IDLE);
    if (0 != cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        cnn_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
        cnn_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
        cnn_ptr->dpcrn_load_model_param.weight_seg_size = cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size;
        dpcrn_model_load(&cnn_ptr->dpcrn_load_model_param);
    }
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    memset(dpcrn_mem_param->res1_sram_addr,0,dpcrn_mem_param->res1_sram_size);
	memset(dpcrn_mem_param->res2_sram_addr,0,dpcrn_mem_param->res2_sram_size);
	memset(dpcrn_mem_param->res3_sram_addr,0,dpcrn_mem_param->res3_sram_size);
	memset(dpcrn_mem_param->res4_sram_addr,0,dpcrn_mem_param->res4_sram_size);
	memset(dpcrn_mem_param->res5_sram_addr,0,dpcrn_mem_param->res5_sram_size);
    memset(dpcrn_mem_param->rstl_2_sram_addr,0,dpcrn_mem_param->rstl_2_sram_size);
    memset(dpcrn_mem_param->rstl_1_tcm_addr,0,dpcrn_mem_param->arrange_size);
}

void cnn_load_process(DpcrnCnnCalcParamTypedef *ptr)
{
    DpcrnCnnCalcParamTypedef *cnn_ptr = ptr;
    if (0 != cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        cnn_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
        cnn_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
        cnn_ptr->dpcrn_load_model_param.weight_seg_size = cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size;
        dpcrn_model_load(&cnn_ptr->dpcrn_load_model_param);
    }
}
//cnn第一层采用输入数据组织到invector_tcm再mac计算模式，其他层直接sram全部搬到tcm，在tcm空间滑动计算，无需invector
bool cnn_layer1_process(DpcrnCnnCalcParamTypedef *ptr,int cnn_idx)
{
    DpcrnCnnCalcParamTypedef *cnn_ptr = ptr;
    ci_npu_w_buffer_index_t cur_load_model_wtcm_index = CI_NPU_W_BUFFER_INDEX_ERR;
    uint16_t outheight_cnt = 0;
    uint16_t out_height = 0;
    uint16_t in_height = cnn_ptr->in_height;
    uint8_t stride_height = 0;  // 步长
    uint8_t para_frame_cnt = 0; // 并行帧计数
    uint16_t data_frame_size = 0;
    uint16_t para_frame_offset = 0;
    // mac运算输入数据存放位置（tcm）
    uint32_t addr_in_vector_tcm = 0;
    // mac运算输出数据存放位置（tcm）
    uint32_t addr_out_vector_tcm = 0;
    // 量化后输出buffer位置偏移
    uint32_t out_offset = 0;
    // 量化中间过程需要缓存的quant_sram
    uint32_t quant_sram = 0;
    uint32_t addr_cur_indata_ptr = 0;
    uint8_t dqt_size = 0; //用于区分分段量化和固定量化及分段量化dqt实际大小
    uint8_t out_dqt_size = 0;
    uint8_t pad_num = 0;                               //一次卷积运算需要前向补0的height数
    uint16_t seg_frame_size = cnn_ptr->seg_frame_size; //输入数据一个hight维度的数据大小
    uint32_t addr_wtcm;
    // 卷积运算中间数据的索引和偏移
    uint16_t feature_idx;
    uint16_t feature_offset;
    float dqt_tmp = 0.0;
    //组织一个输入height的数据大小
    uint16_t indata_size_in_a_height;
    uint8_t pad_zero_flag;
    Dpcrn80kModelTyedef *g_cnn_ptr = get_dpcrn80k_module_param();
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();

    uint16_t out_channel = cnn_ptr->out_channel;
    if (cnn_ptr->in_dqt_mode)
    {
        indata_size_in_a_height = seg_frame_size;
    }
    else
    {
        indata_size_in_a_height = cnn_ptr->in_channel * cnn_ptr->in_data_bitwidth;
    }
    uint16_t out_channel_pad = 0;
    if (cnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        if (out_channel <= 28)
        {
            out_channel_pad = 28;
        }
        else
        {
            out_channel_pad = out_channel;
        }
    }
    else if (cnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        if (out_channel <= 20)
        {
            out_channel_pad = 20;
        }
        else
        {
            out_channel_pad = out_channel;
        }
    }
    // 在in_vec_buf中的dqt位置存放
    uint32_t dqt_offset_temp = 0;
    // 可能会有问题
    if (0 != cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        dnn_module_param_ptr->cur_use_w_tcm_index = get_calc_w_buf_index();
        cur_load_model_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index;
        //模型加载状态判断
#if !IN_DATA_CHECK
        // timer0_start_count();
        if (!wait_w_buf_load_done(cur_load_model_wtcm_index))
        {
            // CNN_DEBUG_ERR("ERR\r\n");
            return false;
        }
        // timer0_end_count("卷积模型搬运等待时间");  
#endif
        if(cnn_idx)
        {
            set_w_buf_state(!cur_load_model_wtcm_index, W_BUF_STATE_IDLE);
        }
        if(cnn_idx == 0)
        {
            cnn_load_process(&g_cnn_ptr->conv_layer[3]);
        }
        else if (cnn_idx == 3)
        {
            cnn_load_process(&g_cnn_ptr->conv_layer[4]);
        }
        else if (cnn_idx == 4)
        {
            // 加载bigru层第一批模型
            load_bigru_model();
        }
    }
    cur_load_model_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index;
    // 获取本层计算需要用到的参数
    stride_height = cnn_ptr->stride_height;
    // 获取输出height大小
    out_height = cnn_ptr->out_height;
    // 一帧数据的内存大小
    data_frame_size = cnn_ptr->data_frame_size;

    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    // 初始化 addr_in_vector_tcm addr_out_vector_tcm quant_sram地址
    addr_in_vector_tcm = dpcrn_mem_param->in_vect_tcm_addr;
    addr_out_vector_tcm = dpcrn_mem_param->out_vect_tcm_addr;
    quant_sram = dpcrn_mem_param->quant_sram_addr;
    // 找到输入数据的起始地址，并行帧就用偏移来做
    addr_cur_indata_ptr = cnn_ptr->addr_cur_indata_ptr;

    if (cnn_ptr->in_dqt_mode)
    {
        dqt_size = cnn_ptr->in_data_bitwidth * sizeof(float);
    }

    if (cnn_ptr->out_dqt_mode)
    {
        out_dqt_size = cnn_ptr->out_data_bitwidth * sizeof(float);
    }

    // if(cnn_idx == 4)
    // {
    //     mprintf("\r\n cnn_layer:%d,weight dqt:",cnn_idx);
    //     uint32_t weight_addr = W_A_BUFFER_ADDR;
    //     uint32_t weight_offset = 0;
    //     if(cur_load_model_wtcm_index == CI_NPU_W_BUFFER_INDEX_B)
    //     {
    //         weight_addr = W_B_BUFFER_ADDR;
    //     }
    //     for(int m = 0;m<cnn_ptr->out_channel;m++)
    //     {
    //         weight_offset = cnn_ptr->dpcrn_load_model_param.dnn_layer_weight_offset + cnn_ptr->in_vector_wsize * m;
    //         for(int n = 0;n<cnn_ptr->in_seg_num;n++)
    //         {
    //             float *weight_tmp_dqt = (float *)(weight_addr + weight_offset + (n+1)* cnn_ptr->in_channel + n * sizeof(float));
    //             mprintf(" %d ", (int)(*weight_tmp_dqt * 10000000));
    //         }
            
    //     }
    // }

    //配置1次
    npu_csr_write(NPU_REG_RD_WBUF_IDX, cur_load_model_wtcm_index);
    addr_wtcm = cnn_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    // 并行帧运算循环
    for (para_frame_cnt = 0; para_frame_cnt < NN_DENOISE_PARA_FRAME; para_frame_cnt++)
    {
        outheight_cnt = 0;
        para_frame_offset = para_frame_cnt * data_frame_size;
        if (out_channel < 20)
        {
            pad_zero_flag = 0;
        }
        else
        {
            pad_zero_flag = 4;
        }
        for (int i = 0; i < out_height; i++)
        {
            // in_vec_buf清零
            memset((uint8_t *)addr_in_vector_tcm, 0, cnn_ptr->in_vector_dsize);

            // 更新输入数据的索引和偏移
            feature_idx = outheight_cnt * stride_height - cnn_ptr->pad_head;
            feature_offset = feature_idx * indata_size_in_a_height;
            int mv_size = 0;
            int last_size = 0;
            int dst_offset = 0;

            if(cnn_ptr->pad_head && i == 0)
            {
                feature_offset = 0;
                dst_offset = cnn_ptr->pad_head * indata_size_in_a_height;
                mv_size = (cnn_ptr->kernel_height-cnn_ptr->pad_head) * indata_size_in_a_height;
            }
            else if (in_height - feature_idx >= cnn_ptr->kernel_height)// 中间输入数据卷积运算流程
            {
                mv_size = cnn_ptr->kernel_height * indata_size_in_a_height;
            }
            else// 尾部输入数据卷积运算流程
            {
                mv_size = (in_height - feature_idx) * indata_size_in_a_height;
            }
            last_size = mv_size%4;//对齐
            if(last_size)
            {
                mv_size += (4-last_size);
            }
            
            load_in_data_2_in_vec_buf(addr_cur_indata_ptr + para_frame_offset + feature_offset,
                                          addr_in_vector_tcm+dst_offset,
                                          mv_size,
                                          cnn_ptr->in_data_save_type);

            if (0 == dqt_size)
            {
                if (cnn_ptr->kernel_height * cnn_ptr->in_seg_dim <= 20)
                {
                    dqt_offset_temp = 20;
                }
                else
                {
                    dqt_offset_temp = cnn_ptr->in_seg_dim;
                }
                dqt_offset_temp *= cnn_ptr->in_data_bitwidth;
                // 固定量化需要在输入数据末尾添加dqt
                load_in_data_2_in_vec_buf((uint8_t *)fix_dqt,
                                          addr_in_vector_tcm + dqt_offset_temp,
                                          cnn_ptr->in_data_bitwidth * sizeof(float),
                                          DATA_IN_SRAM);
            }
            // mac运算流程，只考虑ab buf能装得下一层模型的情况
            dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm, addr_in_vector_tcm, addr_out_vector_tcm, cnn_ptr->in_vector_wsize, cnn_ptr->out_channel, cnn_ptr->in_seg_dim);
            // prelu 运算流程，prelu待实现
            prelu_process(&cnn_ptr->prelu_typedef, addr_out_vector_tcm);

#if DCNN_LAYER_DEBUG
            if(cnn_idx == 3 )
            {
                float *addr_in_vector_tcm_ptr1 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t));
                float *addr_in_vector_tcm_ptr2 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t) * 2 + sizeof(float)*2);
                float *addr_in_vector_tcm_ptr3 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t) * 3 + sizeof(float)*4);
                mprintf("\r\n cnn_layer:%d,data dqt:",cnn_idx);
                mprintf(" %d %d %d", (int)(*addr_in_vector_tcm_ptr1 * 10000000),(int)(*addr_in_vector_tcm_ptr2 * 10000000),(int)(*addr_in_vector_tcm_ptr3 * 10000000));

                float *addr_out_vector_tcm_ptr = (float *)(addr_out_vector_tcm);
                mprintf("\r\n===MAC OUT cnn_layer:%d height_cnt:%d ",cnn_idx, i);
                for (int i = 0; i < cnn_ptr->out_channel; i++)
                {
                    mprintf(" %d ", (int)(addr_out_vector_tcm_ptr[i] * 10000));
                }
                mprintf("===end===\r\n");
                mprintf("\r\n");
            }
#endif

            // 量化
            //计算完数据out_channel数据做量化
            if (cnn_ptr->out_dqt_mode)
            {
                
                /* 将float数据量化为int16_t数据*/
                if(cnn_ptr->out_channel<=20)
                {
                    relu_quant_pad20((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), cnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                }
                else
                {
                    relu_quant((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), cnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                    
                }
                npu_store((uint32_t)(cnn_ptr->addr_cur_outdata_ptr + out_offset), (uint16_t)addr_in_vector_tcm, out_channel_pad * cnn_ptr->out_data_bitwidth + sizeof(float) );
                out_offset += out_channel_pad * cnn_ptr->out_data_bitwidth + out_dqt_size;

            }
            outheight_cnt++;
        }
        
    }
    return true;
}

//cnn第一层采用输入数据组织到invector_tcm再mac计算模式，其他层直接sram全部搬到tcm，在tcm空间滑动计算，无需invector
bool cnn_layer_process(DpcrnCnnCalcParamTypedef *ptr,int cnn_idx)
{
    DpcrnCnnCalcParamTypedef *cnn_ptr = ptr;
    ci_npu_w_buffer_index_t cur_load_model_wtcm_index = CI_NPU_W_BUFFER_INDEX_ERR;
    uint16_t outheight_cnt = 0;
    uint16_t out_height = 0;
    uint16_t in_height = cnn_ptr->in_height;
    uint8_t stride_height = 0;  // 步长
    uint8_t para_frame_cnt = 0; // 并行帧计数
    uint16_t data_frame_size = 0;
    uint16_t para_frame_offset = 0;
    // mac运算输入数据存放位置（tcm）
    uint32_t addr_in_vector_tcm = 0;
    // mac运算输出数据存放位置（tcm）
    uint32_t addr_out_vector_tcm = 0;
    // 量化后输出buffer位置偏移
    uint32_t out_offset = 0;
    // 量化中间过程需要缓存的quant_sram
    uint32_t quant_sram = 0;
    uint32_t addr_cur_indata_ptr = 0;
    uint8_t dqt_size = 0; //用于区分分段量化和固定量化及分段量化dqt实际大小
    uint8_t out_dqt_size = 0;
    uint8_t pad_num = 0;                               //一次卷积运算需要前向补0的height数
    uint16_t seg_frame_size = cnn_ptr->seg_frame_size; //输入数据一个hight维度的数据大小
    uint32_t addr_wtcm;
    float dqt_tmp = 0.0;
    Dpcrn80kModelTyedef *g_cnn_ptr = get_dpcrn80k_module_param();
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();

    uint16_t out_channel = cnn_ptr->out_channel;

    uint16_t out_channel_pad = 0;
    if (cnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        if (out_channel <= 28)
        {
            out_channel_pad = 28;
        }
        else
        {
            out_channel_pad = out_channel;
        }
    }
    else if (cnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        if (out_channel <= 20)
        {
            out_channel_pad = 20;
        }
        else
        {
            out_channel_pad = out_channel;
        }
    }
    // 在in_vec_buf中的dqt位置存放
    uint32_t dqt_offset_temp = 0;
    // if(cnn_idx == 3)
    // {
    //     cnn_load_process(&g_cnn_ptr->conv_layer[3]);
    // }
    // else if (cnn_idx == 4)
    // {
    //     cnn_load_process(&g_cnn_ptr->conv_layer[4]);
    // }
    // 可能会有问题
    if (0 != cnn_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        dnn_module_param_ptr->cur_use_w_tcm_index = get_calc_w_buf_index();
        cur_load_model_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index;
        //模型加载状态判断
#if !IN_DATA_CHECK
        // timer0_start_count();
        if (!wait_w_buf_load_done(cur_load_model_wtcm_index))
        {
            // CNN_DEBUG_ERR("ERR\r\n");
            return false;
        }
        // timer0_end_count("卷积模型搬运等待时间");  
#endif
        if(cnn_idx)
        {
            set_w_buf_state(!cur_load_model_wtcm_index, W_BUF_STATE_IDLE);
        }
        if(cnn_idx == 0)
        {
            cnn_load_process(&g_cnn_ptr->conv_layer[3]);
        }
        else if (cnn_idx == 3)
        {
            cnn_load_process(&g_cnn_ptr->conv_layer[4]);
        }
        else if (cnn_idx == 4)
        {
            // 加载bigru层第一批模型
            load_bigru_model();
        }
    }
    cur_load_model_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index;
    // 获取本层计算需要用到的参数
    stride_height = cnn_ptr->stride_height;
    // 获取输出height大小
    out_height = cnn_ptr->out_height;
    // 一帧数据的内存大小
    data_frame_size = cnn_ptr->data_frame_size;

    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    // 初始化 addr_in_vector_tcm addr_out_vector_tcm quant_sram地址
    addr_in_vector_tcm = dpcrn_mem_param->in_vect_tcm_addr;
    addr_out_vector_tcm = dpcrn_mem_param->out_vect_tcm_addr;
    quant_sram = dpcrn_mem_param->quant_sram_addr;
    // 找到输入数据的起始地址，并行帧就用偏移来做
    addr_cur_indata_ptr = cnn_ptr->addr_cur_indata_ptr;
    uint32_t addr_cur_sram_indata_ptr = cnn_ptr->addr_cur_sram_indata_ptr;

    if (cnn_ptr->in_dqt_mode)
    {
        dqt_size = cnn_ptr->in_data_bitwidth * sizeof(float);
    }

    if (cnn_ptr->out_dqt_mode)
    {
        out_dqt_size = cnn_ptr->out_data_bitwidth * sizeof(float);
    }

    //配置1次
    npu_csr_write(NPU_REG_RD_WBUF_IDX, cur_load_model_wtcm_index);
    addr_wtcm = cnn_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    //将输入tcm空间清0
    memset(addr_cur_indata_ptr, 0, dpcrn_mem_param->rstl_1_tcm_size);
    //将输入sram数据搬运到tcm
    npu_load(addr_cur_indata_ptr + cnn_ptr->pad_head * seg_frame_size, addr_cur_sram_indata_ptr,  data_frame_size);
    uint32_t in_offset = 0;
    // 并行帧运算循环
    for (para_frame_cnt = 0; para_frame_cnt < NN_DENOISE_PARA_FRAME; para_frame_cnt++)
    {
        outheight_cnt = 0;
        for (int i = 0; i < out_height; i++)
        {
            //更新tcm空间滑动偏移
            in_offset = i * cnn_ptr->stride_height * seg_frame_size;
            // mac运算流程，只考虑ab buf能装得下一层模型的情况
            dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm, addr_cur_indata_ptr + in_offset, addr_out_vector_tcm, cnn_ptr->in_vector_wsize, cnn_ptr->out_channel, cnn_ptr->in_seg_dim);
            // prelu 运算流程，prelu待实现
            prelu_process(&cnn_ptr->prelu_typedef, addr_out_vector_tcm);

#if DCNN_LAYER_DEBUG
            if(cnn_idx == 3 )
            {
                float *addr_in_vector_tcm_ptr1 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t));
                float *addr_in_vector_tcm_ptr2 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t) * 2 + sizeof(float)*2);
                float *addr_in_vector_tcm_ptr3 = (float *)(addr_in_vector_tcm + cnn_ptr->in_channel * sizeof(int16_t) * 3 + sizeof(float)*4);
                mprintf("\r\n cnn_layer:%d,data dqt:",cnn_idx);
                mprintf(" %d %d %d", (int)(*addr_in_vector_tcm_ptr1 * 10000000),(int)(*addr_in_vector_tcm_ptr2 * 10000000),(int)(*addr_in_vector_tcm_ptr3 * 10000000));

                float *addr_out_vector_tcm_ptr = (float *)(addr_out_vector_tcm);
                mprintf("\r\n===MAC OUT cnn_layer:%d height_cnt:%d ",cnn_idx, i);
                for (int i = 0; i < cnn_ptr->out_channel; i++)
                {
                    mprintf(" %d ", (int)(addr_out_vector_tcm_ptr[i] * 10000));
                }
                mprintf("===end===\r\n");
                mprintf("\r\n");
            }
#endif

            // 量化
            //计算完数据out_channel数据做量化
            if (cnn_ptr->out_dqt_mode)
            {
                
                /* 将float数据量化为int16_t数据*/
                if(cnn_ptr->out_channel<=20)
                {
                    relu_quant_pad20((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), cnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                }
                else
                {
                    relu_quant((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), cnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                    
                }
                npu_store((uint32_t)(cnn_ptr->addr_cur_outdata_ptr + out_offset), (uint16_t)addr_in_vector_tcm, out_channel_pad * cnn_ptr->out_data_bitwidth + sizeof(float) );
                out_offset += out_channel_pad * cnn_ptr->out_data_bitwidth + out_dqt_size;

            }
            outheight_cnt++;
        }
        
    }
    return true;
}


#endif

#if DENUG_DPCRN_DECNN
bool decnn_layer_process(Dpcrn80kModelTyedef *ptr, uint8_t deconv_layer)
{
    //结构体初始化
    DpcrnDcnnCalcParamTypedef *decnn_ptr = (DpcrnDcnnCalcParamTypedef *)&ptr->deconv_layer[deconv_layer]; 
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    DpcrnLoadModelParamTypedef *model_ptr = (DpcrnLoadModelParamTypedef *)&decnn_ptr->dpcrn_load_model_param;
    DpcrnDcnnCalcParamTypedef *next_ptr = (DpcrnDcnnCalcParamTypedef *)&ptr->deconv_layer[deconv_layer + 1];
    DpcrnLoadModelParamTypedef *next_model_ptr = ( DpcrnLoadModelParamTypedef *) &next_ptr->dpcrn_load_model_param;
    //地址初始化
    uint32_t addr_cur_indata_ptr = decnn_ptr->addr_cur_indata_ptr;
    uint32_t addr_cur_indata_arrange_ptr = decnn_ptr->addr_cur_indata_arrange_ptr;
    uint32_t addr_cur_outdata_ptr = decnn_ptr->addr_cur_outdata_ptr;
    uint32_t addr_cur_inresdata_ptr = decnn_ptr->addr_cur_inresdata_ptr;
    uint32_t addr_in_vector_tcm = dpcrn_mem_param->in_vect_tcm_addr;    
    uint32_t addr_out_vector_tcm = dpcrn_mem_param->out_vect_tcm_addr;  
    //局部变量初始化
    uint16_t outheight_cnt = 0;              //输出height计数
    uint32_t slide_offset = 0;               //卷积滑动偏移
    uint32_t out_offset = 0;                 //量化输出偏移
    uint8_t in_dqt_size = 0;                 //输入dqt实际大小
    uint8_t out_dqt_size = 0;                //输出dqt实际大小
    uint32_t arrange_offset = 0;             //扩充重排时的偏移记录
    uint8_t cat_frame_num = 2;               //残差拼接数量
    // uint32_t first_addr_wtcm = 0;            //AB-buf地址
    // uint32_t second_addr_wtcm = 0;           //AB-buf地址
    uint32_t dnn_layer_weight_offset = 0;    //当前层ABbuf偏移
    uint8_t split_num = 2;                   //转置卷积将输入通道分2段进行排布
    float dqt_tmp = 0.0;                     //量化后的dqt存储
    ci_npu_w_buffer_index_t first_wtcm_index = 0; 
    ci_npu_w_buffer_index_t second_wtcm_index = 0; 
    uint16_t expand_in_data_height = decnn_ptr->expand_height * (decnn_ptr->in_height - 1) + 1; // 膨胀后输入数据height
    uint16_t channel_pad_num = decnn_ptr->out_channel;
    if (decnn_ptr->in_dqt_mode)
    {
        in_dqt_size = decnn_ptr->in_data_bitwidth * sizeof(float);
    }
    if (decnn_ptr->out_dqt_mode)
    {
        out_dqt_size = decnn_ptr->out_data_bitwidth * sizeof(float);
    }
    if (decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        if (channel_pad_num <= 28)
        {
            channel_pad_num = 28;
        }
        else 
        {
            channel_pad_num = decnn_ptr->out_channel;
        } 
    }
    else if (decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        if (channel_pad_num <= 20)
        {
            channel_pad_num = 20;
        }
        else 
        {
            channel_pad_num = decnn_ptr->out_channel;
        }
    }
    //模型加载
    if (model_ptr->load_batch_num == 2)
    {
        //加载第一批模型
        // model_ptr->load_model_layer_flash_addr_offset = 0;
        // model_ptr->dnn_dst_wt_offset = 0;
        // model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
        // dpcrn_model_load(model_ptr);
        first_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(first_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
        //加载第二批模型
        model_ptr->load_model_layer_flash_addr_offset += model_ptr->dnn_load_weight_size;
        model_ptr->dnn_dst_wt_offset = 0;
        model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
        dpcrn_model_load(model_ptr);
        second_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(second_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
    }
    else if (model_ptr->load_batch_num == 1)
    {
        //第0层加载批数为2，第一层时需提前加载当前层模型
        if (deconv_layer == 1)
        {
            model_ptr->load_model_layer_flash_addr_offset = 0;
            model_ptr->dnn_dst_wt_offset = 0;
            model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
            dpcrn_model_load(model_ptr);
        }
        first_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(first_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
        //等待加载完成后加载下一层模型
        if (deconv_layer < 5)
        {
            next_model_ptr->load_model_layer_flash_addr_offset = 0;
            next_model_ptr->dnn_dst_wt_offset = 0;
            next_model_ptr->weight_seg_size = next_model_ptr->dnn_load_weight_size;
            dpcrn_model_load(next_model_ptr);
        }
    }
    //对扩充重排buff进行清0
    memset(addr_cur_indata_arrange_ptr, 0, dpcrn_mem_param->arrange_size);
    //对输入数据和残差数据进行拼接[res_data, in_data]，拼接后在间隔插0重排 ，可以使用sram_to_tcm指令
    for (int i = 0; i < decnn_ptr->in_height; i++)
    {
        arrange_offset = (decnn_ptr->expand_height * i + decnn_ptr->pad_head) * decnn_ptr->seg_frame_size * split_num;
        memcpy(addr_cur_indata_arrange_ptr + arrange_offset,
               addr_cur_inresdata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);
        memcpy(addr_cur_indata_arrange_ptr + arrange_offset + decnn_ptr->seg_frame_size,
               addr_cur_indata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);  
    }
    dnn_layer_weight_offset = decnn_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    //outheight运算循环
    for (int outheight_cnt = 0; outheight_cnt < decnn_ptr->out_height; outheight_cnt++)
    {
        slide_offset = outheight_cnt * decnn_ptr->stride_height * decnn_ptr->seg_frame_size * cat_frame_num;
        if (decnn_ptr->in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
        {
            if (model_ptr->load_batch_num == 2)
            {
                npu_csr_write(NPU_REG_RD_WBUF_IDX, first_wtcm_index);
                dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm, decnn_ptr->in_vector_wsize, decnn_ptr->out_channel / 2, decnn_ptr->in_seg_dim);
                npu_csr_write(NPU_REG_RD_WBUF_IDX, second_wtcm_index);
                dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm + (decnn_ptr->out_channel / 2) * sizeof(float), decnn_ptr->in_vector_wsize, decnn_ptr->out_channel / 2, decnn_ptr->in_seg_dim);
            }
            if (model_ptr->load_batch_num == 1)
            {
                npu_csr_write(NPU_REG_RD_WBUF_IDX, first_wtcm_index);
                dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm, decnn_ptr->in_vector_wsize, decnn_ptr->out_channel, decnn_ptr->in_seg_dim);   
            }
        }
        if (decnn_ptr->quant_en)
        {
            // prelu 运算流程，prelu待实现
            prelu_process(&decnn_ptr->prelu_typedef, addr_out_vector_tcm);
        }

        #if DCNN_LAYER_DEBUG
        float *addr_out_vector_tcm_ptr_debug = (float *)(addr_out_vector_tcm);
        mprintf("===DCNN-LAYER %d MAC OUT DCNNlayer height_cnt : %d \r\n", deconv_layer,outheight_cnt);
        for (int i = 0; i < decnn_ptr->out_channel; i++)
        {
            mprintf(" %d ", (int)(addr_out_vector_tcm_ptr_debug[i] * 10000));
        }
        mprintf("===end===\r\n");
        #endif
        //计算完数据out_channel数据做16bit量化
        if (decnn_ptr->out_dqt_mode)
        {
            if (decnn_ptr->quant_en && decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
            {
                if (decnn_ptr->out_channel < 20)
                {
                    relu_quant_pad20((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), decnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                }
                else
                {
                    relu_quant((uint32_t)addr_out_vector_tcm, (uint32_t)addr_in_vector_tcm, decnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                }
                npu_store((uint32_t)(addr_cur_outdata_ptr + out_offset), (uint32_t)addr_in_vector_tcm, channel_pad_num*decnn_ptr->out_data_bitwidth + out_dqt_size);
                out_offset += channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size;
            }
            else//注意转置卷积第5层和第6层输出后逻辑不一样，待调试。。。
            {
                memcpy(decnn_ptr->addr_cur_outdata_ptr + out_offset, addr_out_vector_tcm, decnn_ptr->out_channel * sizeof(float));
                out_offset += decnn_ptr->out_channel * sizeof(float);
            }
        }
        #if DCNN_LAYER_DEBUG
        if (decnn_ptr->quant_en)
        {
            int16_t *addr_cur_outdata_ptr_debug = (int16_t *)(addr_cur_outdata_ptr + (channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size) * outheight_cnt);
            float *tmp_dqt = (float *)(addr_cur_outdata_ptr + channel_pad_num * decnn_ptr->out_data_bitwidth + (channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size) * outheight_cnt);
            mprintf("===QUANT OUT DCNNlayer height_cnt : %d =========================================\r\n", outheight_cnt);
            mprintf("tmp_dqt : %d ===\r\n", (int)(*tmp_dqt * 100000));
            for (int i = 0; i < decnn_ptr->out_channel; i++)
            {
                mprintf(" %d ", (int)(addr_cur_outdata_ptr_debug[i] * (*tmp_dqt) * 10000));
            }
            mprintf("***end****\r\n");
        }
        #endif
    }

    if(model_ptr->load_batch_num == 2)
    {
        set_w_buf_state(first_wtcm_index, W_BUF_STATE_IDLE);
        set_w_buf_state(second_wtcm_index, W_BUF_STATE_IDLE);
    }
    if(model_ptr->load_batch_num == 1)
    {
         set_w_buf_state(first_wtcm_index, W_BUF_STATE_IDLE);
    }
    return true;
}

//TCM空间不足，针对转置卷积四五六层需要分两次重排
bool decnn_layer_process_v2(Dpcrn80kModelTyedef *ptr, uint8_t deconv_layer)
{
    //结构体初始化
    DpcrnDcnnCalcParamTypedef *decnn_ptr = (DpcrnDcnnCalcParamTypedef *)&ptr->deconv_layer[deconv_layer]; 
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    DpcrnLoadModelParamTypedef *model_ptr = (DpcrnLoadModelParamTypedef *)&decnn_ptr->dpcrn_load_model_param;
    DpcrnDcnnCalcParamTypedef *next_ptr = (DpcrnDcnnCalcParamTypedef *)&ptr->deconv_layer[deconv_layer + 1];
    DpcrnLoadModelParamTypedef *next_model_ptr = ( DpcrnLoadModelParamTypedef *) &next_ptr->dpcrn_load_model_param;
    //地址初始化
    uint32_t addr_cur_indata_ptr = decnn_ptr->addr_cur_indata_ptr;
    uint32_t addr_cur_indata_arrange_ptr = decnn_ptr->addr_cur_indata_arrange_ptr;
    uint32_t addr_cur_outdata_ptr = decnn_ptr->addr_cur_outdata_ptr;
    uint32_t addr_cur_inresdata_ptr = decnn_ptr->addr_cur_inresdata_ptr;
    uint32_t addr_in_vector_tcm = dpcrn_mem_param->in_vect_tcm_addr;    
    uint32_t addr_out_vector_tcm = dpcrn_mem_param->out_vect_tcm_addr;  
    //局部变量初始化
    uint16_t outheight_cnt = 0;              //输出height计数
    uint32_t slide_offset = 0;               //卷积滑动偏移
    uint32_t out_offset = 0;                 //量化输出偏移
    uint8_t in_dqt_size = 0;                 //输入dqt实际大小
    uint8_t out_dqt_size = 0;                //输出dqt实际大小
    uint32_t arrange_offset = 0;             //扩充重排时的偏移记录
    uint8_t cat_frame_num = 2;               //残差拼接数量
    // uint32_t first_addr_wtcm = 0;         //AB-buf地址
    // uint32_t second_addr_wtcm = 0;         //AB-buf地址
    uint32_t dnn_layer_weight_offset = 0;    //当前层ABbuf偏移
    uint8_t split_num = 2;                   //转置卷积将输入通道分2段进行排布
    float dqt_tmp = 0.0;                     //量化后的dqt存储
    uint8_t arrange_num = 2;                 //需要分两次进行扩充重排
    uint16_t first_out_height = decnn_ptr->out_height / arrange_num;        //第一次计算需要的outheight
    uint16_t second_out_height = decnn_ptr->out_height - first_out_height;  //第二次计算需要的outheight
    ci_npu_w_buffer_index_t first_wtcm_index = 0; 
    ci_npu_w_buffer_index_t second_wtcm_index = 0; 
    uint16_t expand_in_data_height = decnn_ptr->expand_height * (decnn_ptr->in_height - 1) + 1; // 膨胀后输入数据height
    uint16_t channel_pad_num = decnn_ptr->out_channel;
    if (decnn_ptr->in_dqt_mode)
    {
        in_dqt_size = decnn_ptr->in_data_bitwidth * sizeof(float);
    }
    if (decnn_ptr->out_dqt_mode)
    {
        out_dqt_size = decnn_ptr->out_data_bitwidth * sizeof(float);
    }
    if (decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_8BIT)
    {
        if (channel_pad_num <= 28)
        {
            channel_pad_num = 28;
        }
        else 
        {
            channel_pad_num = decnn_ptr->out_channel;
        } 
    }
    else if (decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
    {
        if (channel_pad_num <= 20)
        {
            channel_pad_num = 20;
        }
        else 
        {
            channel_pad_num = decnn_ptr->out_channel;
        }
    }
    //模型加载
    if (model_ptr->load_batch_num == 2)
    {
        //加载第一批模型
        model_ptr->load_model_layer_flash_addr_offset = 0;
        model_ptr->dnn_dst_wt_offset = 0;
        model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
        dpcrn_model_load(model_ptr);
        first_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(first_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
        //加载第二批模型
        model_ptr->load_model_layer_flash_addr_offset += model_ptr->dnn_load_weight_size;
        model_ptr->dnn_dst_wt_offset = 0;
        model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
        dpcrn_model_load(model_ptr);
        second_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(second_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
    }
    else if (model_ptr->load_batch_num == 1)
    {
        //第0层加载批数为2，第一层时需提前加载当前层模型
        if (deconv_layer == 1)
        {
            model_ptr->load_model_layer_flash_addr_offset = 0;
            model_ptr->dnn_dst_wt_offset = 0;
            model_ptr->weight_seg_size = model_ptr->dnn_load_weight_size;
            dpcrn_model_load(model_ptr);
        }
        first_wtcm_index = get_calc_w_buf_index();
        if(!wait_w_buf_load_done(first_wtcm_index))
        {
            CI_ASSERT(0, "");
            return false;
        }
        //等待加载完成后加载下一层模型
        if (deconv_layer < 5)
        {
            next_model_ptr->load_model_layer_flash_addr_offset = 0;
            next_model_ptr->dnn_dst_wt_offset = 0;
            next_model_ptr->weight_seg_size = next_model_ptr->dnn_load_weight_size;
            dpcrn_model_load(next_model_ptr);
        }
    }
    //对扩充重排buff进行清0
    #if DCNN_LAYER_DEBUG
    uint32_t outheight_cnt_debug = 0;
    #endif
    for (int  arrange_cnt = 0; arrange_cnt < arrange_num; arrange_cnt++)
    {
        memset(addr_cur_indata_arrange_ptr, 0, dpcrn_mem_param->arrange_size);
        uint16_t in_height_start;
        uint16_t in_height_end;
        uint16_t out_height_end;
        uint16_t arrange_idx = 0;
        //第一次重排 
        if(arrange_cnt == 0)
        {
            //对输入数据和残差数据进行拼接[res_data, in_data]，拼接后在间隔插0重排 ，可以使用sram_to_tcm指令
            in_height_start = 0; //inheight=64时，第一次循环范围取[0,32)
            in_height_end = decnn_ptr->in_height / arrange_num; 
            out_height_end = first_out_height;  //inheight=64时，第一次算64次outheight
            for (int i = in_height_start; i < in_height_end; i++)
            {
                arrange_offset = (decnn_ptr->expand_height * arrange_idx + decnn_ptr->pad_head) * decnn_ptr->seg_frame_size * split_num;
                memcpy(addr_cur_indata_arrange_ptr + arrange_offset,
                    addr_cur_inresdata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);
                memcpy(addr_cur_indata_arrange_ptr + arrange_offset + decnn_ptr->seg_frame_size,
                    addr_cur_indata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);  
                arrange_idx++;
            }
        }
        if(arrange_cnt == 1)
        {
            //对输入数据和残差数据进行拼接[res_data, in_data]，拼接后在间隔插0重排 ，可以使用sram_to_tcm指令
            if (deconv_layer == 3)
            {
                in_height_start = decnn_ptr->in_height / arrange_num - 1; //第四层inheight=64时，第二次循环范围取[31,64) 
            }
            else if(deconv_layer == 4 || deconv_layer == 5)
            {
                in_height_start = decnn_ptr->in_height / arrange_num - 2; //第五层inheight=128时，第二次循环范围取[62,128) 
            }
            in_height_end = decnn_ptr->in_height; 
            out_height_end = second_out_height;  //inheight=64时，第二次再算64次outheight

            for (int i = in_height_start; i < in_height_end; i++)
            {
                arrange_offset = (decnn_ptr->expand_height * arrange_idx) * decnn_ptr->seg_frame_size * split_num;
                memcpy(addr_cur_indata_arrange_ptr + arrange_offset,
                    addr_cur_inresdata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);
                memcpy(addr_cur_indata_arrange_ptr + arrange_offset + decnn_ptr->seg_frame_size,
                    addr_cur_indata_ptr + i * decnn_ptr->seg_frame_size, decnn_ptr->seg_frame_size);  
                arrange_idx++;
            }
        }

        dnn_layer_weight_offset = decnn_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
        //outheight运算循环
        for (int outheight_cnt = 0; outheight_cnt < out_height_end; outheight_cnt++)
        {
            slide_offset = outheight_cnt * decnn_ptr->stride_height * decnn_ptr->seg_frame_size * cat_frame_num;
            if (decnn_ptr->in_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
            {
                if (model_ptr->load_batch_num == 2)
                {
                    npu_csr_write(NPU_REG_RD_WBUF_IDX, first_wtcm_index);
                    dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm, decnn_ptr->in_vector_wsize, decnn_ptr->out_channel / 2, decnn_ptr->in_seg_dim);
                    npu_csr_write(NPU_REG_RD_WBUF_IDX, second_wtcm_index);
                    dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm + (decnn_ptr->out_channel / 2) * sizeof(float), decnn_ptr->in_vector_wsize, decnn_ptr->out_channel / 2, decnn_ptr->in_seg_dim);
                }
                if (model_ptr->load_batch_num == 1)
                {
                    npu_csr_write(NPU_REG_RD_WBUF_IDX, first_wtcm_index);
                    dpcrn_npu_mac_w_8bit_x_16bit(dnn_layer_weight_offset, addr_cur_indata_arrange_ptr + slide_offset, addr_out_vector_tcm, decnn_ptr->in_vector_wsize, decnn_ptr->out_channel, decnn_ptr->in_seg_dim);   
                }
            }
            if (decnn_ptr->quant_en)
            {
                // prelu 运算流程，prelu待实现
                prelu_process(&decnn_ptr->prelu_typedef, addr_out_vector_tcm);
            }

            #if DCNN_LAYER_DEBUG
            float *addr_out_vector_tcm_ptr_debug = (float *)(addr_out_vector_tcm);
            mprintf("\r\n===arrange_cnt %d DCNN-LAYER %d MAC OUT DCNNlayer height_cnt : %d \r\n",arrange_cnt, deconv_layer,outheight_cnt_debug);
            for (int i = 0; i < decnn_ptr->out_channel; i++)
            {
                mprintf(" %d ", (int)(addr_out_vector_tcm_ptr_debug[i] * 10000));
            }
            mprintf("===end===\r\n");
            #endif
            //计算完数据out_channel数据做16bit量化
            if (decnn_ptr->out_dqt_mode)
            {
                if (decnn_ptr->quant_en && decnn_ptr->out_data_bitwidth == DNN_DATA_BITWIDTH_16BIT)
                {
                    if (decnn_ptr->out_channel < 20)
                    {
                        relu_quant_pad20((uint32_t)addr_out_vector_tcm, (uint32_t)(addr_in_vector_tcm), decnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                    }
                    else
                    {
                        relu_quant((uint32_t)addr_out_vector_tcm, (uint32_t)addr_in_vector_tcm, decnn_ptr->out_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
                    }
                    npu_store((uint32_t)(addr_cur_outdata_ptr + out_offset), (uint32_t)addr_in_vector_tcm, channel_pad_num*decnn_ptr->out_data_bitwidth + out_dqt_size);
                    out_offset += channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size;
                }
                else//注意转置卷积第5层和第6层输出后逻辑不一样，待调试。。。
                {
                    memcpy(decnn_ptr->addr_cur_outdata_ptr + out_offset, addr_out_vector_tcm, decnn_ptr->out_channel * sizeof(float));
                    out_offset += decnn_ptr->out_channel * sizeof(float);
                }
            }
            #if DCNN_LAYER_DEBUG
            if (decnn_ptr->quant_en)
            {
                int16_t *addr_cur_outdata_ptr_debug = (int16_t *)(addr_cur_outdata_ptr + (channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size) * outheight_cnt_debug);
                float *tmp_dqt = (float *)(addr_cur_outdata_ptr + channel_pad_num * decnn_ptr->out_data_bitwidth + (channel_pad_num * decnn_ptr->out_data_bitwidth + out_dqt_size) * outheight_cnt_debug);
                mprintf("===QUANT OUT DCNNlayer height_cnt : %d addr_cur_outdata_ptr %x=========================================\r\n", outheight_cnt_debug, addr_cur_outdata_ptr);
                mprintf("tmp_dqt : %d ===\r\n", (int)(*tmp_dqt * 100000));
                for (int i = 0; i < decnn_ptr->out_channel; i++)
                {
                    mprintf(" %d ", (int)(addr_cur_outdata_ptr_debug[i] * (*tmp_dqt) * 10000));
                }
                mprintf("***end****\r\n");
            }
            outheight_cnt_debug++;
            #endif
        }
    }
    if(model_ptr->load_batch_num == 2)
    {
        set_w_buf_state(first_wtcm_index, W_BUF_STATE_IDLE);
        set_w_buf_state(second_wtcm_index, W_BUF_STATE_IDLE);
    }
    if(model_ptr->load_batch_num == 1)
    {
         set_w_buf_state(first_wtcm_index, W_BUF_STATE_IDLE);
    }
    return true;
}

#endif

void input_norm_bn(DpcrnLayerNormalCalcParamTypedef *p_ln, float *fft_in, short *fft_tmp)
{
    
    const float *w = p_ln->layer_norm_weight.gamma;
    const float *b = p_ln->layer_norm_weight.beta;
    float fft_in3, tmp1, tmp2, tmp3;
    int i, idx1, idx2;
    float fix_scale = 1024.0;
    float fix_dqt[2] = {0.0009765625, 0.0}; // 1/1024
    int quant_size = p_ln->in_dim* p_ln->in_height * p_ln->out_data_bitwidth;

    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    float *f_data = (float *)dpcrn_mem_param->res1_sram_addr;
    for (i = 0; i < FREQ_SIZE; i++)
    {
        idx1 = 2 * i;
        idx2 = 3 * i;
        fft_in3 = fft_in[idx1] * fft_in[idx1] + fft_in[idx1 + 1] * fft_in[idx1 + 1];
        fft_in3 = ci_sqrt_f32(fft_in3);
        fft_in3 = 2 * logf(fft_in3); //log双精度 ，logf单精度

        tmp1 = fft_in[idx1] * w[idx2] + b[idx2];
        tmp2 = fft_in[idx1 + 1] * w[idx2 + 1] + b[idx2 + 1];
        tmp3 = fft_in3 * w[idx2 + 2] + b[idx2 + 2];
        f_data[idx2] = tmp1;
        f_data[idx2 + 1] = tmp2;
        f_data[idx2 + 2] = tmp3;
    } 

    fix_quant(f_data, fft_tmp, FREQ_SIZE*3, fix_scale, CI_NPU_BATCH_OUT_16BIT);
    /*末尾拼接两个dqt*/
    memcpy((void *)(fft_tmp + quant_size), &fix_dqt, 2 * sizeof(float));
    idx2 = 0;
    return ;
}




void decnn_layer_0_process(DpcrnDcnnCalcParamTypedef *ptr)
{
    DpcrnDcnnCalcParamTypedef *decnn_ptr = ptr;
    // 设置 a b buffer为空闲状态
    if (0 != decnn_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        decnn_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
        decnn_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
        decnn_ptr->dpcrn_load_model_param.weight_seg_size = decnn_ptr->dpcrn_load_model_param.dnn_load_weight_size;
        dpcrn_model_load(&decnn_ptr->dpcrn_load_model_param);
    }
}


void load_bigru_model()
{
    Dpcrn80kModelTyedef *ptr = get_dpcrn80k_module_param();
    DpcrnGruCalcParamTypedef *gru_ptr = (DpcrnGruCalcParamTypedef *)&ptr->bigru;
    if (0 != gru_ptr->dpcrn_load_model_param.dnn_load_weight_size)
    {
        gru_ptr->dpcrn_load_model_param.load_model_from_type = LOAD_MODEL_FROM_FLASH;
        gru_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset = 0;
        gru_ptr->dpcrn_load_model_param.weight_seg_size = gru_ptr->dpcrn_load_model_param.dnn_load_weight_size;
        gru_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
        dpcrn_model_load(&(gru_ptr->dpcrn_load_model_param));
        gru_ptr->dpcrn_load_model_param.load_batch_cnt = 0;
    }
}

uint32_t get_ai_denoise_model_addr(void)
{
    uint32_t addr, size;
    get_dnn_addr_by_id(CI_AI_DENOISE_MODEL_ID, &addr, &size);
    return addr;
}

_XIF_ void *ci_nn_denoise_create(void *module_config)
{

    npu_init();
    
    dpcrn_npu_init_for_mac(true, false, CI_NPU_OP_SIGNED, CI_NPU_OP_SIGNED, CI_NPU_BATCH_OUT_16BIT);
    
    //模型参数获取
    get_nn_denoise_model_info(get_ai_denoise_model_addr());
   // #endif
    //用户参数获取
    Dpcrn80kModelTyedef *dpcrn_model_ptr = get_dpcrn80k_module_param();
    nn_denoise_param_config_t *nn_denoise_config_ptr = (nn_denoise_param_config_t *)module_config;
    dpcrn_model_ptr->nn_denosie_param.denoise_beta = nn_denoise_config_ptr->denoise_beta;
    dpcrn_model_ptr->nn_denosie_param.denoise_beta_adaptive_mode = nn_denoise_config_ptr->denoise_beta_adaptive_mode;
    dpcrn_model_ptr->nn_denosie_param.denoise_highest_ratio      = nn_denoise_config_ptr->denoise_ratio_upper_limit;
    dpcrn_model_ptr->nn_denosie_param.denoise_sec_highest_ratio  = nn_denoise_config_ptr->denoise_ratio_upper_limit - (nn_denoise_config_ptr->denoise_ratio_upper_limit - nn_denoise_config_ptr->denoise_ratio_lower_limit)/3.0f;
    dpcrn_model_ptr->nn_denosie_param.denoise_sec_lowest_ratio   = nn_denoise_config_ptr->denoise_ratio_lower_limit + (nn_denoise_config_ptr->denoise_ratio_upper_limit - nn_denoise_config_ptr->denoise_ratio_lower_limit)/3.0f;
    dpcrn_model_ptr->nn_denosie_param.denoise_lowest_ratio       = nn_denoise_config_ptr->denoise_ratio_lower_limit;
    dpcrn_model_ptr->nn_denosie_param.denoise_energy_highest_thr     = nn_denoise_config_ptr->denoise_energy_highest_thr;
    dpcrn_model_ptr->nn_denosie_param.denoise_energy_sec_highest_thr = nn_denoise_config_ptr->denoise_energy_highest_thr - (nn_denoise_config_ptr->denoise_energy_highest_thr - nn_denoise_config_ptr->denoise_energy_lowest_thr)/4.0f;
    dpcrn_model_ptr->nn_denosie_param.denoise_energy_sec_lowest_thr  = nn_denoise_config_ptr->denoise_energy_lowest_thr + (nn_denoise_config_ptr->denoise_energy_highest_thr - nn_denoise_config_ptr->denoise_energy_lowest_thr)/2.0f;
    dpcrn_model_ptr->nn_denosie_param.denoise_energy_lowest_thr      = nn_denoise_config_ptr->denoise_energy_lowest_thr + (nn_denoise_config_ptr->denoise_energy_highest_thr - nn_denoise_config_ptr->denoise_energy_lowest_thr)/4.0f;
    dpcrn_model_ptr->nn_denosie_param.denoise_beta_enable_thr        = nn_denoise_config_ptr->denoise_energy_lowest_thr;
    return NULL;
    
}

static void quant_gru_out(Dpcrn49kModelTyedef *ptr, float const *gru_out_data)
{
    float dqt_tmp;
    float dqt_16bit_temp[2];
    uint16_t out_offset = 0;
    DpcrnDcnnCalcParamTypedef *decnn_ptr = &ptr->deconv_layer[0];
    uint16_t in_dqt_size = decnn_ptr->in_data_bitwidth * sizeof(float);

    for (int i = 0; i < decnn_ptr->in_height; i++)
    {
        relu_quant((uint32_t)gru_out_data + decnn_ptr->in_channel * sizeof(float) * i, decnn_ptr->addr_cur_indata_ptr + out_offset, decnn_ptr->in_channel, &dqt_tmp, CI_NPU_BATCH_OUT_16BIT);
        dqt_16bit_temp[0] = dqt_tmp;
        dqt_16bit_temp[1] = dqt_tmp;
        //分段16it量化，末尾拼接二个dqt
        memcpy((void *)(decnn_ptr->addr_cur_indata_ptr + out_offset + (decnn_ptr->in_channel <= 20 ? 20 : decnn_ptr->in_channel) * decnn_ptr->in_data_bitwidth), dqt_16bit_temp, 2 * sizeof(float));
        //每量化依次就把数据放在addr_cur_outdata+out_offset, 且更新out_offset
        out_offset += decnn_ptr->in_channel * decnn_ptr->in_data_bitwidth + in_dqt_size;
    }
}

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
                   uint32_t out_vector_addr)
{
    uint8_t in_data_bytewidth = bigru_ptr->in_data_bitwidth; //8bit为1个byte，16bit为2个byte
    uint8_t input_data_size = input_dim * in_data_bytewidth;
    uint8_t h_state_data_size = h_state_dim * in_data_bytewidth;
    uint8_t dqt_size = sizeof(float) * in_data_bytewidth;
    float x_dqt1[2];
#if DENUG_GRU_PRINT
    float x_dqt1[2];
    x_dqt1[0] = DQT_FAETURE;
    x_dqt1[1] = 1.0f;
#endif

    //组织数据
    //if(bigru_ptr->in_dqt_mode) //分段量化
    {
        int16_t *data_tmp = (int16_t *)input_addr;
        float *data_dst = (float *)in_vect_sram;
        float *data_dqt = (float *)(input_addr + input_data_size);
        for (int i = 0; i < input_dim; i += 4)
        {
            data_dst[i] = data_tmp[i] * data_dqt[0];         //将定点Input还原为float
            data_dst[i + 1] = data_tmp[i + 1] * data_dqt[0]; //将定点Input还原为float
            data_dst[i + 2] = data_tmp[i + 2] * data_dqt[0]; //将定点Input还原为float
            data_dst[i + 3] = data_tmp[i + 3] * data_dqt[0]; //将定点Input还原为float
        }

        //Input和hstate的浮点统一量化为定点
        memcpy((void *)(in_vect_sram + input_dim * sizeof(float)), (void *)h_state_addr, h_state_dim * sizeof(float)); //加载Lstm(浮点)
        relu_quant(in_vect_sram, in_vect_tcm, (input_dim + h_state_dim), x_dqt1, CI_NPU_BATCH_OUT_16BIT);
#if DENUG_GRU_PRINT
        memcpy(x_dqt1, (void *)(in_vect_tcm + input_data_size + h_state_data_size), sizeof(float) * in_data_bytewidth);
#endif
    }

    //更新门+重置门计算
    uint16_t in_seg_dim = input_dim + h_state_dim;
    uint16_t out_dim = z_out_dim + r_out_dim;
    uint32_t vector_out_addr_t = out_vector_addr;

    dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                 in_vect_tcm,
                                 vector_out_addr_t,
                                 bigru_ptr->in_vector_wsize,
                                 out_dim,
                                 in_seg_dim);

#if DENUG_GRU_PRINT
    int16_t *mac_x = (int16_t *)in_vect_tcm;
    float *quant_sram = (float *)in_vect_sram;
    // mprintf("\r\n");
    // float * h_state_ptr1 = h_state_addr;
    // mprintf("quant_src1: \r\n");
    // for (int i = 0; i < 24; i++)
    // {
    //    mprintf(" %04d,", (int)(h_state_ptr1[i]*10000));
    //    if(i == input_dim-1)
    //    {
    //        mprintf("\r\n");
    //    }
    // }
    // mprintf("\r\n");
    // mprintf("quant_src: \r\n");
    // for (int i = 0; i < in_seg_dim; i++)
    // {
    //    mprintf(" %04d,", (int)(quant_sram[i]*10000));
    //    if(i == input_dim-1)
    //    {
    //        mprintf("\r\n");
    //    }
    // }
    // mprintf("\r\n");

    // mprintf("mac_x1 dqt:%d : \r\n",(int)(x_dqt1[0]* 1000000));
    // for (int i = 0; i < in_seg_dim; i++)
    // {
    //     mprintf(" %04d,", (int)(mac_x[i]*x_dqt1[0]*10000));
    //     // mprintf(" %04d,", (int)(mac_x[i]*10000));
    //     if(i == input_dim-1)
    //     {
    //        mprintf("\r\n");
    //     }
    // }
    // mprintf("\r\n");

    // int8_t *mac_w = (int8_t *)addr_wtcm;
    // mprintf("mac_w : \r\n");
    // for (int i = 0; i < in_seg_dim; i++)
    // {
    //    mprintf(" %d,", mac_w[i]);
    // }
    // mprintf("\r\n");

    // float* mac_out = (float*)vector_out_addr_t;
    // mprintf("mac_out1 : \r\n");
    // for (int i = 0; i < out_dim; i++)
    // {
    //    mprintf(" %04d,", (int)(mac_out[i]*10000));
    // }
    // mprintf("\r\n");
#endif

    //更新门+重置门计算结果进行sigmod
    float *data_wrap = (float *)out_vector_addr;
    float *sum_z = data_wrap;
    float *sum_r = data_wrap + z_out_dim;
    float *h_state_sram_ptr = (float *)(in_vect_sram + input_dim * sizeof(float));

    for (int m = 0; m < z_out_dim; m += 4)
    {
        sum_z[m] = ci_sigmoid(sum_z[m]);
        sum_z[m + 1] = ci_sigmoid(sum_z[m + 1]);
        sum_z[m + 2] = ci_sigmoid(sum_z[m + 2]);
        sum_z[m + 3] = ci_sigmoid(sum_z[m + 3]);

        h_state_sram_ptr[m] = ci_sigmoid(sum_r[m]) * h_state_sram_ptr[m];
        h_state_sram_ptr[m + 1] = ci_sigmoid(sum_r[m + 1]) * h_state_sram_ptr[m + 1];
        h_state_sram_ptr[m + 2] = ci_sigmoid(sum_r[m + 2]) * h_state_sram_ptr[m + 2];
        h_state_sram_ptr[m + 3] = ci_sigmoid(sum_r[m + 3]) * h_state_sram_ptr[m + 3];
    }

    //隐藏门计算
    vector_out_addr_t += (z_out_dim * sizeof(float)); //输出偏移到更新门之后的位置 覆盖重置门
    out_dim = h_out_dim;

    int32_t wtcm_offset =
        ((input_dim + h_state_dim) * bigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 2) * z_out_dim +
        ((input_dim + h_state_dim) * bigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 2) * r_out_dim;
    addr_wtcm += wtcm_offset; //权重偏移到隐藏门

    relu_quant(in_vect_sram, in_vect_tcm, (input_dim + h_state_dim), x_dqt1, CI_NPU_BATCH_OUT_16BIT); //量化

    dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                 in_vect_tcm,
                                 vector_out_addr_t,
                                 bigru_ptr->in_vector_wsize,
                                 out_dim,
                                 in_seg_dim);

#if DENUG_GRU_PRINT
    int16_t *mac_x2 = (int16_t *)in_vect_tcm;
    // mprintf("\r\n");
    // mprintf("mac_x2 dqt:%d : \r\n",(int)(x_dqt1[0]* 1000000));
    // for (int i = 0; i < in_seg_dim; i++)
    // {
    //    mprintf(" %04d,", (int)(mac_x2[i]*x_dqt1[0]*10000));
    // //    mprintf(" %04d,", (int)(mac_x2[i]*10000));
    //    if(i == input_dim-1)
    //    {
    //        mprintf("\r\n");
    //    }
    // }
    // mprintf("\r\n");

    // float* mac_out2 = (float*)out_vector_addr;
    // mprintf("mac_out2 : \r\n");
    // for (int i = 0; i < out_dim; i++)
    // {
    //    mprintf(" %d,", (int)(mac_out[i]*10000));
    // }
    // mprintf("\r\n");
#endif
    float *h_state_ptr = (float *)h_state_addr;
    float *data_wrap_z = (float *)out_vector_addr;
    float *data_wrap_h = (float *)(out_vector_addr + z_out_dim * sizeof(float)); //指到隐藏门的输出
    float *output_addr = (float *)out_vector_addr;
    float tmpf[4] = {0};

    for (int m = 0; m < h_out_dim; m += 4)
    {
        tmpf[0] = data_wrap_z[m] * h_state_ptr[m] + (1 - data_wrap_z[m]) * tansig_approx(data_wrap_h[m]);
        tmpf[1] = data_wrap_z[m + 1] * h_state_ptr[m + 1] + (1 - data_wrap_z[m + 1]) * tansig_approx(data_wrap_h[m + 1]);
        tmpf[2] = data_wrap_z[m + 2] * h_state_ptr[m + 2] + (1 - data_wrap_z[m + 2]) * tansig_approx(data_wrap_h[m + 2]);
        tmpf[3] = data_wrap_z[m + 3] * h_state_ptr[m + 3] + (1 - data_wrap_z[m + 3]) * tansig_approx(data_wrap_h[m + 3]);
        h_state_ptr[m] = one_float_saturate(tmpf[0], MIN_VAL, MAX_VAL);
        h_state_ptr[m + 1] = one_float_saturate(tmpf[1], MIN_VAL, MAX_VAL);
        h_state_ptr[m + 2] = one_float_saturate(tmpf[2], MIN_VAL, MAX_VAL);
        h_state_ptr[m + 3] = one_float_saturate(tmpf[3], MIN_VAL, MAX_VAL);
        output_addr[m] = h_state_ptr[m];
        output_addr[m + 1] = h_state_ptr[m + 1];
        output_addr[m + 2] = h_state_ptr[m + 2];
        output_addr[m + 3] = h_state_ptr[m + 3];
    }
}

/**
 * @brief 支持分批搬运模型、并行计算多帧bigru的接口
 * 
 * @param bigru_ptr 当前层的参数信息
 * @param w_buffer_index A/B TCM BUFFER编号
 * @param frame_cnt 帧计数
 * @param load_batch_cnt 模型加载计数
 * @param load_batch_num 模型加载总次数
 */
void dpcrn_bigru_frame_process(DpcrnGruCalcParamTypedef *bigru_ptr,
                               ci_npu_w_buffer_index_t w_buffer_index,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num)
{
    DpcrnMemParamTypedef *dpcrn_mem = get_dpcrn_mem_param();

    //input
    uint8_t in_data_bytewidth = bigru_ptr->in_data_bitwidth; //8bit为1个byte，16bit为2个byte
    uint32_t input_dim = bigru_ptr->in_dim;
    uint32_t input_data_size = input_dim * in_data_bytewidth;
    uint8_t in_dqt_size = 0;
    if (true == bigru_ptr->in_dqt_mode) //分段量化输入
    {
        in_dqt_size = sizeof(float) * in_data_bytewidth;
    }
    uint32_t input_one_frame_size = bigru_ptr->in_height * (input_data_size + in_dqt_size);
    uint32_t input_cur_frame_addr = bigru_ptr->addr_cur_indata_ptr + frame_cnt * input_one_frame_size;

    //h_state
    uint32_t h_state_dim = bigru_ptr->hid_dim;
    uint32_t h_state_data_size = h_state_dim * sizeof(float);
    uint32_t h_state_addr = dpcrn_mem->bigru_hstate_addr; //存的是浮点

    //前向输出
    uint32_t fz_out_dim = bigru_ptr->fz_out_dim;
    uint32_t fr_out_dim = bigru_ptr->fr_out_dim;
    uint32_t fh_out_dim = bigru_ptr->fh_out_dim;

    //后向输出
    uint32_t bz_out_dim = bigru_ptr->bz_out_dim;
    uint32_t br_out_dim = bigru_ptr->br_out_dim;
    uint32_t bh_out_dim = bigru_ptr->bh_out_dim;

    //MAC计算输出浮点
    uint32_t in_vect_tcm = dpcrn_mem->in_vect_tcm_addr;
    uint32_t in_vect_sram = dpcrn_mem->quant_sram_addr;
    //uint32_t out_vect_tcm = dpcrn_mem->rstl_2_tcm_addr;
    uint32_t out_vect_tcm = dpcrn_mem->rstl_1_tcm_addr + input_one_frame_size; //因rstl_2_tcm_addr的内存较小，所以复用rstl_1_tcm_addr
    uint32_t out_vect_data_size = fh_out_dim * sizeof(float);

    //量化输出地址
    uint8_t out_dqt_size = 0;
    uint8_t out_data_bytewidth = bigru_ptr->out_data_bitwidth; //8bit为1个byte，16bit为2个byte
    if (true == bigru_ptr->out_dqt_mode)                       //分段量化输出
    {
        out_dqt_size = sizeof(float) * out_data_bytewidth;
    }
    uint32_t out_data_size = (fh_out_dim + bh_out_dim) * out_data_bytewidth;
    uint32_t out_one_frame_size = bigru_ptr->in_height * (out_data_size + out_dqt_size);
    uint32_t out_cur_frame_addr = bigru_ptr->addr_cur_outdata_ptr + frame_cnt * out_one_frame_size;

    //模型地址
    uint32_t addr_wtcm = bigru_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    //配置1次
    npu_csr_write(NPU_REG_RD_WBUF_IDX, w_buffer_index);

    /*********************************************前向计算***********************************************/
    if(((0 == load_batch_cnt) && (load_batch_num == 2)) || (load_batch_num == 1))
    {
        //bigru的初始化隐藏状态为0值
        memset((void *)h_state_addr, 0x00, h_state_data_size);
        memset((void *)in_vect_sram, 0, (input_dim + h_state_dim) * sizeof(float));

        for (int forward_height_cnt = 0; forward_height_cnt < bigru_ptr->in_height; forward_height_cnt++)
        {
            //输入数据地址偏移
            uint32_t forward_input_addr = input_cur_frame_addr + forward_height_cnt * (input_data_size + in_dqt_size);
            //前向输出结果全部保存
            volatile uint32_t forward_vect_out_addr = out_vect_tcm + forward_height_cnt * (out_vect_data_size * 2); //跟后向的结果交替的排布
            //单次3门计算
            bigru_process(bigru_ptr,
                          forward_input_addr,
                          input_dim,
                          h_state_addr,
                          h_state_dim,
                          in_vect_tcm,
                          in_vect_sram,
                          addr_wtcm,
                          fz_out_dim,
                          fr_out_dim,
                          fh_out_dim,
                          forward_vect_out_addr);
#if DENUG_GRU_PRINT
            int8_t *mac_w = (int8_t *)(0x1fff4000+addr_wtcm);
            mprintf("mac_w : \r\n");
            for (int i = 0; i < 48; i++)
            {
               mprintf(" %d,", mac_w[i]);
            }
            mprintf("\r\n");

            float *dqt_tmp = (float *)(forward_input_addr+input_data_size);
            int16_t *quant_out = (int16_t *)forward_input_addr;
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %d,", quant_out[i]);
            }
            mprintf("\r\n");

            mprintf("backword bigru dqt=%d, idx= %d, quant_out_float: \r\n", (int)(dqt_tmp[0] * 100000), forward_height_cnt);
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %04d,", (int)(quant_out[i] * (dqt_tmp[0]) * 10000));
            }
            mprintf("\r\n");

            float *quant_sram = (float *)forward_vect_out_addr;
            mprintf("backword bigru quant_sram_addr %d: \r\n",forward_height_cnt);
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %04d,", (int)(quant_sram[i]*100000));
            }
            mprintf("\r\n");
            mprintf("\r\n");
#endif
        }
    }

    /*********************************************后向计算***********************************************/
    if(load_batch_num == 1)
    {
        //模型排布为input+h_state+dqt+bias
        int32_t wtcm_offset =
            ((input_dim + h_state_dim) * bigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 2) * fz_out_dim +
            ((input_dim + h_state_dim) * bigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 2) * fr_out_dim +
            ((input_dim + h_state_dim) * bigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 2) * fh_out_dim;

        //权重偏移到后向权重
        addr_wtcm += wtcm_offset;
    }

    if(((1 == load_batch_cnt) && (load_batch_num == 2)) || (load_batch_num == 1))
    {
        //bigru的初始化隐藏状态为0值
        memset((void *)h_state_addr, 0x00, h_state_data_size);
        memset((void *)in_vect_sram, 0, (input_dim + h_state_dim) * sizeof(float));

        //后向计算
        for (int backword_height_cnt = bigru_ptr->in_height - 1; backword_height_cnt >= 0; backword_height_cnt--)
        {
            //输入数据地址偏移
            uint32_t backword_input_addr = input_cur_frame_addr + backword_height_cnt * (input_data_size + in_dqt_size);
            //MAC计算输出地址，跟前向的结果交替的排布
            volatile uint32_t backword_vect_out_addr = out_vect_tcm + backword_height_cnt * (out_vect_data_size * 2) + out_vect_data_size; //跟前向的结果交替的排布
            //单次3门计算
            bigru_process(bigru_ptr,
                          backword_input_addr,
                          input_dim,
                          h_state_addr,
                          h_state_dim,
                          in_vect_tcm,
                          in_vect_sram,
                          addr_wtcm,
                          bz_out_dim,
                          br_out_dim,
                          bh_out_dim,
                          backword_vect_out_addr);
            float dqt_tmp[2] = {0.0f, 0.0f};
            //后向计算完一次，就将前向和后向结果拼接，量化到输出buffer
            uint32_t forward_vect_out_addr = backword_vect_out_addr - out_vect_data_size;                        //从最后一段开始量化
            uint32_t quant_out_addr = out_cur_frame_addr + backword_height_cnt * (out_data_size + out_dqt_size); //结果从后往前放
            //npu_store(in_vect_sram, (uint16_t)forward_vect_out_addr, (fh_out_dim + bh_out_dim) * sizeof(float));
            // relu_quant内已经拷贝了dqt
            relu_quant(forward_vect_out_addr, quant_out_addr, (fh_out_dim + bh_out_dim), &dqt_tmp, (out_data_bytewidth - 1));
#if DENUG_GRU_PRINT
            float *quant_sram = (float *)forward_vect_out_addr;
            int16_t *quant_out = (int16_t *)quant_out_addr;
            mprintf("bigru quant_sram_addr %d: \r\n",backword_height_cnt);
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %04d,", (int)(quant_sram[i]*10000));
            }
            mprintf("\r\n");

            mprintf("bigru quant_out_short : \r\n");
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %d,", quant_out[i]);
            }
            mprintf("\r\n");

            mprintf("bigru dqt=%d, idx= %d, quant_out_float: \r\n", (int)(dqt_tmp[0] * 10000), backword_height_cnt);
            for (int i = 0; i < bigru_ptr->in_dim; i++)
            {
                mprintf(" %04d,", (int)(quant_out[i] * (dqt_tmp[0]) * 10000));
            }
            mprintf("\r\n");
            mprintf("\r\n");
#endif
        }
    }
}

/**
 * @brief 支持分批搬运模型、并行计算多帧bigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param gru_next_ptr 下一层的参数信息
 */
void dpcrn_bigru(DpcrnGruCalcParamTypedef *bigru_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr)
{
    DpcrnMemParamTypedef *dpcrn_men = get_dpcrn_mem_param();
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();
    int load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index; //获取当前正在加载的A-B-buf索引;
    //搬运批次<=1时，提前加载下一层第一批模型
#if 1
    //搬运批次>=2时，提前加载当前层下一批模型
    if (bigru_ptr->dpcrn_load_model_param.load_batch_num >= 2)
    {
        //模型分批搬运
        for (bigru_ptr->dpcrn_load_model_param.load_batch_cnt = 0; bigru_ptr->dpcrn_load_model_param.load_batch_cnt < bigru_ptr->dpcrn_load_model_param.load_batch_num; bigru_ptr->dpcrn_load_model_param.load_batch_cnt++)
        {
            //等待当前层第1批模型搬运完成
            dnn_module_param_ptr->cur_use_w_tcm_index = get_calc_w_buf_index();
            load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index; //获取当前正在加载的A-B-buf索引

            //timer0_start_count();
            if (!wait_w_buf_load_done(load_wtcm_index))
            {
                CI_ASSERT(0, "");
                return false;
            }
#if DENUG_GRU_PRINT
            mprintf("curr load_wtcm_index:%d \r\n", load_wtcm_index);
#endif
            //timer0_end_count("w3"); //0us
            set_w_buf_state(!load_wtcm_index, W_BUF_STATE_IDLE);

            //加载下一层第一批模型
            if (bigru_ptr->dpcrn_load_model_param.load_batch_cnt != bigru_ptr->dpcrn_load_model_param.load_batch_num - 1)
            {
                //加载当前层下一批的模型
                bigru_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset += bigru_ptr->dpcrn_load_model_param.dnn_load_weight_size;
                bigru_ptr->dpcrn_load_model_param.weight_seg_size = bigru_ptr->dpcrn_load_model_param.dnn_load_weight_size;
                bigru_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
                dpcrn_model_load(&(bigru_ptr->dpcrn_load_model_param));
            }
            else if (next_load_model_ptr && (0 != next_load_model_ptr->dnn_load_weight_size)) //提前加载下一层的模型
            {
                next_load_model_ptr->load_model_from_type = LOAD_MODEL_FROM_FLASH;
                next_load_model_ptr->load_model_layer_flash_addr_offset = 0;
                //分批加载时每次加载模型大小 = 分批加载时每批加载8bit的模型大小
                next_load_model_ptr->weight_seg_size = next_load_model_ptr->dnn_load_weight_size;
                //模型加载偏移，在tcm中的偏移
                next_load_model_ptr->dnn_dst_wt_offset = 0;
                //模型加载
                dpcrn_model_load(next_load_model_ptr);
            }
             //并行帧，搬运一次模型，gru计算dpcrn_men->max_para_fram次
            for (int gru_inlayer_frame_cnt = 0; gru_inlayer_frame_cnt < dpcrn_men->max_para_fram; gru_inlayer_frame_cnt++)
            {
                dpcrn_bigru_frame_process(bigru_ptr,
                                          load_wtcm_index,
                                          gru_inlayer_frame_cnt,
                                          bigru_ptr->dpcrn_load_model_param.load_batch_cnt,
                                          bigru_ptr->dpcrn_load_model_param.load_batch_num);
            }
        }
    }
#endif
}

/**
 * @brief 支持分批搬运模型、并行计算多帧bigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param w_buffer_list A/B TCM BUFFER编号表
 * @param frame_cnt 帧计数
 * @param load_batch_cnt 模型加载计数
 * @param load_batch_num 模型加载总次数
 */
void dpcrn_sigru_frame_process(DpcrnGruCalcParamTypedef *sigru_ptr,
                               ci_npu_w_buffer_index_t *w_buffer_list,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num)
{
    DpcrnMemParamTypedef *gru_mem = get_dpcrn_mem_param();

    //input
    uint8_t in_data_bytewidth = sigru_ptr->in_data_bitwidth; //8bit为1个byte，16bit为2个byte
    uint32_t input_dim = sigru_ptr->in_dim;
    uint32_t input_data_size = input_dim * in_data_bytewidth;
    uint8_t in_dqt_size = 0;
    if (true == sigru_ptr->in_dqt_mode) //分段量化输入
    {
        in_dqt_size = sizeof(float) * in_data_bytewidth;
    }
    uint32_t input_one_frame_size = sigru_ptr->in_height * (input_data_size + in_dqt_size);
    uint32_t input_cur_frame_addr = sigru_ptr->addr_cur_indata_ptr + frame_cnt * input_one_frame_size; //每帧输入输出起始地址

    //h_state
    uint32_t h_state_dim = sigru_ptr->hid_dim;
    uint32_t h_state_data_size = h_state_dim * in_data_bytewidth;
    uint32_t h_state_addr = gru_mem->sigru_hstate_addr; //存的是定点

    //前向输出
    uint32_t fz_out_dim = sigru_ptr->fz_out_dim;
    uint32_t fr_out_dim = sigru_ptr->fr_out_dim;
    uint32_t fh_out_dim = sigru_ptr->fh_out_dim;

    //MAC计算输出浮点
    uint32_t in_vect_tcm = gru_mem->in_vect_tcm_addr;
    uint32_t in_vect_sram = gru_mem->quant_sram_addr;
    uint32_t out_vect_tcm = gru_mem->out_vect_tcm_addr; //参数化 //MAC计算输出地址，每帧用同样的buffer
    uint32_t out_vect_data_size = fh_out_dim * sizeof(float);

    //量化输出地址
    uint8_t out_dqt_size = 0;
    uint8_t out_data_bytewidth = sigru_ptr->out_data_bitwidth; //8bit为1个byte，16bit为2个byte
    if (true == sigru_ptr->out_dqt_mode)                       //分段量化输出
    {
        out_dqt_size = sizeof(float) * out_data_bytewidth;
    }
    uint32_t out_data_size = fh_out_dim * out_data_bytewidth;
    uint32_t out_one_frame_size = sigru_ptr->in_height * (out_data_size + out_dqt_size);
    uint32_t out_cur_frame_addr = sigru_ptr->addr_cur_outdata_ptr + frame_cnt * out_one_frame_size; //每帧量化输出地址，前向计算完后，后向计算时才量化

    // //模型地址
    // uint32_t addr_wtcm = sigru_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    // //配置1次
    // npu_csr_write(NPU_REG_RD_WBUF_IDX, w_buffer_index);

    /*********************************************前向计算***********************************************/
    for (int forward_height_cnt = 0; forward_height_cnt < sigru_ptr->in_height; forward_height_cnt++)
    {
        //输入数据地址偏移
        uint32_t forward_input_addr = input_cur_frame_addr + forward_height_cnt * (input_data_size + in_dqt_size);
        //输入的hstate地址偏移
        volatile uint32_t forward_vect_out_addr = h_state_addr + forward_height_cnt * (h_state_data_size + in_dqt_size);
        //单次3门计算
        sigru_process(sigru_ptr,
                      forward_input_addr,
                      input_dim,
                      forward_vect_out_addr,
                      h_state_dim,
                      in_vect_tcm,
                      in_vect_sram,
                      w_buffer_list,
                      fz_out_dim,
                      fr_out_dim,
                      fh_out_dim,
                      out_vect_tcm);
        float dqt_tmp[2] = {0.0f, 0.0f};
        //前向计算完一次，就量化一次到输出buffer
        uint32_t quant_out_addr = out_cur_frame_addr + forward_height_cnt * (out_data_size + out_dqt_size);
        //npu_store(in_vect_sram, (uint16_t)out_vect_tcm, fz_out_dim * sizeof(float));
        // relu_quant内已经拷贝了dqt
        relu_quant(out_vect_tcm, quant_out_addr, fz_out_dim, &dqt_tmp, (out_data_bytewidth - 1));
#if DENUG_GRU_PRINT
        float *quant_sram = (float *)out_vect_tcm;
        int16_t *quant_out = (int16_t *)quant_out_addr;
        float *dqt_out = (float *)(quant_out_addr + out_data_size);
        if(forward_height_cnt == 29)
        {
            mprintf("sigru quant_sram_addr idx:%d: ",forward_height_cnt);
            for (int i = 0; i < sigru_ptr->in_dim; i++)
            {
                mprintf(" %04d,", (int)(quant_sram[i]*10000));
            }
            mprintf("\r\n");
        }
#endif
    }
}

/**
 * @brief 支持分批搬运模型、并行计算多帧sigru的接口
 * 
 * @param gru_ptr 当前层的参数信息
 * @param gru_next_ptr 下一层的参数信息
 */
void dpcrn_sigru(DpcrnGruCalcParamTypedef *sigru_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr)
{
    DpcrnMemParamTypedef *dpcrn_men = get_dpcrn_mem_param();
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();
    int load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index; //获取当前正在加载的A-B-buf索引
    //搬运批次<=1时，提前加载下一层第一批模型

#if 1
    //搬运批次>=2时，提前加载当前层下一批模型
    if (sigru_ptr->dpcrn_load_model_param.load_batch_num >= 2)
    {
        ci_npu_w_buffer_index_t w_buffer_list[2] = {0};

        //模型分批搬运
        for (sigru_ptr->dpcrn_load_model_param.load_batch_cnt = 0; sigru_ptr->dpcrn_load_model_param.load_batch_cnt < sigru_ptr->dpcrn_load_model_param.load_batch_num; sigru_ptr->dpcrn_load_model_param.load_batch_cnt++)
        {
            //等待当前层第1批模型搬运完成
            dnn_module_param_ptr->cur_use_w_tcm_index = get_calc_w_buf_index();
            load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index; //获取当前正在加载的A-B-buf索引
            w_buffer_list[sigru_ptr->dpcrn_load_model_param.load_batch_cnt] = load_wtcm_index;

            //timer0_start_count();
            if (!wait_w_buf_load_done(load_wtcm_index))
            {
                CI_ASSERT(0, "");
                return false;
            }
            //timer0_end_count("w3"); //0us
            set_w_buf_state(!load_wtcm_index, W_BUF_STATE_IDLE);
            
            //加载当前层下一批的模型
            if (sigru_ptr->dpcrn_load_model_param.load_batch_cnt != (sigru_ptr->dpcrn_load_model_param.load_batch_num - 1))
            {
                sigru_ptr->dpcrn_load_model_param.load_model_layer_flash_addr_offset += sigru_ptr->dpcrn_load_model_param.dnn_load_weight_size;
                sigru_ptr->dpcrn_load_model_param.weight_seg_size = sigru_ptr->dpcrn_load_model_param.dnn_load_weight_size;
                sigru_ptr->dpcrn_load_model_param.dnn_dst_wt_offset = 0;
                dpcrn_model_load(&(sigru_ptr->dpcrn_load_model_param));
            }
        }

        //并行帧，搬运一次模型，sigru计算dpcrn_men->max_para_fram次
        for (int sigru_inlayer_frame_cnt = 0; sigru_inlayer_frame_cnt < dpcrn_men->max_para_fram; sigru_inlayer_frame_cnt++)
        {
            dpcrn_sigru_frame_process(sigru_ptr,
                                      &w_buffer_list,
                                      sigru_inlayer_frame_cnt,
                                      sigru_ptr->dpcrn_load_model_param.load_batch_cnt,
                                      sigru_ptr->dpcrn_load_model_param.load_batch_num);
        }
        
        //sigru计算完成才搬运下一层的模型
        if (next_load_model_ptr && (0 != next_load_model_ptr->dnn_load_weight_size))
        {
            //每层模型当前加载偏移地址，相对于每层的FLASH基地址
            next_load_model_ptr->load_model_layer_flash_addr_offset = 0;
            //分批加载时每次加载模型大小 = 分批加载时每批加载8bit的模型大小
            next_load_model_ptr->weight_seg_size = next_load_model_ptr->dnn_load_weight_size;
            //模型加载偏移，在tcm中的偏移
            next_load_model_ptr->dnn_dst_wt_offset = 0;
            //模型加载
            dpcrn_model_load(next_load_model_ptr); //B buffer
        }
    }
#endif
}

void dpcrn_dense_frame_process(DpcrnDenseCalcParamTypedef *dense_ptr,
                               ci_npu_w_buffer_index_t w_buffer_index,
                               uint8_t frame_cnt,
                               uint32_t load_batch_cnt,
                               uint32_t load_batch_num)
{
    //input
    uint8_t in_data_bytewidth = dense_ptr->in_data_bitwidth; //8bit为1个byte，16bit为2个byte
    uint32_t input_data_size = dense_ptr->in_dim * in_data_bytewidth;
    uint8_t in_dqt_size = 0;
    if (true == dense_ptr->in_dqt_mode) //分段量化输入
    {
        in_dqt_size = sizeof(float) * in_data_bytewidth;
    }
    uint32_t input_one_frame_size = dense_ptr->in_height * (input_data_size + in_dqt_size);
    uint32_t input_cur_frame_addr = dense_ptr->addr_cur_indata_ptr + frame_cnt * input_one_frame_size; //每帧输入输出起始地址

    //MAC计算输出
    DpcrnMemParamTypedef *gru_mem = get_dpcrn_mem_param();
    uint32_t in_vect_tcm = gru_mem->in_vect_tcm_addr;
    uint32_t out_vect_tcm = gru_mem->out_vect_tcm_addr; //MAC计算输出地址
    uint32_t in_vect_sram = gru_mem->quant_sram_addr;
    uint32_t out_vect_data_size = dense_ptr->out_dim * sizeof(float);

    //量化输出
    uint8_t out_dqt_size = 0;
    uint8_t out_data_bytewidth = dense_ptr->out_data_bitwidth; //8bit为1个byte，16bit为2个byte
    if (true == dense_ptr->out_dqt_mode)                       //分段量化输出
    {
        out_dqt_size = sizeof(float) * out_data_bytewidth;
    }
    uint32_t out_data_size = dense_ptr->out_dim * out_data_bytewidth;
    uint32_t out_one_frame_size = dense_ptr->in_height * (out_data_size + out_dqt_size);
    uint32_t out_cur_frame_addr = dense_ptr->addr_cur_outdata_ptr + frame_cnt * out_one_frame_size;

    //模型地址
    uint32_t addr_wtcm = dense_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    //配置1次
    npu_csr_write(NPU_REG_RD_WBUF_IDX, w_buffer_index);

    //计算输出
    for (int height_cnt = 0; height_cnt < dense_ptr->in_height; height_cnt++)
    {
        //组织输入数据
        memcpy((void *)(in_vect_tcm), (void *)(input_cur_frame_addr + height_cnt * (input_data_size + in_dqt_size)), (input_data_size + in_dqt_size));

        dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                     in_vect_tcm,
                                     out_vect_tcm,
                                     dense_ptr->in_vector_wsize,
                                     dense_ptr->out_dim,
                                     dense_ptr->in_seg_dim);

        //计算完一次，就量化一次到输出buffer
        float dqt_tmp[2] = {0.0f, 0.0f};
        uint32_t quant_out_addr = out_cur_frame_addr + height_cnt * (out_data_size + out_dqt_size);
        //npu_store(in_vect_sram, (uint16_t)out_vect_tcm, dense_ptr->out_dim * sizeof(float));
        // relu_quant内已经拷贝了dqt
        relu_quant(out_vect_tcm, quant_out_addr, dense_ptr->out_dim, &dqt_tmp, (out_data_bytewidth - 1));

#if DENUG_GRU_PRINT
        float *quant_sram = (float *)out_vect_tcm;
        int16_t *quant_out = (int16_t *)quant_out_addr;
        mprintf("dense quant_sram_addr %d: \r\n",height_cnt);
        for (int i = 0; i < dense_ptr->in_dim; i++)
        {
            mprintf(" %04d,", (int)(quant_sram[i]*10000));
        }
        mprintf("\r\n");

        mprintf("dense quant_out_short : \r\n");
        for (int i = 0; i < dense_ptr->in_dim; i++)
        {
            mprintf(" %d,", quant_out[i]);
        }
        mprintf("\r\n");

        mprintf("dense dqt=%d, idx= %d, quant_out_float: \r\n", (int)(dqt_tmp[0] * 10000), height_cnt);
        for (int i = 0; i < dense_ptr->in_dim; i++)
        {
            mprintf(" %04d,", (int)(quant_out[i] * (dqt_tmp[0]) * 10000));
        }
        mprintf("\r\n");
        mprintf("\r\n");
#endif
    }

}

/**
 * @brief 支持分批搬运模型、并行计算多帧dense的接口
 * 
 * @param dense_ptr 当前层的参数信息
 * @param dense_next_ptr 下一层的参数信息
 */
void dpcrn_dense(DpcrnDenseCalcParamTypedef *dense_ptr,
                 DpcrnLoadModelParamTypedef *next_load_model_ptr)
{
    DpcrnMemParamTypedef *dpcrn_mem = get_dpcrn_mem_param();
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();
    int load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index; //获取当前正在加载的A-B-buf索引
    //搬运批次<=1时，提前加载下一层第一批模型

    if (dense_ptr->dpcrn_load_model_param.load_batch_num <= 1)
    {
        //拿到模型搬运完成TCM编号
        if (0 != dense_ptr->dpcrn_load_model_param.dnn_load_weight_size)
        {
            dnn_module_param_ptr->cur_use_w_tcm_index = get_calc_w_buf_index();
            load_wtcm_index = dnn_module_param_ptr->cur_use_w_tcm_index;

            //timer0_start_count();
            if (!wait_w_buf_load_done(load_wtcm_index))
            {
                CI_ASSERT(0, "");
                return false;
            }
            //timer0_end_count("w5");
            set_w_buf_state(!load_wtcm_index, W_BUF_STATE_IDLE);
        }
#if DENUG_GRU_PRINT
        mprintf("curr load_wtcm_index:%d \r\n", load_wtcm_index);
#endif
         //加载下一层的模型
        if (next_load_model_ptr && (0 != next_load_model_ptr->dnn_load_weight_size))
        {
            next_load_model_ptr->load_model_layer_flash_addr_offset = 0;
            next_load_model_ptr->dnn_dst_wt_offset = 0;
            next_load_model_ptr->weight_seg_size = next_load_model_ptr->dnn_load_weight_size;
            dpcrn_model_load(next_load_model_ptr);
        }

        for (int dense_inlayer_frame_cnt = 0; dense_inlayer_frame_cnt < dpcrn_mem->max_para_fram; dense_inlayer_frame_cnt++)
        {
            dpcrn_dense_frame_process(dense_ptr,
                                      load_wtcm_index, dense_inlayer_frame_cnt,
                                      dense_ptr->dpcrn_load_model_param.load_batch_cnt,
                                      dense_ptr->dpcrn_load_model_param.load_batch_num);
        }
       

        
    }
}

void dpcrn_add_layernorml1_with_convlayer5(DpcrnCnnCalcParamTypedef *conv_layer,
                                           DpcrnLayerNormalCalcParamTypedef *ln_ptr)
{
    DpcrnMemParamTypedef *dpcrn_mem = get_dpcrn_mem_param();
    int add_frame_number = dpcrn_mem->max_para_fram;

    //数据源都是16bit+dqt的数据
    uint32_t src_addr_conv5 = conv_layer->addr_cur_outdata_ptr;
    uint32_t src_addr_norml7 = ln_ptr->addr_cur_outdata_ptr;
    uint32_t src_data_size = ln_ptr->in_dim * ln_ptr->out_data_bitwidth;
    uint32_t src_dqt_size = ln_ptr->out_data_bitwidth * sizeof(float);
    uint32_t input_one_frame_size = ln_ptr->in_height * (src_data_size + src_dqt_size);
    uint32_t output_one_frame_size = input_one_frame_size;

    //累加后输出的也是16bit+dqt的数据
    uint32_t dst_addr1 = dpcrn_mem->res5_sram_addr;
    uint32_t dst_addr2 = dpcrn_mem->rstl_2_tcm_addr;
    uint32_t dst_data_size = src_data_size;
    uint32_t dst_dqt_size = src_dqt_size;
    float fix_dqt[2] = {0.0f, 0.0f};

    //反量化回浮点再累加
    uint32_t f_data_size = ln_ptr->in_dim * sizeof(float);
    float *f_data_tcm_1 = (float *)dpcrn_mem->in_vect_tcm_addr;
    float *f_data_tcm_2 = (float *)dpcrn_mem->out_vect_tcm_addr;
    // float f_data_1 = 0.0f;
    // float f_data_2 = 0.0f;

    //量化回16bit
    float *quant_addr_sram = (float *)dpcrn_mem->quant_sram_addr;
    float *quant_addr_sram_2 = (float *)dpcrn_mem->quant_sram_addr + ln_ptr->in_dim;

    for (int add_frame_cnt = 0; add_frame_cnt < add_frame_number; add_frame_cnt++)
    {
        uint32_t cur_frame_input_addr_1 = conv_layer->addr_cur_outdata_ptr + add_frame_cnt * input_one_frame_size;
        uint32_t cur_frame_input_addr_2 = ln_ptr->addr_cur_outdata_ptr + add_frame_cnt * input_one_frame_size;

        uint32_t cur_frame_output_addr_1 = dpcrn_mem->res5_sram_addr + add_frame_cnt * output_one_frame_size;
        uint32_t cur_frame_output_addr_2 = dpcrn_mem->rstl_2_tcm_addr + add_frame_cnt * output_one_frame_size;

        //conv_layer5的输出从定点还原为浮点
        for (int height_cnt = 0; height_cnt < ln_ptr->in_height; height_cnt++)
        {
            src_addr_conv5 = cur_frame_input_addr_1 + height_cnt * (src_data_size + src_dqt_size);
            src_addr_norml7 = cur_frame_input_addr_2 + height_cnt * (src_data_size + src_dqt_size);

            int16_t *data_src_conv3 = (int16_t *)src_addr_conv5;
            float *data_dqt_conv3 = (float *)(src_addr_conv5 + src_data_size);

            int16_t *data_src_norml7 = (int16_t *)src_addr_norml7;
            float *data_dqt_norml7 = (float *)(src_addr_norml7 + src_data_size);
            for (int i = 0; i < ln_ptr->in_dim; i += 4)
            {
                quant_addr_sram[i] = data_src_conv3[i] * data_dqt_conv3[0] + data_src_norml7[i] * data_dqt_norml7[0]; //float累加放到量化buf
                // quant_addr_sram_2[i] = quant_addr_sram[i] + data_src_conv3[i] * data_dqt_conv3[0];
                quant_addr_sram[i + 1] = data_src_conv3[i + 1] * data_dqt_conv3[0] + data_src_norml7[i + 1] * data_dqt_norml7[0];
                // quant_addr_sram_2[i + 1] = quant_addr_sram[i + 1] + data_src_conv3[i + 1] * data_dqt_conv3[0];
                quant_addr_sram[i + 2] = data_src_conv3[i + 2] * data_dqt_conv3[0] + data_src_norml7[i + 2] * data_dqt_norml7[0];
                // quant_addr_sram_2[i + 2] = quant_addr_sram[i + 2] + data_src_conv3[i + 2] * data_dqt_conv3[0];
                quant_addr_sram[i + 3] = data_src_conv3[i + 3] * data_dqt_conv3[0] + data_src_norml7[i + 3] * data_dqt_norml7[0];
                // quant_addr_sram_2[i + 3] = quant_addr_sram[i + 3] + data_src_conv3[i + 3] * data_dqt_conv3[0];
            }
            //作为sigru层的输入
            dst_addr2 = cur_frame_output_addr_2 + height_cnt * (dst_data_size + dst_dqt_size);
            relu_quant((uint32_t)quant_addr_sram, dst_addr2, ln_ptr->in_dim, &fix_dqt, CI_NPU_BATCH_OUT_16BIT);

            // relu_quant((uint32_t)quant_addr_sram_2, f_data_tcm_2, ln_ptr->in_dim, NULL, CI_NPU_BATCH_OUT_16BIT);
            // dst_addr1 = cur_frame_output_addr_1 + height_cnt * (dst_data_size + dst_dqt_size);
            // memcpy((void *)dst_addr1, (void *)f_data_tcm_2, (dst_data_size + dst_dqt_size));
        }
    }
        //将layernormal1的数据拷贝到rstl_2_sram_addr，用于转置卷积层输入的残差相加
    memcpy(dpcrn_mem->rstl_2_sram_addr,dpcrn_mem->rstl_2_tcm_addr,dpcrn_mem->rstl_2_tcm_size);
}

void dpcrn_add_layernorml1_with_layernorml2(DpcrnLayerNormalCalcParamTypedef *ln_ptr0,
                                           DpcrnLayerNormalCalcParamTypedef *ln_ptr)
{
    DpcrnMemParamTypedef *dpcrn_mem = get_dpcrn_mem_param();
    int add_frame_number = dpcrn_mem->max_para_fram;

    //数据源都是16bit+dqt的数据
    uint32_t src_addr_norml1 = dpcrn_mem->rstl_2_sram_addr;
    uint32_t src_addr_norml2 = ln_ptr->addr_cur_outdata_ptr;
    uint32_t src_data_size = ln_ptr->in_dim * ln_ptr->out_data_bitwidth;
    uint32_t src_dqt_size = ln_ptr->out_data_bitwidth * sizeof(float);
    uint32_t input_one_frame_size = ln_ptr->in_height * (src_data_size + src_dqt_size);
    uint32_t output_one_frame_size = input_one_frame_size;

    //累加后输出的也是16bit+dqt的数据
    uint32_t dst_addr1 = dpcrn_mem->rstl_2_sram_addr;
    uint32_t dst_addr2 = dpcrn_mem->rstl_2_tcm_addr;
    uint32_t dst_data_size = src_data_size;
    uint32_t dst_dqt_size = src_dqt_size;
    float fix_dqt[2] = {0.0f, 0.0f};

    //反量化回浮点再累加
    uint32_t f_data_size = ln_ptr->in_dim * sizeof(float);
    float *f_data_tcm_1 = (float *)dpcrn_mem->in_vect_tcm_addr;
    float *f_data_tcm_2 = (float *)dpcrn_mem->out_vect_tcm_addr;

    //量化回16bit
    float *quant_addr_sram = (float *)dpcrn_mem->quant_sram_addr;
    // float *quant_addr_sram_2 = (float *)dpcrn_mem->quant_sram_addr + ln_ptr->in_dim;

    for (int add_frame_cnt = 0; add_frame_cnt < add_frame_number; add_frame_cnt++)
    {
        uint32_t cur_frame_input_addr_1 = src_addr_norml1 + add_frame_cnt * input_one_frame_size;
        uint32_t cur_frame_input_addr_2 = src_addr_norml2 + add_frame_cnt * input_one_frame_size;

        uint32_t cur_frame_output_addr_1 = dpcrn_mem->rstl_2_sram_addr + add_frame_cnt * output_one_frame_size;
        // uint32_t cur_frame_output_addr_2 = dpcrn_mem->rstl_2_tcm_addr + add_frame_cnt * output_one_frame_size;

        //从定点还原为浮点
        for (int height_cnt = 0; height_cnt < ln_ptr->in_height; height_cnt++)
        {
            src_addr_norml1 = cur_frame_input_addr_1 + height_cnt * (src_data_size + src_dqt_size);
            src_addr_norml2 = cur_frame_input_addr_2 + height_cnt * (src_data_size + src_dqt_size);

            int16_t *data_src_conv3 = (int16_t *)src_addr_norml1;
            float *data_dqt_conv3 = (float *)(src_addr_norml1 + src_data_size);

            int16_t *data_src_norml7 = (int16_t *)src_addr_norml2;
            float *data_dqt_norml7 = (float *)(src_addr_norml2 + src_data_size);
            for (int i = 0; i < ln_ptr->in_dim; i += 4)
            {
                quant_addr_sram[i] = data_src_conv3[i] * data_dqt_conv3[0] + data_src_norml7[i] * data_dqt_norml7[0]; //float累加放到量化buf
                quant_addr_sram[i + 1] = data_src_conv3[i + 1] * data_dqt_conv3[0] + data_src_norml7[i + 1] * data_dqt_norml7[0];
                quant_addr_sram[i + 2] = data_src_conv3[i + 2] * data_dqt_conv3[0] + data_src_norml7[i + 2] * data_dqt_norml7[0];
                quant_addr_sram[i + 3] = data_src_conv3[i + 3] * data_dqt_conv3[0] + data_src_norml7[i + 3] * data_dqt_norml7[0];
            }
            //作为转置卷积层的输入
            // dst_addr2 = cur_frame_output_addr_2 + height_cnt * (dst_data_size + dst_dqt_size);
            // relu_quant((uint32_t)quant_addr_sram, dst_addr2, ln_ptr->in_dim, &fix_dqt, CI_NPU_BATCH_OUT_16BIT);

            //作为转置卷积层的输入
            relu_quant((uint32_t)quant_addr_sram, f_data_tcm_2, ln_ptr->in_dim, fix_dqt, CI_NPU_BATCH_OUT_16BIT);
            dst_addr1 = cur_frame_output_addr_1 + height_cnt * (dst_data_size + dst_dqt_size);
            memcpy((void *)dst_addr1, (void *)f_data_tcm_2, (dst_data_size + dst_dqt_size));
        }
    }
}

void dpcrn_add_layernorml10_with_convlayer5(DpcrnCnnCalcParamTypedef *conv_layer,
                                            DpcrnLayerNormalCalcParamTypedef *ln_ptr)
{
    DpcrnMemParamTypedef *dpcrn_mem = get_dpcrn_mem_param();

    //数据源都是16bit+dqt的数据
    uint32_t src_addr_1 = conv_layer->addr_cur_outdata_ptr;
    uint32_t src_addr_2 = ln_ptr->addr_cur_outdata_ptr;
    uint32_t src_data_size = ln_ptr->in_dim * ln_ptr->out_data_bitwidth;
    uint32_t src_dqt_size = ln_ptr->out_data_bitwidth * sizeof(float);

    //累加后输出的也是16bit+dqt的数据
    uint32_t dst_addr = dpcrn_mem->rstl_2_tcm_addr;
    uint32_t dst_data_size = src_data_size;
    uint32_t dst_dqt_size = src_dqt_size;
    float fix_dqt[2] = {0.0f, 0.0f};

    //反量化回浮点再累加
    uint32_t f_data_size = ln_ptr->in_dim * sizeof(float);
    float *f_data_1 = (float *)dpcrn_mem->in_vect_tcm_addr;
    float *f_data_2 = (float *)dpcrn_mem->out_vect_tcm_addr;
    // volatile float f_data_1 = 0.0f;
    // volatile float f_data_2 = 0.0f;

    //量化回16bit
    float *quant_addr_sram = (float *)dpcrn_mem->quant_sram_addr;

    //conv_layer5的输出从定点还原为浮点
    for (int height_cnt = 0; height_cnt < ln_ptr->in_height; height_cnt++)
    {
        src_addr_1 = conv_layer->addr_cur_outdata_ptr + height_cnt * (src_data_size + src_dqt_size);
        src_addr_2 = ln_ptr->addr_cur_outdata_ptr + height_cnt * (src_data_size + src_dqt_size);

        int16_t *data_src_1 = (int16_t *)src_addr_1;
        float *data_dqt_1 = (float *)(src_addr_1 + src_data_size);

        int16_t *data_src_2 = (int16_t *)src_addr_2;
        float *data_dqt_2 = (float *)(src_addr_2 + src_data_size);

        for (int i = 0; i < ln_ptr->in_dim; i += 4)
        {
            quant_addr_sram[i] = data_src_1[i] * data_dqt_1[0] + data_src_2[i] * data_dqt_2[0]; //float累加放到量化buf
            quant_addr_sram[i + 1] = data_src_1[i + 1] * data_dqt_1[0] + data_src_2[i + 1] * data_dqt_2[0];
            quant_addr_sram[i + 2] = data_src_1[i + 2] * data_dqt_1[0] + data_src_2[i + 2] * data_dqt_2[0];
            quant_addr_sram[i + 3] = data_src_1[i + 3] * data_dqt_1[0] + data_src_2[i + 3] * data_dqt_2[0];
        }

        dst_addr = dpcrn_mem->rstl_2_tcm_addr + height_cnt * (dst_data_size + dst_dqt_size);
        relu_quant((uint32_t)quant_addr_sram, dst_addr, ln_ptr->in_dim, &fix_dqt, CI_NPU_BATCH_OUT_16BIT);
    }
}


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
#pragma GCC optimize("O2") //sigru_process 使用O3优化会影响降噪效果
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
                   uint32_t out_vector_addr)
{
    uint8_t in_data_bytewidth = sigru_ptr->in_data_bitwidth; //8bit为1个byte，16bit为2个byte
    uint8_t input_data_size = input_dim * in_data_bytewidth;
    uint8_t h_state_data_size = h_state_dim * in_data_bytewidth;
    uint8_t dqt_size = sizeof(float) * in_data_bytewidth;
    float *h_state_dqt = (float *)(h_state_addr + h_state_data_size);
    //组织数据
    //if(sigru_ptr->in_dqt_mode) //分段量化
    {
        //sigru时Input带一个dqt，h_state也带一个dqt
        memcpy((void *)(in_vect_tcm), (void *)input_addr, input_data_size + dqt_size);
        load_fe_from_sram_to_tcm(h_state_addr, (in_vect_tcm + input_data_size + dqt_size), h_state_data_size + dqt_size);
    }

    //更新门所有结果+重置门前面一半的结果
    uint32_t addr_wtcm = sigru_ptr->dpcrn_load_model_param.dnn_layer_weight_offset;
    npu_csr_write(NPU_REG_RD_WBUF_IDX, w_buffer_list[0]); //第一个模型buffer
    uint16_t in_seg_dim = input_dim;
    uint16_t out_dim = z_out_dim + r_out_dim / 2;
    uint32_t vector_out_addr_t = out_vector_addr;

    dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                 in_vect_tcm,
                                 vector_out_addr_t,
                                 sigru_ptr->in_vector_wsize,
                                 out_dim,
                                 in_seg_dim);

    //重置门后面一半的结果
    npu_csr_write(NPU_REG_RD_WBUF_IDX, w_buffer_list[1]);  //第二个模型buffer
    out_dim = r_out_dim / 2;
    vector_out_addr_t = out_vector_addr + (z_out_dim + r_out_dim / 2) * sizeof(float);

    dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                 in_vect_tcm,
                                 vector_out_addr_t,
                                 sigru_ptr->in_vector_wsize,
                                 out_dim,
                                 in_seg_dim);


    //更新门+重置门计算结果进行sigmod
    float *data_wrap = (float *)out_vector_addr;
    float *sum_z = data_wrap;
    float *sum_r = data_wrap + z_out_dim;
    int16_t *h_state_ptr = (int16_t *)h_state_addr;
    float *h_state_sram_ptr = (float *)in_vect_sram;
    float *h_state_f_ptr = (float *)(in_vect_sram + h_out_dim * sizeof(float));

    for (int m = 0; m < z_out_dim; m += 4)
    {
        h_state_f_ptr[m] = h_state_ptr[m] * h_state_dqt[0];         //将定点hstate还原为float
        h_state_f_ptr[m + 1] = h_state_ptr[m + 1] * h_state_dqt[0]; //将定点hstate还原为float
        h_state_f_ptr[m + 2] = h_state_ptr[m + 2] * h_state_dqt[0]; //将定点hstate还原为float
        h_state_f_ptr[m + 3] = h_state_ptr[m + 3] * h_state_dqt[0]; //将定点hstate还原为float
        sum_z[m] = ci_sigmoid(sum_z[m]);
        sum_z[m + 1] = ci_sigmoid(sum_z[m + 1]);
        sum_z[m + 2] = ci_sigmoid(sum_z[m + 2]);
        sum_z[m + 3] = ci_sigmoid(sum_z[m + 3]);
        h_state_sram_ptr[m] = h_state_f_ptr[m] * ci_sigmoid(sum_r[m]);
        h_state_sram_ptr[m + 1] = h_state_f_ptr[m + 1] * ci_sigmoid(sum_r[m + 1]);
        h_state_sram_ptr[m + 2] = h_state_f_ptr[m + 2] * ci_sigmoid(sum_r[m + 2]);
        h_state_sram_ptr[m + 3] = h_state_f_ptr[m + 3] * ci_sigmoid(sum_r[m + 3]);
    }

    //隐藏门计算
    vector_out_addr_t = out_vector_addr + z_out_dim * sizeof(float); //输出偏移到更新门之后的位置 覆盖重置门
    out_dim = h_out_dim;

    //权重偏移到隐藏门
    int32_t wtcm_offset = ((input_dim + h_state_dim) * sigru_ptr->dpcrn_load_model_param.w_bitwidth + sizeof(float) * 3) * (r_out_dim / 2);
    addr_wtcm += wtcm_offset; 

    //sigru时Input带一个dqt，h_state也带一个dqt
    float x_dqt_t[2] = {0.0f, 0.0f};
    relu_quant(in_vect_sram, in_vect_tcm + input_data_size + dqt_size, h_state_dim, x_dqt_t, CI_NPU_BATCH_OUT_16BIT);
    if (x_dqt_t[0] == 0.0f)
    {
        //如果量化出来的dqt为0，代表数据全是0，直接拷贝
        //memcpy((void*)(in_vect_tcm+input_data_size+dqt_size),(void*)h_state_addr,h_state_data_size+dqt_size);
        load_fe_from_sram_to_tcm(h_state_addr, (in_vect_tcm + input_data_size + dqt_size), h_state_data_size + dqt_size);
    }

    dpcrn_npu_mac_w_8bit_x_16bit(addr_wtcm,
                                 in_vect_tcm,
                                 vector_out_addr_t,
                                 sigru_ptr->in_vector_wsize,
                                 out_dim,
                                 in_seg_dim);

    //sigru的hstate为定点，要还原为浮点
    float *h_state_ptr_s = (float *)in_vect_sram;
    float *data_wrap_z = (float *)out_vector_addr;
    float *data_wrap_h = (float *)(out_vector_addr + z_out_dim * sizeof(float)); //指到隐藏门的输出
    float *output_addr = (float *)out_vector_addr;
    float tmpf[4] = {0};

    for (int m = 0; m < h_out_dim; m += 4)
    {
        tmpf[0] = data_wrap_z[m] * h_state_f_ptr[m] + (1 - data_wrap_z[m]) * tansig_approx(data_wrap_h[m]);
        tmpf[1] = data_wrap_z[m + 1] * h_state_f_ptr[m + 1] + (1 - data_wrap_z[m + 1]) * tansig_approx(data_wrap_h[m + 1]);
        tmpf[2] = data_wrap_z[m + 2] * h_state_f_ptr[m + 2] + (1 - data_wrap_z[m + 2]) * tansig_approx(data_wrap_h[m + 2]);
        tmpf[3] = data_wrap_z[m + 3] * h_state_f_ptr[m + 3] + (1 - data_wrap_z[m + 3]) * tansig_approx(data_wrap_h[m + 3]);
        h_state_ptr_s[m] = one_float_saturate(tmpf[0], MIN_VAL, MAX_VAL);
        h_state_ptr_s[m + 1] = one_float_saturate(tmpf[1], MIN_VAL, MAX_VAL);
        h_state_ptr_s[m + 2] = one_float_saturate(tmpf[2], MIN_VAL, MAX_VAL);
        h_state_ptr_s[m + 3] = one_float_saturate(tmpf[3], MIN_VAL, MAX_VAL);
        
        output_addr[m] = h_state_ptr_s[m];
        output_addr[m + 1] = h_state_ptr_s[m + 1];
        output_addr[m + 2] = h_state_ptr_s[m + 2];
        output_addr[m + 3] = h_state_ptr_s[m + 3];
    }

    relu_quant(in_vect_sram, vector_out_addr_t, h_out_dim, tmpf, CI_NPU_BATCH_OUT_16BIT); //量化
    npu_store(h_state_addr, (uint16_t)vector_out_addr_t, h_state_data_size + dqt_size);
}

/**
 * @brief CNN回调处理
 * 
 * @param dnn_task_type dnn任务类型
 * @return  false:失败  true:成功
 */
bool ci_nn_denoise_deal(void *handle, float *fft_in, float *fft_out, float noise_log_energy)
{
   
    vTaskSuspendAll();
    Dpcrn80kModelTyedef *ptr = get_dpcrn80k_module_param();
    DpcrnMemParamTypedef *dpcrn_mem_param = get_dpcrn_mem_param();
    static float soomth_beta = 0.0f;
    float beta = 0.0f;

    if(ptr->nn_denosie_param.denoise_beta_adaptive_mode)
    {
        if(noise_log_energy > ptr->nn_denosie_param.denoise_energy_highest_thr)
        {
            beta = ptr->nn_denosie_param.denoise_lowest_ratio;
        }
        else if(noise_log_energy <= ptr->nn_denosie_param.denoise_energy_highest_thr && noise_log_energy > ptr->nn_denosie_param.denoise_energy_sec_highest_thr)
        {
            beta = ptr->nn_denosie_param.denoise_lowest_ratio;
        }
        else if(noise_log_energy <= ptr->nn_denosie_param.denoise_energy_sec_highest_thr && noise_log_energy > ptr->nn_denosie_param.denoise_energy_sec_lowest_thr)
        {
            beta = ptr->nn_denosie_param.denoise_sec_lowest_ratio;
        }
        else if( noise_log_energy <= ptr->nn_denosie_param.denoise_energy_sec_lowest_thr && noise_log_energy > ptr->nn_denosie_param.denoise_energy_lowest_thr)
        {
            beta = ptr->nn_denosie_param.denoise_sec_highest_ratio;
        }
        else if( noise_log_energy <= ptr->nn_denosie_param.denoise_energy_lowest_thr && noise_log_energy >= ptr->nn_denosie_param.denoise_beta_enable_thr)
        {
            beta = ptr->nn_denosie_param.denoise_highest_ratio;
        }
        else
        {
            beta = 1.0f;
        }
    }
    // mprintf("noise_log_energy =%d\r\n",(int32_t)noise_log_energy);
    // mprintf("beta =%d\r\n",(int32_t)(beta*100.0f));
    soomth_beta = 0.9 * soomth_beta + 0.1 * beta;
    // mprintf("soomth_beta =%d\r\n",(int32_t)(soomth_beta*100.0f));
    //bigru和sigru的mac运算，只有bias，没有relu，配置一次，为了省时间
    // dpcrn_npu_init_for_mac(true, false, CI_NPU_OP_SIGNED, CI_NPU_OP_SIGNED, CI_NPU_BATCH_OUT_16BIT);

    
#if TIME_CONT_EN || TIME_ALL_CONT_EN
    static uint8_t timer_init_flag = 1;
    if (timer_init_flag)
    {
        init_timer0();
        timer_init_flag = 0;
    }

    timer0_start_count();
#endif

#if DENUG_DPCRN_CNN
    cnn_layer_0_process(&ptr->conv_layer[0]);
#endif
#if FIX_FFT_DPCRN
    //使用固定一帧输入FFT数据
    for (int i = 0; i < 514; i++)
    {
        fft_in[i] = ci_nn_denoise_frame1[i];
    }
#else
    for (int i = 0; i < FREQ_SIZE; i++)
    {
        fft_in[2 * i] *= DIV_SCALE;
        fft_in[2 * i + 1] *= DIV_SCALE;
    }
#endif
#if TIME_CONT_EN
    timer0_end_count("1 fft");
#endif

//layer norm 计算
#if TIME_CONT_EN
    timer0_start_count();
#endif
#if DENUG_DPCRN_CNN
    input_norm_bn(&ptr->batch_norm_1,fft_in,dpcrn_mem_param->rstl_1_tcm_addr);
#endif
#if TIME_CONT_EN
    timer0_end_count("2 lay");
#endif
#if DENUG_DPCRN_CNN

    //cnn其他层
    for (int i = 0; i < 5; i++)
    {
#if TIME_CONT_EN
        timer0_start_count();
#endif
        if (i == 0)
        {
            if (!cnn_layer1_process(&ptr->conv_layer[i],i))
            {
                return false;
            }
        }
        else if (!cnn_layer_process(&ptr->conv_layer[i],i))
        {
            return false;
        }
#if TIME_CONT_EN
        timer0_end_count("3 cnn");
#endif
    }

    //set_w_buf_state(CI_NPU_W_BUFFER_INDEX_A, W_BUF_STATE_IDLE);
#endif
    

    //bigru和sigru的mac运算，只有bias，没有relu，配置一次，为了省时间
    // dpcrn_npu_init_for_mac(true,false,CI_NPU_OP_SIGNED,CI_NPU_OP_SIGNED);
    // load_bigru_model();
    DpcrnCnnCalcParamTypedef* conv_layer5 = (DpcrnCnnCalcParamTypedef*)&ptr->conv_layer[4];
    // DpcrnGruCalcParamTypedef* gru_ptr = (DpcrnGruCalcParamTypedef*)&ptr->bigru; 

#if DENUG_DPCRN_GRU_NN
    //bigru计算，并搬运sigru的模型
    DpcrnGruCalcParamTypedef *bigru_ptr = (DpcrnGruCalcParamTypedef *)&ptr->bigru;
    DpcrnLoadModelParamTypedef *load_dense1_model_ptr = (DpcrnLoadModelParamTypedef *)&ptr->dense_1.dpcrn_load_model_param;
    DpcrnLoadModelParamTypedef *load_sigru_model_ptr = (DpcrnLoadModelParamTypedef *)&ptr->sigru.dpcrn_load_model_param;
#if TIME_CONT_EN
    timer0_start_count();
#endif
    dpcrn_bigru(bigru_ptr, load_dense1_model_ptr);
#if TIME_CONT_EN
    timer0_end_count("4 big");
#endif
    //set_w_buf_state(CI_NPU_W_BUFFER_INDEX_B, W_BUF_STATE_IDLE);
#endif

#if DENUG_GRU_DENSE_NN
    //bigru_dense层计算
    DpcrnDenseCalcParamTypedef *dense1_ptr = (DpcrnDenseCalcParamTypedef *)&ptr->dense_1;
#if TIME_CONT_EN
    timer0_start_count();
#endif
    dpcrn_dense(dense1_ptr, load_sigru_model_ptr);
#if TIME_CONT_EN
    timer0_end_count("5 den");
#endif
#endif

#if DENUG_GRU_NORMAL_NN
    //bigru_layernormal层计算
    DpcrnLayerNormalCalcParamTypedef *ln7_ptr = (DpcrnLayerNormalCalcParamTypedef *)&ptr->layer_norm_1;
#if LAYER_NORMAL_STATE
#if TIME_CONT_EN
    timer0_start_count();
#endif
    gru_layernormal_v2(ln7_ptr);
#if TIME_CONT_EN
    timer0_end_count("6 lay");
#endif
#else
    gru_layernormal(ln7_ptr);
#endif
#endif


#if DENUG_GRU_ADD_NN
#if TIME_CONT_EN
    timer0_start_count();
#endif
    dpcrn_add_layernorml1_with_convlayer5(conv_layer5, ln7_ptr);
#if TIME_CONT_EN
    timer0_end_count("7 add");
#endif
#endif

    // memset(dpcrn_mem_param->sigru_hstate_addr,0x0,dpcrn_mem_param->sigru_hstate_size);

#if DENUG_DPCRN_GRU_NN
    //sigru计算，并搬运sigru_dense的模型
    DpcrnGruCalcParamTypedef *sigru_ptr = (DpcrnGruCalcParamTypedef *)&ptr->sigru;
    DpcrnLoadModelParamTypedef *load_dense2_model_ptr = (DpcrnLoadModelParamTypedef *)&ptr->dense_2.dpcrn_load_model_param;
#if TIME_CONT_EN
    timer0_start_count();
#endif
    dpcrn_sigru(sigru_ptr, load_dense2_model_ptr);
#if TIME_CONT_EN
    timer0_end_count("8 sig");
#endif
    //set_w_buf_state(CI_NPU_W_BUFFER_INDEX_A, W_BUF_STATE_IDLE);
#endif

#if DENUG_GRU_DENSE_NN
    //sigru_dense计算，并搬运deconv的模型
    DpcrnDenseCalcParamTypedef *dense2_ptr = (DpcrnDenseCalcParamTypedef *)&ptr->dense_2;
    DpcrnLoadModelParamTypedef *load_deconv_model_ptr = (DpcrnLoadModelParamTypedef *)&ptr->deconv_layer[0].dpcrn_load_model_param;
#if TIME_CONT_EN
    timer0_start_count();
#endif
    // dpcrn_dense(dense2_ptr, NULL);
    dpcrn_dense(dense2_ptr, load_deconv_model_ptr);
#if TIME_CONT_EN
    timer0_end_count("9 den");
#endif
#endif

#if DENUG_GRU_NORMAL_NN
    DpcrnLayerNormalCalcParamTypedef *ln10_ptr = (DpcrnLayerNormalCalcParamTypedef *)&ptr->layer_norm_2;
#if LAYER_NORMAL_STATE
#if TIME_CONT_EN
    timer0_start_count();
#endif
    gru_layernormal_v2(ln10_ptr);

    dpcrn_add_layernorml1_with_layernorml2(ln7_ptr, ln10_ptr);
#if TIME_CONT_EN
    timer0_end_count("10 lay");
#endif
#else
    gru_layernormal(ln10_ptr);
#endif
#endif

#if DENUG_DPCRN_DECNN
    DnnModuleParamTypedef *dnn_module_param_ptr = get_dnn_module_param();
    set_w_buf_state(dnn_module_param_ptr->cur_use_w_tcm_index, W_BUF_STATE_IDLE);
    //bin文件部署出错，暂时使用赋值调试
    DpcrnDcnnCalcParamTypedef *decnn3_ptr = (DpcrnDcnnCalcParamTypedef *)&ptr->deconv_layer[2];
    // decnn3_ptr->out_height = 64;

    int dcnn_layer_cnt;
    for (dcnn_layer_cnt = 0;dcnn_layer_cnt < 3; dcnn_layer_cnt++)
    {
        decnn_layer_process(ptr, dcnn_layer_cnt);
    }
    for (dcnn_layer_cnt = 3; dcnn_layer_cnt < 6; dcnn_layer_cnt++)
    {
        decnn_layer_process_v2(ptr, dcnn_layer_cnt);
    }

    dcnn6_bn_process(&ptr->batch_norm_2, &ptr->deconv_layer[dcnn_layer_cnt-1]);
    
    float * demask1 = (float *)ptr->deconv_layer[dcnn_layer_cnt-2].addr_cur_outdata_ptr;//转置卷积第5层输出
    float * demask2 = (float *)ptr->deconv_layer[dcnn_layer_cnt-1].addr_cur_outdata_ptr;//转置卷积第6层输出

    Softplus(demask2);
       
    float phase_square;
    float phase_sin;
    float phase_cos;
    float enh_mag_real;
    float enh_mag_imag;
    float enh_real;
    float enh_imag;     
     for (int i = 0; i < FREQ_SIZE; i++)
    {
        phase_square = demask1[2 * i] * demask1[2 * i] + demask1[2 * i + 1] * demask1[2 * i + 1] + 1e-9;
        phase_square = ci_sqrt_f32(phase_square);

        phase_sin = demask1[2 * i + 1] / phase_square;
        phase_cos = demask1[2 * i] / phase_square;

        if(ptr->nn_denosie_param.denoise_beta_adaptive_mode)
        {
            enh_mag_real = fft_in[2 * i] * (1.0f - soomth_beta + soomth_beta * demask2[i]);
            enh_mag_imag = fft_in[2 * i + 1] * (1.0f - soomth_beta + soomth_beta * demask2[i]);
        }
        else
        {
            enh_mag_real = fft_in[2 * i] * (1.0f - ptr->nn_denosie_param.denoise_beta + ptr->nn_denosie_param.denoise_beta * demask2[i]);
            enh_mag_imag = fft_in[2 * i + 1] * (1.0f - ptr->nn_denosie_param.denoise_beta + ptr->nn_denosie_param.denoise_beta * demask2[i]);
        }

        enh_real = enh_mag_real * phase_cos - enh_mag_imag * phase_sin;
        enh_imag = enh_mag_real * phase_sin + enh_mag_imag * phase_cos;

        fft_out[2 * i] = enh_real * 32767.0f;
        fft_out[2 * i + 1] = enh_imag * 32767.0f;
    }
    // mprintf("===fftout end \r\n");
#endif

#if TIME_ALL_CONT_EN
    timer0_end_count_only_print_time_us();
#endif 
    xTaskResumeAll();
    return true;
}