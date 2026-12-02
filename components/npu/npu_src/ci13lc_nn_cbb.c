/**
 * @file ci13lc_nn_cbb.c
 * @author xushuai (shuai.xu@chipintelli.com)
 * @brief 3代SDK基础代数指令具体实现
 * @version 0.1
 * @date 2026-01-07
 * 
 * @copyright Copyright (c) 2026
 * 
 */

#include "ci13lc_nn_cbb.h"

//获取所有nb指令下的返回值（浮点）
/**
 * @brief 获取cnn一次计算wrap的结果的最大值
 * 
 * @return float 
 */
float get_cnn_one_wrap_max(void)
{
    float ret;
    uint32_t reg_data = npu_csr_rd(NPU_REG_NB_INSTR_RSLT_VAL);
    ret = *(float*)&reg_data;
    return ret;
}

/**
 * @brief 输入地址是否为TCM地址，且为4字节对齐检查
 * 
 * @param addr 需要检查的地址
 * @return ci_nn_cbb_ret_t 检查结果
 *       - RET_OK 检查通过
 *       - RET_ADDR_ERR 地址检查未通过
 */
ci_nn_cbb_ret_t is_tcm_addr_word_align_check(uint32_t addr)
{
    if( (addr < NPU_TCM_ADDR) ||                    /* 小于NPU TCM边界 */
        (addr >= (NPU_TCM_ADDR+NPU_TCM_SIZE)) ||    /* 大于NPU TCM边界 */
        ((addr & 0x3) != 0) )                       /* 地址4字节对齐 */
    {
        return RET_ADDR_ERR;
    }

    return RET_OK;
}


/**
 * @brief 输入地址是否为flash地址，且为4字节对齐检查
 * 
 * @param addr 需要检查的地址
 * @return ci_nn_cbb_ret_t 检查结果
 *       - RET_OK 检查通过
 *       - RET_ADDR_ERR 地址检查未通过
 */
ci_nn_cbb_ret_t is_flash_addr_word_align_check(uint32_t addr)
{
    if( (addr < FLASH_SYS_BASE_ADDR) ||                     /* 小于flash边界 */
        (addr >= (FLASH_SYS_BASE_ADDR+FLASH_SYS_SIZE)) ||   /* 大于flash边界 */
        ((addr & 0x3) != 0) )                               /* 地址4字节对齐 */
    {
        return RET_ADDR_ERR;
    }

    return RET_OK;
}


/**
 * @brief 输入地址是否为sram地址，且为4字节对齐检查
 * 
 * @param addr 需要检查的地址
 * @return ci_nn_cbb_ret_t 检查结果
 *       - RET_OK 检查通过
 *       - RET_ADDR_ERR 地址检查未通过
 */
ci_nn_cbb_ret_t is_sram_addr_word_align_check(uint32_t addr)
{
    if( (addr >= NPU_TCM_ADDR) || /* 大于NPU TCM边界，因为NPU TCM开始前的才是sram */
        ((addr & 0x3) != 0) )     /* 地址4字节对齐 */
    {
        return RET_ADDR_ERR;
    }

    return RET_OK;
}


/**
 * @brief NPU初始化
 */
void npu_init(void)
{
    npu_clk_rst_init();
    npu_csr_init();
}


/**
 * @brief NPU的时钟与复位初始化
 */
void npu_clk_rst_init(void)
{
    scu_set_device_gate(HAL_NPU_BASE,ENABLE);
    scu_set_device_reset(HAL_NPU_BASE);
    scu_set_device_reset_release(HAL_NPU_BASE);
}

/**
 * @brief npu寄存器初始化
 */
void npu_csr_init(void)
{
    //开启NPU所有中断
    uint32_t reg_data = NPU_IRQ_ALL;
    reg_data &= ~(1 << NPU_IRQ_CNN_CAL_DONE);
    npu_csr_write(NPU_REG_INTEN,reg_data);
	eclic_irq_enable(NPU_IRQn);

    //按浮点输出结果
    npu_csr_write(NPU_REG_RSLT_FLOAT_EN,1);

    // load w时，时候使能offset功能
    // npu_csr_write(NPU_REG_W_TCM_DISABLE,1<<16);
    npu_csr_write(NPU_REG_W_TCM_DISABLE, 1<< 8 | 1<<16);
    
    //初始化CNN寄存器状态
    npu_csr_write(NPU_REG_CNN_STATUS,0x1000000); 
}


/**
 * @brief 写入值到NPU的CSR寄存器
 * 
 * @param addr CSR寄存器偏移地址，必须是@ref npu_csr_t 枚举类型
 * @param wdata 写入CSR寄存器值
 */
void npu_csr_write(uint8_t addr, uint32_t wdata)
{
    npu_csr_wr(addr, wdata);
}


/**
 * @brief 读取NPU的CSR寄存器值
 * 
 * @param addr CSR寄存器偏移地址，必须是@ref npu_csr_t 枚举类型
 * @return uint32_t CSR寄存器值
 */
uint32_t npu_csr_read(uint8_t addr)
{
    return npu_csr_rd(addr);
}


/**
 * @brief 向量每个元素取绝对值
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为向量Y(yi;i=0,1,...,n)：yi=|xi|.
 * 
 * @param vec_src_addr 向量源地址,地址范围满足系统访问空间即可，仅支持short类型数据
 * @param vec_dst_addr 结果存放地址,地址范围满足系统访问空间即可
 * @param vec_length 向量长度，满足1~65534即可
 */
void vec_abs_int16(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length)
{
    short *src_data = (short *)vec_src_addr;
    uint16_t *dst_data = (uint16_t *)vec_dst_addr;

    for(int i=0; i<vec_length; i++)
    {
        dst_data[i] = abs(src_data[i]);
    }
}


/**
 * @brief 复数取模
 * @details 输入为复数（real)+i*(img），输出为y：y=real^2+img^2.
 * 
 * @param real 复数的实部,为float类型
 * @param img 复数的虚部，为float类型
 * @return float 复数模值
 */
float cplx_mod(float real, float img)
{
    return sqrtf(real * real + img * img);
}


/**
 * @brief 获取向量中元素最大值
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为y：y=max(X).
 * 
 * @param vec_addr 向量地址，支持SRAM或TCM地址，类型为float，必须以word对齐
 * @param vec_length 向量长度（SRAM：1~16383 TCM：2~4095）
 * @return float 向量中元素最大值
 */
float vec_max(uint32_t vec_addr, uint16_t vec_length)
{
    bool block_en = false;
    float max_val;

    if(block_en)
    {
        max_val = npu_batch_max_block(vec_length, vec_addr);
    }
    else
    {
        max_val = npu_batch_max(vec_length, vec_addr);
    }

    return max_val;
}


/**
 * @brief 获取向量中元素绝对值的最大值
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为y：y=max(|X|).
 * 
 * @param vec_addr 向量地址，支持SRAM或TCM地址，类型为float，必须以word对齐
 * @param vec_length 向量长度（SRAM：1~16383 TCM：2~4095）
 
 * @return float 向量中元素绝对值最大值
 */
float vec_abs_max(uint32_t vec_addr, uint16_t vec_length)
{
    bool block_en = false;
    float abs_max_val;
    if(block_en)
    {
        abs_max_val = npu_batch_abs_max_block(vec_length, vec_addr);
    }
    else
    {
        abs_max_val = npu_batch_abs_max(vec_length, vec_addr);
    }
    return abs_max_val;
}


/**
 * @brief 获取向量中元素最小值
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为y：y=min(X).
 * 
 * @param vec_addr 向量地址，支持SRAM或TCM地址，类型为float，必须以word对齐
 * @param vec_length 向量长度，（SRAM：1~16383 TCM：2~4095）

 * @return float 向量中元素最小值
 */
float vec_min(uint32_t vec_addr, uint16_t vec_length)
{
    bool block_en = false;
    float min_val;
    if(block_en)
    {
        min_val = npu_batch_min_block(vec_length, vec_addr);
    }
    else
    {
        min_val = npu_batch_min(vec_length, vec_addr);
    }
    return min_val;
}


/**
 * @brief 获取向量中元素绝对值的最小值
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为y：y=min(|X|).
 * 
 * @param vec_addr 向量地址，支持SRAM或TCM地址，类型为float，必须以word对齐
 * @param vec_length 向量长度，（SRAM：1~16383 TCM：2~4095）

 * @return float 向量中元素绝对值最小值
 */
float vec_abs_min(uint32_t vec_addr, uint16_t vec_length)
{
    bool block_en = false;
    float abs_min_val;
    if(block_en)
    {
        abs_min_val = npu_batch_abs_min_block(vec_length, vec_addr);
    }
    else
    {
        abs_min_val = npu_batch_abs_min(vec_length, vec_addr);
    }
    return abs_min_val;
}


/**
 * @brief 向量对应元素加标量
 * @details 输入为向量X(xi;i=0,1,...,n)，输入标量为a,输出为向量Y(yi;i=0,1,...,n)：yi=xi+a.
 * 
 * @param vec_src_addr 向量地址，在TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr 运算结果存放地址,TCM中，类型为float，必须以word对齐
 * @param vec_length 向量长度,满足1~4095即可
 * @param scalar 标量值,为float类型

 * @return ci_nn_cbb_ret_t 执行结果返回，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t scalar_add_vec(uint32_t vec_src_addr,
                               uint32_t vec_dst_addr,
                               uint16_t vec_length,
                               float scalar)
{
    bool block_en = false;

    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
        return RET_ADDR_ERR;
    }
    
    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vadd_scalar_block((vec_length << 2),
                              0,
                              0,
                              (uint16_t)(vec_src_addr),
                              (uint16_t)(vec_dst_addr),
                              scalar);
    }
    else
    {
        npu_vadd_scalar((vec_length << 2),
                        0,
                        0,
                        (uint16_t)(vec_src_addr),
                        (uint16_t)(vec_dst_addr),
                        scalar);
    }

    return RET_OK;
}


/**
 * @brief 向量每个元素乘标量
 * @details 输入为向量X(xi;i=0,1,...,n)，输入标量为a,输出为向量Y(yi;i=0,1,...,n)：yi=xi*a.
 * 
 * @param vec_src_addr 向量源地址，处于TCM中，数据为float类型，必须以word对齐
 * @param vec_dst_addr 向量目的地址，处于TCM中，输出数据为float类型，必须以word对齐
 * @param vec_length 向量长度，有效范围为1~4095
 * @param scalar 标量值，数据为float类型

 * @return ci_nn_cbb_ret_t 执行结果返回，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t scalar_mul_vec(uint32_t vec_src_addr, 
                               uint32_t vec_dst_addr,
                               uint16_t vec_length, 
                               float scalar)
{
    bool block_en = false;

    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vmult_scalar_block(vec_length,
                               0,
                               0,
                               (uint16_t)vec_src_addr,
                               (uint16_t)vec_dst_addr,
                               scalar);
    }
    else
    {
        npu_vmult_scalar(vec_length,
                         0,
                         0,
                         (uint16_t)vec_src_addr,
                         (uint16_t)vec_dst_addr,
                         scalar);
    }

    return RET_OK;
}


/**
 * @brief 两个向量对应元素相加
 * @details 输入为向量A(ai;i=0,1,...,n)，向量B(bi;i=0,1,...,n),输出为向量Y(yi;i=0,1,...,n)：yi=ai+bi.
 * 
 * @param vec_a_addr 向量a地址,地址范围满足系统访问空间即可，类型为float
 * @param vec_b_addr 向量b地址,地址范围满足系统访问空间即可，类型为float
 * @param vec_dst_addr 运算结果存放地址,地址范围满足系统访问空间即可
 * @param vec_length 向量长度,满足1~65534即可
 */
void vec_add_vec(uint32_t vec_a_addr,
                 uint32_t vec_b_addr,
                 uint32_t vec_dst_addr,
                 uint16_t vec_length)
{
    float *a_data = (float *)vec_a_addr;
    float *b_data = (float *)vec_b_addr;
    float *dst_data = (float *)vec_dst_addr;

    for(int i=0; i<vec_length; i++)
    {
        dst_data[i] = a_data[i] + b_data[i];
    }
}


/**
 * @brief 标量进行exp操作
 * @details 输入为x，输出为y：y=e^x.
 * 
 * @param scalar 进行exp操作的标量值，为float类型
 * @return float exp计算结果
 */
float scalar_exp(float scalar)
{
    return npu_exp(scalar);
}


/**
 * @brief 对float类型向量每个元素进行exp操作
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为向量Y(yi;i=0,1,...,n)：yi=e^xi.
 * 
 * @param vec_src_addr 向量源地址，地址处于TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr exp操作后向量存放目的地址，地址处于TCM中,结果为float类型，必须以word对齐
 * @param vec_length 向量长度，满足1~4095即可

 * @return ci_nn_cbb_ret_t 执行结果返回，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t vec_exp(uint32_t vec_src_addr, 
                        uint32_t vec_dst_addr, 
                        uint16_t vec_length)
{
    bool block_en = false;

    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vexp_block(vec_length,
                       0, 
                       0,
                       (uint16_t)vec_src_addr,
                       (uint16_t)vec_dst_addr);
    }
    else 
    {
        npu_vexp(vec_length,
                 0, 
                 0,
                 (uint16_t)vec_src_addr,
                 (uint16_t)vec_dst_addr);
    }

    return RET_OK;
}


/**
 * @brief 向量求exp后,又进行求和
 * @details 若输入为向量X(xi;i=0,1,...,n),输出为y：
 *     1、将向量X进行exp；
 *     2、y的值为步骤1的所有元素进行求和；
 * @note 求和初值由NPU_REG_EXP_SUM_INIT_VAL配置，每次
 * 求和结果保存在这个寄存器中，下次使用这个值继续求和。因此一般再次使用这个指令时
 * 应该将NPU_REG_EXP_SUM_INIT_VAL寄存器值清0。
 * 
 * @param vec_src_addr 输入向量地址,TCM中的地址，类型为float,按word对齐
 * @param vec_dst_addr exp结果输出地址,TCM中的地址，类型为float,按word对齐
 * @param vec_length 向量长度，满足1~4095即可
 
 * @return float exp后求和结果值
 */
float vec_exp_sum(uint32_t vec_src_addr,
                  uint32_t vec_dst_addr,
                  uint16_t vec_length)
{
    bool block_en = false;
    float exp_sum = 0.0f;

    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
    }

    npu_csr_write(NPU_REG_EXP_SUM_INIT_VAL, 0x0);
    if(block_en)
    {
        exp_sum = npu_vexp_sum_block(vec_length,
                                     0,
                                     0,
                                     (uint16_t)vec_src_addr,
                                     (uint16_t)vec_dst_addr);
    }
    else
    {
        exp_sum = npu_vexp_sum(vec_length,
                               0,
                               0,
                               (uint16_t)vec_src_addr,
                               (uint16_t)vec_dst_addr);
    }

    return exp_sum;
}


/**
 * @brief 向量求和
 * @details 输入为向量X(xi;i=0,1,...,n),输出为y，y=（X向量求和）.
 * 
 * @param vec_addr 向量地址,TCM中的地址，类型为float,按word对齐
 * @param vec_length 向量长度，满足1~4095即可
 
 * @return float 向量求和结果值
 */
float vec_sum(uint32_t vec_addr, uint16_t vec_length)
{
    bool block_en = false;
    float sum = 0.0f;

    if(is_tcm_addr_word_align_check(vec_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_addr is invalid !\n");
    }

    if(block_en)
    {
        sum = npu_vsum_block(vec_length, (uint16_t)vec_addr);
    }
    else
    {
        sum = npu_vsum(vec_length, (uint16_t)vec_addr);
    }

    return sum;
}


/**
 * @brief 标量进行ln操作
 * @details 输入为x，输出为y：y=ln(x).
 * 
 * @param scalar 进行ln操作的标量值，为float类型
 * @return float ln计算结果
 */
float scalar_ln(float scalar)
{
    return npu_log(scalar);
}


/**
 * @brief 对float类型向量每个元素进行ln操作
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为向量Y(yi;i=0,1,...,n)：yi=ln（xi）.
 * 
 * @param vec_src_addr 向量源地址,地址处于TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr ln操作后向量存放目的地址,地址处于TCM中,结果为float类型，必须以word对齐
 * @param vec_length 向量长度，满足1~4095即可

 * @return ci_nn_cbb_ret_t 执行结果返回，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t vec_ln(uint32_t vec_src_addr, 
                       uint32_t vec_dst_addr, 
                       uint16_t vec_length)
{
    bool block_en = false;
    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vlog_block(vec_length,
                       0, 
                       0,
                       (uint16_t)vec_src_addr,
                       (uint16_t)vec_dst_addr);
    }
    else 
    {
        npu_vlog(vec_length,
                 0, 
                 0,
                 (uint16_t)vec_src_addr,
                 (uint16_t)vec_dst_addr);
    }

    return RET_OK;
}


/**
 * @brief 对float类型向量每个元素进行开方
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为向量Y(yi;i=0,1,...,n)：yi=sqrt（xi）.
 * 
 * @param vec_src_addr 向量源地址,地址范围满足系统访问空间即可，类型为float
 * @param vec_dst_addr 开方后向量存放目的地址,地址范围满足系统访问空间即可
 * @param vec_length 向量长度，满足1~65534即可
 */
void vec_sqrt(uint32_t vec_src_addr, uint32_t vec_dst_addr, uint16_t vec_length)
{
    float *src_data = (float *)vec_src_addr;
    float *dst_data = (float *)vec_dst_addr;

    for(int i=0; i<vec_length; i++)
    {
        dst_data[i] = sqrtf(src_data[i]);
    }
}


/**
 * @brief 对float类型向量每个元素进行平方
 * @details 输入为向量X(xi;i=0,1,...,n)，输出为向量Y(yi;i=0,1,...,n)：yi=xi^2.
 * 
 * @param vec_src_addr 向量源地址,地址处于TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr 平方后向量存放目的地址,地址处于TCM中,结果为float类型，必须以word对齐
 * @param vec_length 向量长度，满足1~4095即可

 * @return ci_nn_cbb_ret_t 执行结果返回，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t vec_squ(uint32_t vec_src_addr, 
                        uint32_t vec_dst_addr, 
                        uint16_t vec_length)
{
    bool block_en = false;

    if(is_tcm_addr_word_align_check(vec_src_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_src_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vsquare_block(vec_length,
                          0, 
                          (uint16_t)vec_src_addr,
                          (uint16_t)vec_dst_addr);
    }
    else 
    {
        npu_vsquare(vec_length,
                    0, 
                    (uint16_t)vec_src_addr,
                    (uint16_t)vec_dst_addr);
    }

    return RET_OK;
}


/**
 * @brief 将flash中的模型搬运到TCM的A/B buffer中
 * 
 * @param src_model_addr flash所在系统地址中的模型地址，按word对齐
 * @param dst_wt_offset_addr A/B buffer的内部偏移地址，范围为0~0x2FFF，按word对齐
 * @param buffer_num 选择A buffer还是B buffer，参考@ref ci_npu_w_buffer_index_t枚举值
 * @param data_size 模型数据的字节大小，满足1~8191即可
 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t load_model_from_flash_to_wt_buf(uint32_t src_model_addr, 
                                               uint16_t dst_wt_offset_addr, 
                                               ci_npu_w_buffer_index_t buffer_num, 
                                               uint16_t data_size)
{
    
    /* 检查flash中模型地址正确性 */
    if(is_flash_addr_word_align_check(src_model_addr) != RET_OK)
    {
        mprintf("==src_model_addr = %x\r\n", src_model_addr);
        NPU_BAI_ASSERT(0, "src_model_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* A/B buffer内部偏移地址检查 */
    if(dst_wt_offset_addr >= A_B_BUF_SIZE)
    {
        NPU_BAI_ASSERT(0, "dst_wt_offset_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查A/B buffer选择参数正确性，并使用A buffer还是B buffer执行搬运 */
    if(buffer_num == CI_NPU_W_BUFFER_INDEX_A)
    {
        npu_load_wt_to_A_offset(data_size, src_model_addr, dst_wt_offset_addr);
    }
    else if(buffer_num == CI_NPU_W_BUFFER_INDEX_B)
    {
        npu_load_wt_to_B_offset(data_size, src_model_addr, dst_wt_offset_addr);
    }
    else 
    {
        NPU_BAI_ASSERT(0, "dst_wt_offset_addr is invalid !\n");
        return RET_PARAM_ERR;
    }

    return RET_OK;
}


/**
 * @brief 将NPU TCM数据搬移到SRAM中
 * 
 * @param src_tcm_addr TCM中数据所在地址，按word对齐
 * @param dst_sram_addr 搬运到的SRAM所在系统地址，按word对齐
 * @param data_size 模型数据的字节大小，满足1~16383即可

 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t store_tcm_to_sram(uint32_t src_tcm_addr, 
                                  uint32_t dst_sram_addr, 
                                  uint16_t data_size)
{
    #if 0
    bool block_en = false;

    /* 检查sram地址正确性 */
    if(is_sram_addr_word_align_check(dst_sram_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "dst_sram_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查tcm地址正确性 */
    if(is_tcm_addr_word_align_check(src_tcm_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "src_tcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_store_block(dst_sram_addr, (uint16_t)src_tcm_addr, data_size);
    }
    else
    #endif
    {
        npu_store(dst_sram_addr, (uint16_t)src_tcm_addr, data_size);
    }
    
    return RET_OK;
}


/**
 * @brief wt buf中的权重数据搬移到sram中
 * 
 * @param dst_sram_addr 目标地址，sram中的地址
 * @param src_wt_offset_addr A/B buffer的内部偏移地址，范围为0~0x1FFF
 * @param buffer_num 选择A buffer还是B buffer，参考@ref ci_npu_w_buffer_index_t枚举值
 * @param data_size 模型数据的字节大小，满足1~8191即可
 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t store_wtbuf_to_sram(uint32_t dst_sram_addr, 
                                    uint16_t src_wt_offset_addr, 
                                    ci_npu_w_buffer_index_t buffer_num, 
                                    uint16_t data_size)
{
    /* 检查sram地址正确性 */
    if(is_sram_addr_word_align_check(dst_sram_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "dst_sram_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* A/B buffer内部偏移地址检查 */
    if(src_wt_offset_addr >= A_B_BUF_SIZE)
    {
        NPU_BAI_ASSERT(0, "src_wt_offset_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查A/B buffer选择参数正确性，并使用A buffer还是B buffer执行搬运 */
    uint32_t src_wt_addr = 0;
    if(buffer_num == CI_NPU_W_BUFFER_INDEX_A)
    {
        src_wt_addr = src_wt_offset_addr + WT_A_BUF_ADDR;
        memcpy((void *)dst_sram_addr, (void *)src_wt_addr, data_size);
    }
    else if(buffer_num == CI_NPU_W_BUFFER_INDEX_B)
    {
        src_wt_addr = src_wt_offset_addr + WT_B_BUF_ADDR;
        memcpy((void *)dst_sram_addr, (void *)src_wt_addr, data_size);
    }
    else 
    {
        NPU_BAI_ASSERT(0, "buffer_num is invalid !\n");
        return RET_PARAM_ERR;
    }

    return RET_OK;
}


/**
 * @brief 使用DMA方式，将flash中的数据搬运到SRAM
 * 
 * @param src_flash_addr flash所在系统地址，按word对齐
 * @param dst_sram_addr SRAM所在系统地址，按word对齐
 * @param data_size 数据的字节大小，满足1~65535即可
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t load_flash_to_sram(uint32_t src_flash_addr, uint32_t dst_sram_addr, uint16_t data_size)
{
    /* 涉及DMA与操作系统系统通信的配合使用，暂时未实现此功能 */
    return RET_OK;
}


/**
 * @brief 将sram中的模型搬运到TCM的A/B buffer中
 * 
 * @param src_model_addr 模型所在sram的系统地址，按word对齐
 * @param dst_wt_offset_addr A/B buffer的内部偏移地址，范围为0~0x2FFF，按word对齐
 * @param buffer_num 选择A buffer还是B buffer，参考@ref ci_npu_w_buffer_index_t枚举值
 * @param data_size 模型数据的字节大小，满足1~8191即可
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t load_model_from_sram_to_wt_buf(uint32_t src_model_addr, 
                                              uint16_t dst_wt_offset_addr, 
                                              ci_npu_w_buffer_index_t buffer_num,
                                              uint16_t data_size)
{
    /* 检查sram地址正确性 */
    if(is_sram_addr_word_align_check(src_model_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "src_model_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* A/B buffer内部偏移地址检查 */
    if(dst_wt_offset_addr >= A_B_BUF_SIZE)
    {
        NPU_BAI_ASSERT(0, "dst_wt_offset_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查A/B buffer选择参数正确性，并使用A buffer还是B buffer执行搬运 */
    if(buffer_num == CI_NPU_W_BUFFER_INDEX_A)
    {
        npu_load_wt_to_A_offset(data_size, src_model_addr, dst_wt_offset_addr);
    }
    else if(buffer_num == CI_NPU_W_BUFFER_INDEX_B)
    {
        npu_load_wt_to_B_offset(data_size, src_model_addr, dst_wt_offset_addr);
    }
    else 
    {
        NPU_BAI_ASSERT(0, "dst_wt_offset_addr is invalid !\n");
        return RET_PARAM_ERR;
    }

    return RET_OK;
}


/**
 * @brief int4模型解压缩为int8
 * @details 解压格式：将一个点的int4数据解压至int8数据，其中的dqt和bais保持不变
 *     当lut=0时，如下解压：
 * 输入数据格式X为int4(n个数),dqt/bais为float:    X1.........X2..................Xn........dqt1..bais1
 * 输出数据格式Y为int8（2n个数）,dqt/bais为float: {Y11.Y12}..{Y21.Y22}...........{Yn1.Yn2}..dqt1..bais1
 *     当lut=1时，lut表存放16个int8，如lut[16]={D0,D1,...,D15},解压如下：
 * 输入数据必须为无符号X（无符号int4），输出为Y（int8），通过X为下表索引lut表数据，得到输出Y=lut[X]。
 * 
 * @param src_model_addr 模型所在系统地址，支持flash与sram，按word对齐
 * @param dst_wt_offset_addr A/B buffer的内部偏移地址，范围为0~0x2FFF，按word对齐
 * @param buffer_num 选择A buffer还是B buffer，参考@ref ci_npu_w_buffer_index_t枚举值
 * @param plen 每段数据的有效字节长度，即int4数据的个数除2，要求为4n，不包含dqt和bias
 * @param total_len 解压缩数据总字节长度，包含所有段数据、dqt、bias的长度，小于8k字节
 * @param lut_en 查找表使能（输入数据为无符号4bit时必须使能）
 * @param lut_addr 查找表地址,将后续16字节数据用于查表，仅在lut_en使能时，参数有效
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t decompress_4bit_model(uint32_t src_model_addr,
                                      uint16_t dst_wt_offset_addr, 
                                      ci_npu_w_buffer_index_t buffer_num, 
                                      uint16_t plen,
                                      uint16_t total_len,
                                      bool lut_en,
                                      uint32_t lut_addr)
{
    /* 检查模型地址正确性 */
    if((is_sram_addr_word_align_check(src_model_addr)  == RET_ADDR_ERR) && 
       (is_flash_addr_word_align_check(src_model_addr) == RET_ADDR_ERR) )
    {
        NPU_BAI_ASSERT(0, "src_model_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* A/B buffer内部偏移地址检查 */
    if(dst_wt_offset_addr >= A_B_BUF_SIZE)
    {
        NPU_BAI_ASSERT(0, "dst_wt_offset_addr is invalid !\n");
		CI_ASSERT(0,"");
        return RET_ADDR_ERR;
    }

    /* 检查A/B buffer选择参数正确性 */
    if((buffer_num != CI_NPU_W_BUFFER_INDEX_A) &&
       (buffer_num != CI_NPU_W_BUFFER_INDEX_B) )
    {
        NPU_BAI_ASSERT(0, "buffer_num is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* lut表加载到寄存器 */
	if(lut_en)
	{
        uint32_t* lut_word = (uint32_t*)lut_addr;
		npu_csr_write(NPU_REG_4BIT_LUT0,lut_word[0]);
		npu_csr_write(NPU_REG_4BIT_LUT1,lut_word[1]);
		npu_csr_write(NPU_REG_4BIT_LUT2,lut_word[2]);
		npu_csr_write(NPU_REG_4BIT_LUT3,lut_word[3]);
	}

    npu_csr_write(NPU_REG_LDM_4BIT_OFFSET_ADDR, (uint32_t)dst_wt_offset_addr);

    npu_is_ldm_4bit_lut(src_model_addr,
                        (uint8_t)(buffer_num),
                        total_len, 
                        plen, 
                        (uint8_t)(lut_en));

    return RET_OK;
}


/**
 * @brief 将SRAM的特征数据搬移到NPU TCM中,实现提取特征的搬移
 * 
 * @param src_fe_addr SRAM中特征数据所在系统地址，按word对齐
 * @param dst_tcm_addr 搬运到的NPU TCM所在系统地址，按word对齐
 * @param data_size 模型数据的字节大小，满足1~16383即可

 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t load_fe_from_sram_to_tcm(uint32_t src_fe_addr, 
                                         uint32_t dst_tcm_addr, 
                                         uint16_t data_size)
{
    #if 0
    bool block_en = false;

    /* 检查sram地址正确性 */
    if(is_sram_addr_word_align_check(src_fe_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "src_fe_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查tcm地址正确性 */
    if(is_tcm_addr_word_align_check(dst_tcm_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "dst_tcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_load_block((uint16_t)dst_tcm_addr, src_fe_addr, data_size);
    }
    else
    #endif
    {
        npu_load((uint16_t)dst_tcm_addr, src_fe_addr, data_size);
    }

    return RET_OK;
}


volatile bool load_wtbuf_done_flag = false; /**< 指示load wt指令中断中已经触发完成,需要在中断函数中将变量变为true */
/**
 * @brief 超时等待A/B buffer的load完成
 * @note wtbuf搬运最大空间16k字节时消耗6800个npu时钟周期，timeout内部for循环执行一次约27个npu时钟周期，中断理想下消耗约为100个npu时钟周期。
 *   此函数默认5倍最大搬运耗时即为超时，返回超时错误；每间隔135个npu时钟周期检查一次load_wtbuf_done_flag标记。因此可计算得到：
 *       内部循环次数=135/27=5;
 *       超时次数=(5*6800)/135=503;
 * 
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t wait_load_wtbuf_done(void)
{
    ci_nn_cbb_ret_t ret = RET_TIMEOUT_ERR;
    uint32_t timeout = 251;

    /* 未发生load wt中断，阻塞循环执行中断状态获取直到成功 */
    while(timeout--)
    {
        if(load_wtbuf_done_flag == true)
        {
            ret = RET_OK;
            load_wtbuf_done_flag = false;
            break;
        }
        else
        {
            for(int i=0; i<5; i++)
            {
            }
        }
    }

    return ret;
}


/**
 * @brief NPU内部的TCM数据搬移
 * 
 * @param src_tcm_addr 源数据所在NPU TCM的系统地址,按word对齐
 * @param dst_tcm_addr 搬运到的另一个NPU TCM所在的目的系统地址，按word对齐
 * @param data_size 模型数据的字节大小，满足1~16383即可
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t mov_tcm_to_tcm(uint32_t src_tcm_addr, uint32_t dst_tcm_addr, uint16_t data_size)
{
    #if 0
    /* 检查源数据tcm地址正确性 */
    if(is_tcm_addr_word_align_check(src_tcm_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "src_tcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 检查结果tcm地址正确性 */
    if(is_tcm_addr_word_align_check(dst_tcm_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "dst_tcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }
    #endif

    npu_tcm_mov((uint16_t)dst_tcm_addr, (uint16_t)src_tcm_addr, data_size);
    return RET_OK;
}


/**
 * @brief logsoftmax计算，数据均为float类型
 * @details 若向量输入为X(xi;i=0,1,2...n）、输出Y(yi;i=0,1,2...n)：
 *   1、求解元素每个元素e^xi
 *   2、对步骤1结果元素全部求和得到sum
 *   3、z=ln（sum）
 *   4、yi=xi-z
 * 
 * @param in_addr 参与计算输入数据地址,TCM中的地址，类型为float,按word对齐
 * @param out_addr 参与计算输出数据地址,TCM中的地址，类型为float,按word对齐
 * @param len 数据长度，in_addr地址处的向量长度，满足1~4095即可

 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t logsoftmax(uint32_t in_addr, 
                           uint32_t out_addr, 
                           uint16_t len)
{
    bool block_en = false;

    ci_nn_cbb_ret_t ret = RET_OK;
    float exp_sum = 0.0f;
    float ln_exp_sum = 0.0f;

    if(is_tcm_addr_word_align_check(in_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "in_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(out_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "out_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    exp_sum = vec_exp_sum(in_addr, 
                          out_addr,
                          len);

    ln_exp_sum = scalar_ln(exp_sum);
    ln_exp_sum *= -1.0f;
    
    ret = scalar_add_vec(in_addr, 
                         out_addr,
                         len,
                         ln_exp_sum);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "scalar_add_vec function return is error !\n");
        return ret;
    }

    return RET_OK;
}


/**
 * @brief sigmoid计算
 * @details 若向量输入为X(xi;i=0,1,2...n）、输出Y(yi;i=0,1,...,n):yi=1/(1+e^(-xi)).
 * 
 * @param in_addr 参与计算输入数据地址,TCM中的地址，类型为float,按word对齐
 * @param out_addr 参与计算输出数据地址,TCM中的地址，类型为float,按word对齐
 * @param len 数据长度，in_addr地址处的向量长度，满足1~4095即可
 
 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t sigmoid(uint32_t in_addr, 
                        uint32_t out_addr, 
                        uint16_t len)
{
    bool block_en = false;
    ci_nn_cbb_ret_t ret = RET_OK;

    if(is_tcm_addr_word_align_check(in_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "in_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_tcm_addr_word_align_check(out_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "out_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        npu_vexp_block(len,
                       1, 
                       0,
                       (uint16_t)in_addr,
                       (uint16_t)out_addr);
    }
    else 
    {
        npu_vexp(len,
                 1, 
                 0,
                 (uint16_t)in_addr,
                 (uint16_t)out_addr);
    }

    ret = scalar_add_vec(out_addr, /* 上一步输出结果作为输入 */
                         out_addr, 
                         len,
                         1.0f);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "scalar_add_vec function return is error !\n");
        return ret;
    }

    float *data = (float *)out_addr;
    for(int i=0; i<len; i++)
    {
       data[i] = 1.0f / data[i]; 
    }
    
    return RET_OK;
}


/**
 * @brief logsumexp运算
 * @details 若向量输入为X(xi;i=0,1,2...n）、输出y：
 *   1、求解元素每个元素e^xi
 *   2、对步骤1结果元素全部求和得到sum
 *   3、y=ln（sum）
 * 
 * @param in_addr 参与计算输入数据地址,TCM中的地址，类型为float,按word对齐
 * @param len 数据长度，in_addr地址处的向量长度，满足1~4095即可

 * @return float logsumexp运算结果
 */
float logsumexp(uint32_t in_addr, uint16_t len)
{
    bool block_en = false;
    float exp_sum = 0.0f;
    float ln_exp_sum = 0.0f;

    /* 动态申请内存临时存放输入数据 */
    float *tmp_addr = (float *)pvPortMalloc(sizeof(float)*len);
    if(tmp_addr == NULL)
    {
        NPU_BAI_ASSERT(0, "pvPortMalloc tmp_addr is NULL !\n");
    }

    if(is_tcm_addr_word_align_check(in_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "in_addr is invalid !\n");
    }

    memcpy((void *)tmp_addr, (void *)in_addr, sizeof(float)*len); /* 备份输入数据 */

    exp_sum = vec_exp_sum(in_addr, 
                          in_addr,
                          len);

    memcpy((void *)in_addr, (void *)tmp_addr, sizeof(float)*len); /* 输入数据重新加载进tcm中 */
    
    ln_exp_sum = scalar_ln(exp_sum);

    if(tmp_addr != NULL)
    {
        vPortFree(tmp_addr);
    }

    return ln_exp_sum;
}


/**
 * @brief tanh计算，数据均为float类型
 * @details 若输入为x、输出y：y=1-2/(e^(2x)+1);
 * 
 * @param in_addr 参与计算输入数据地址，TCM中的地址，类型为float,按word对齐
 * @param out_addr 参与计算输出数据地址，TCM中的地址，类型为float,按word对齐
 * @param len 数据长度，in_addr地址处的向量长度,满足1~4095即可

 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t ci_tanh(uint32_t in_addr, 
                        uint32_t out_addr, 
                        uint16_t len)
{
    bool block_en = false;
    ci_nn_cbb_ret_t ret = RET_OK;

    ret = scalar_mul_vec(in_addr, 
                         out_addr, /* 保存（2x）结果 */
                         len,
                         2.0f);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "scalar_mul_vec function return is error !\n");
        return ret;
    }

    ret = vec_exp(out_addr, 
                  out_addr, /* 保存 e^（2x）结果 */
                  len);
 
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_exp function return is error !\n");
        return ret;
    }

    ret = scalar_add_vec(out_addr, 
                         out_addr, /* 保存 e^（2x）+1结果 */
                         len,
                         1.0f);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "scalar_add_vec function return is error !\n");
        return ret;
    }

    float *data = (float *)out_addr;
    for(int i=0; i<len; i++)
    {
        data[i] = 1.0f - (2.0f / data[i]);
    }

    return RET_OK;
}


/**
 * @brief softplus计算，数据均为float类型
 * @details 若输入为x、输出y：y=ln（1+e^x）
 * 
 * @param in_addr 参与计算输入数据地址，TCM中的地址，类型为float,按word对齐
 * @param out_addr 参与计算输出数据地址,TCM中的地址，类型为float,按word对齐
 * @param len 数据长度，in_addr地址处的向量长度,满足1~4095即可

 * @return ci_nn_cbb_ret_t 参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t softplus(uint32_t in_addr, 
                         uint32_t out_addr, 
                         uint16_t len)
{
    bool block_en = false;
    ci_nn_cbb_ret_t ret = RET_OK;

    ret = vec_exp(in_addr, 
                  out_addr, /* 保存 e^x 结果 */
                  len);
 
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_exp function return is error !\n");
        return ret;
    }

    ret = scalar_add_vec(out_addr, 
                         out_addr, /* 保存 e^x+1结果 */
                         len,
                         1.0f);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "scalar_add_vec function return is error !\n");
        return ret;
    }

    ret = vec_ln(out_addr, 
                 out_addr, /* 保存 ln(e^x+1)结果 */
                 len);
    if(ret != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_ln function return is error !\n");
        return ret;
    }

    return RET_OK;
}


/**
 * @brief prelu计算，数据均为float类型
 * @details 若输入为x、输出y
 *   当x>=0时，y=x
 *   当x<0时，y=ax，其中a为alpha（阿尔法）标量值
 * 
 * @param in_addr 参与计算输入数据地址，地址范围满足系统访问空间即可，类型为float
 * @param out_addr 参与计算输出数据地址参与计算输出数据地址,地址范围满足系统访问空间即可
 * @param len 数据长度，in_addr地址处的向量长度,满足1~4095即可
 * @param alpha prelu运算的alpha值
 */
void prelu(uint32_t in_addr, uint32_t out_addr, uint16_t len, float alpha)
{
    float *in_data = (float *)in_addr;
    float *out_data = (float *)out_addr;

    for(int i=0; i<len; i++)
    {
        out_data[i] = in_data[i] < 0 ? (in_data[i] * alpha) : in_data[i];
    }
}


/**
 * @brief 有符号的量化批处理操作(不带上下限)
 * 
 * @param vec_src_addr 向量地址，在系统SRAM或NPU TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr 结果存放地址，仅支持TCM中的地址，必须以word对齐
 * @param vec_length 向量长度,满足1~4095即可
 * @param dqt 返回的量化值变量地址，类型为float类型浮点数
 * @param bit_width 输出结果数据位，参考@ref ci_npu_batch_out_mode_t枚举值,仅支持：
 *                      - CI_NPU_BATCH_OUT_8BIT：8bit定点结果
 *                      - CI_NPU_BATCH_OUT_16BIT：16bit定点结果

 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t normal_quant(uint32_t vec_src_addr,
                             uint32_t vec_dst_addr,
                             uint16_t vec_length,
                             float *dqt,
                             ci_npu_batch_out_mode_t bit_width)
{
    bool block_en = false;
    float quant_bit = 0.0f;
    float abs_max = 0.0f;
    float tmp = 0.0f;

    /* 结果输出为int8或int16 */
    if(bit_width == CI_NPU_BATCH_OUT_8BIT)
    {
        quant_bit = 127.0f;
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x0);
    }
    else if(bit_width == CI_NPU_BATCH_OUT_16BIT)
    {
        quant_bit = 32767.0f;
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x1);
    }
    else
    {
        NPU_BAI_ASSERT(0, "bit_width is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 检查结果tcm地址正确性 */
    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(block_en)
    {
        abs_max = npu_batch_abs_max_block(vec_length, vec_src_addr);
    }
    else
    {
        abs_max = npu_batch_abs_max(vec_length, vec_src_addr);
    }
    tmp = quant_bit/abs_max;
    /* 标量值写入NPU的CSR寄存器 */
    uint32_t tmp_fp32 = *(uint32_t*)(&tmp);
    npu_csr_write(NPU_REG_BATCH_ACTV_DQT_VAL, tmp_fp32);
    
    *dqt = 1.0f / tmp; /* dqt的返回值 */

    /* 关闭relu上下限 */
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_EN, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_VAL, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_EN, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_VAL, 0);

    if(block_en)
    {
        npu_batch_quant_none_block((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }
    else
    {
        npu_batch_quant_none((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }

    return RET_OK;
}


/**
 * @brief 数据relu后进行量化批处理操作（带有relu上下限）
 * 
 * @param vec_src_addr 向量地址，在系统SRAM或NPU TCM中，类型为float，必须以word对齐
 * @param vec_dst_addr 结果存放地址，仅支持TCM中的地址，必须以word对齐
 * @param vec_length 向量长度,满足1~4095即可
 * @param dqt 返回的量化值变量地址，类型为float类型浮点数
 * @param bit_width 输出结果数据位，参考@ref ci_npu_batch_out_mode_t枚举值,仅支持：
 *                      - CI_NPU_BATCH_OUT_8BIT：8bit定点结果
 *                      - CI_NPU_BATCH_OUT_16BIT：16bit定点结果

 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t relu_quant(uint32_t vec_src_addr,
                           uint32_t vec_dst_addr,
                           uint16_t vec_length,
                           float *dqt,
                           ci_npu_batch_out_mode_t bit_width)
{
    bool block_en = false;
    /* relu默认上下限值与使能设置 */
    bool min_en = true;         /* relu下限使能：true：开启 false：关闭*/
    float min = -3276700000.0f; /* relu下限值，仅min_en为true时有效，为float类型浮点数 */
    bool max_en = true;         /* relu下限使能：true：开启 false：关闭*/
    float max = 3276700000.0f;  /* relu上限值，仅max_en为true时有效，为float类型浮点数 */

    float quant_bit[2] = {127.0f,32767.0f};
    float abs_max = 0.0f;
    float tmp = 0.0f;
    uint32_t tmp_fp32 = 0;
    uint32_t bit_size = sizeof(int8_t)*(bit_width+1);

    #if 0
    /* 结果输出为int8或int16 */
    if(bit_width == CI_NPU_BATCH_OUT_8BIT)
    {
        quant_bit = 127.0f;
        bit_size = sizeof(int8_t);
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x0);
    }
    else if(bit_width == CI_NPU_BATCH_OUT_16BIT)
    {
        quant_bit = 32767.0f;
        bit_size = sizeof(int16_t);
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x1);
    }
    else
    {
        NPU_BAI_ASSERT(0, "bit_width is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 检查结果tcm地址正确性 */
    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }
    #else
    npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, bit_width);
    #endif

    #if 0
    if(block_en)
    {
        abs_max = npu_batch_abs_max_block(vec_length, vec_src_addr);
    }
    else
    #endif
    {
        abs_max = npu_batch_abs_max(vec_length, vec_src_addr);
    }
    tmp = quant_bit[bit_width]/abs_max;
    /* 标量值写入NPU的CSR寄存器 */
    tmp_fp32 = *(uint32_t*)(&tmp);
    npu_csr_write(NPU_REG_BATCH_ACTV_DQT_VAL, tmp_fp32);
    #if 1
    *dqt = 1.0f / tmp; /* dqt的返回值 */

    /* 配置relu上下限 */
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_EN, (uint32_t)min_en);
    tmp_fp32 = *(uint32_t*)(&min);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_VAL, (uint32_t)tmp_fp32);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_EN, (uint32_t)max_en);
    tmp_fp32 = *(uint32_t*)(&max);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_VAL, (uint32_t)tmp_fp32);

    #if 0
    if(block_en)
    {
        npu_batch_quant_relu_block((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }
    else
    #endif
    {
        npu_batch_quant_relu((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }
    #else 
    npu_batch_quant_none((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    #endif 
    *(float*)(vec_dst_addr + vec_length*bit_size) = 1.0f / tmp;
    //xTaskResumeAll();
    
    return RET_OK;
}

/**
 * @brief 数据relu后进行量化批处理操作（带有relu上下限）,length<20补到20来偏移拼接dqt
 * 
 * @param vec_src_addr 向量地址，在系统SRAM中，类型为float，必须以word对齐
 * @param vec_dst_addr 结果存放地址，仅支持TCM中的地址，必须以word对齐
 * @param vec_length 向量长度,满足1~65535即可
 * @param dqt 返回的量化值变量地址，类型为float类型浮点数
 * @param bit_width 输出结果数据位，参考@ref ci_npu_batch_out_mode_t枚举值,仅支持：
 *                      - CI_NPU_BATCH_OUT_8BIT：8bit定点结果
 *                      - CI_NPU_BATCH_OUT_16BIT：16bit定点结果
 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t relu_quant_pad20(uint32_t vec_src_addr,
                            uint32_t vec_dst_addr,
                            uint16_t vec_length,
                            float *dqt,
                            ci_npu_batch_out_mode_t bit_width)
{
     // vTaskSuspendAll();
    /* relu默认上下限值与使能设置 */
    bool min_en = true;         /* relu下限使能：true：开启 false：关闭*/
    float min = -3276700000.0f; /* relu下限值，仅min_en为true时有效，为float类型浮点数 */
    bool max_en = true;         /* relu下限使能：true：开启 false：关闭*/
    float max = 3276700000.0f;  /* relu上限值，仅max_en为true时有效，为float类型浮点数 */

    float quant_bit[2] = {127.0f,32767.0f};
    float abs_max = 0.0f;
    float tmp = 0.0f;
    uint32_t tmp_fp32 = 0;
    
    /* 结果输出为int8或int16 */
    npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, bit_width);


    abs_max = npu_batch_abs_max(vec_length, (uint32_t)(vec_src_addr));
    tmp = quant_bit[bit_width]/abs_max;
    tmp_fp32 = *(uint32_t*)(&tmp);
    npu_csr_write(NPU_REG_BATCH_ACTV_DQT_VAL, tmp_fp32);
    
    //if(dqt != NULL)
    // {
    //     *dqt = 1.0f / tmp; /* dqt的返回值 */
    // }

    /* relu上下限寄存器设置 */
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_EN, (uint32_t)min_en);
    tmp_fp32 = *(uint32_t*)(&min);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_VAL, (uint32_t)tmp_fp32);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_EN, (uint32_t)max_en);
    tmp_fp32 = *(uint32_t*)(&max);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_VAL, (uint32_t)tmp_fp32);

    npu_batch_quant_relu((uint16_t)(vec_dst_addr),(uint32_t)(vec_src_addr),vec_length);
    uint32_t dqt_addr = vec_dst_addr+20*(bit_width+1);
    *(float*)(dqt_addr) = 1.0f / tmp;
    // xTaskResumeAll();
    return RET_OK;
}

/**
 * @brief 8bit数据*8bit权重，进行向量*矩阵
 * @details 实现输入特征数据与权重的乘累加，plen仅包含有
 * 效的每段的数据个数，vx_length包含进行一次wrap运算的全部字节数，包括dqt、bias、relu。
 *     以每次wrap存在两段数据，输出vo_length个结果，有bias有relu为例，输入特征数据、权重数据、输出结果格式如下：
 * 特征数据格式：x[段下标][维度下标] x_dqt[段下标] 
 *   |----------------------数据段0-------------------|  量化值  |---------------------数据段1---------------------|  量化值  |
 *   | x[0][0], x[0][1], x[0][2], ... , x[0][plen-1] | x_dqt[0] | x[1][0], x[1][1], x[1][2], ... , x[1][plen-1] | x_dqt[1] |
 * 
 * 权重格式：w[参与运算最终结果下标][对应数据段下标][对应维度下标] w_dqt[参与运算最终结果下标][对应数据段下标] bias[参与运算最终结果下标] relu[参与运算最终结果下标]
 *   |-------------------------权重段-----------------------------|    量化值    |------------------------权重段-----------------------------|    量化值    |  bias值  |  relu值  |
 *   | w[0][0][0], w[0][0][1], w[0][0][2], ... , w[0][0][plen-1] | w_dqt[0][0] | w[0][1][0], w[0][1][1], w[0][1][2], ... , w[0][1][plen-1] | w_dqt[0][1] | bias[0] | relu[0] |
 *   | w[1][0][0], w[1][0][1], w[1][0][2], ... , w[1][0][plen-1] | w_dqt[1][0] | w[1][1][0], w[1][1][1], w[1][1][2], ... , w[1][1][plen-1] | w_dqt[1][1] | bias[1] | relu[1] |
 *      ...                                                                                                               
 *   | w[vo_length-1][0][0], w[vo_length-1][0][1], w[vo_length-1][0][2], ... , w[vo_length-1][0][plen-1] | w_dqt[vo_length-1][0] | w[vo_length-1][1][0], w[vo_length-1][1][1], w[vo_length-1][1][2], ... , w[vo_length-1][1][plen-1] | w_dqt[vo_length-1][1] | bias[vo_length-1] | relu[vo_length-1] |
 * 
 *   其中vx_length = plen * 段数N + sizeof(x_dqt) * 段数N + sizeof(bias) + sizeof(relu)；
 * 
 * @param wtcm_addr 权重地址,A/B buffer范围中的有效地址，按word对齐，为8bit类型
 * @param xtcm_addr 输入特征地址，NPU TCM中的有效地址，按word对齐，为8bit类型
 * @param otcm_addr 输出数据地址，NPU TCM中的有效地址，按word对齐，为float类型
 * @param vx_length 即vector_length，进行一次wrap运算对应的权重数据个数，带有dqt、bias（若有）、relu（若有）
 * @param vo_length 输出结果个数，即进行几次wrap运算,满足1~512
 * @param plen 即plen，输入特征数据的每段数据个数，不包含dqt、bias（若有）、relu（若有），范围20~508
 * @param bias_en 数据是否有bias：
 *                      - true 带有bias
 *                      - false 没有bias
 * @param relu_en 数据是否有relu,若使能，必须开启bias：
 *                                      - true 带有relu
 *                                      - false 没有relu
 * @param w_signed 权重为无符号还是有符号数据，参考@ref ci_npu_op_is_signed_t枚举值
 * @param x_signed 特征数据为无符号还是有符号数据，参考@ref ci_npu_op_is_signed_t枚举值

 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t mat_mul_vec_i8x8_acc(uint32_t wtcm_addr,
                                     uint32_t xtcm_addr,
                                     uint32_t otcm_addr,
                                     uint16_t vx_length,
                                     uint16_t vo_length,
                                     uint16_t plen,
                                     bool bias_en,
                                     bool relu_en,
                                     ci_npu_op_is_signed_t w_signed,
                                     ci_npu_op_is_signed_t x_signed)
{
    bool block_en = false;
    /* 参数解析与获取 */

    /* 指令参数 */
    uint16_t instr_w_ptr = 0; /**< 传递到指令的权重偏移地址 */
    uint16_t instr_x_ptr = 0; /**< 传递到指令的数据地址 */
    uint16_t instr_pack_length = plen; /**< 传递到指令的每段数据个数 */
    uint16_t instr_vector_length = vx_length; /**< 传递到指令的总权重数据量 */

    /* 权重使用的A/B buffer判断 */
    if((wtcm_addr >= WT_A_BUF_ADDR) && (wtcm_addr < (WT_A_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        instr_w_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_A_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_A);
    }
    else if((wtcm_addr >= WT_B_BUF_ADDR) && (wtcm_addr < (WT_B_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        instr_w_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_B_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_B);
    }
    else
    {
        NPU_BAI_ASSERT(0, "wtcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 特征数据地址检查 */
    if(is_tcm_addr_word_align_check(xtcm_addr) == RET_OK)
    {
        instr_x_ptr = (uint16_t)(xtcm_addr & 0x0000ffff);
    }
    else 
    {
        NPU_BAI_ASSERT(0, "xtcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* bias_en与relu_en检查 */
    if(relu_en && !bias_en)
    {
        NPU_BAI_ASSERT(0, "relu_en or bias_en is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 运算前寄存器配置 */
    uint32_t reg_data = 0x0;

    npu_csr_write(NPU_REG_PACK_8H8B_EN, 0x0); /* 是否为16bit数据*8bit权重 */

    reg_data = ((x_signed & 0x1) << 1) | (w_signed & 0x1);
    npu_csr_write(NPU_REG_SIGN_BIT, reg_data); /* 是否有符号 */

    reg_data = bias_en & 0x1;
    npu_csr_write(NPU_REG_PACK_BAIS_EN, reg_data); /* 是否有bias */

    reg_data = relu_en & 0x1;
    npu_csr_write(NPU_REG_PACK_RELU_EN, reg_data); /* 是否有relu */

    reg_data = (((vo_length - 1) & 0x1FF) << 16) | (1 << 8) | 0x1;
    npu_csr_write(NPU_REG_PACK_CFG, reg_data); /* wrap结果长度配置 */

    npu_csr_write(NPU_REG_WRAP_OFFSET, (uint32_t)((uint32_t)otcm_addr - (uint32_t)NPU_TCM_ADDR)); /* 结果地址配置 */ 

    /* npu指令调用 */
    if(block_en)
    {
        npu_mac_w_8bit_x_8bit_pack_dqt_block(instr_w_ptr, instr_x_ptr, instr_pack_length, instr_vector_length);
    }
    else
    {
        npu_mac_w_8bit_x_8bit_pack_dqt(instr_w_ptr, instr_x_ptr, instr_pack_length, instr_vector_length);
    }
    
    return RET_OK;
}


/**
 * @brief 16bit数据*8bit权重，进行向量*矩阵
 * @details 实现输入特征数据与权重的乘累加，plen仅包含有
 * 效的每段的数据个数，vx_length包含进行一次wrap运算的全部字节数，包括dqt、bias、relu。
 *     以每次wrap存在两段数据，输出vo_length个结果，有bias有relu为例，输入特征数据、权重数据、输出结果格式如下：
 * 特征数据格式：x[段下标][维度下标] x_dqt[段下标] 占位dqt
 *   |---------------------数据段0--------------------|  量化值  | 占位dqt |---------------------数据段1---------------------|  量化值  | 占位dqt |
 *   | x[0][0], x[0][1], x[0][2], ... , x[0][plen-1] | x_dqt[0] | 任意值 | x[1][0], x[1][1], x[1][2], ... , x[1][plen-1] | x_dqt[1] | 任意值 |
 * 
 * 权重格式：w[参与运算最终结果下标][对应数据段下标][对应维度下标] w_dqt[参与运算最终结果下标][对应数据段下标] bias[参与运算最终结果下标] relu[参与运算最终结果下标]
 *   |----------------------权重段--------------------------------|    量化值    |---------------------权重段--------------------------------|    量化值    |  bias值  |  relu值  |
 *   | w[0][0][0], w[0][0][1], w[0][0][2], ... , w[0][0][plen-1] | w_dqt[0][0] | w[0][1][0], w[0][1][1], w[0][1][2], ... , w[0][1][plen-1] | w_dqt[0][1] | bias[0] | relu[0] |
 *   | w[1][0][0], w[1][0][1], w[1][0][2], ... , w[1][0][plen-1] | w_dqt[1][0] | w[1][1][0], w[1][1][1], w[1][1][2], ... , w[1][1][plen-1] | w_dqt[1][1] | bias[1] | relu[1] |
 *      ...                                                                                                               
 *   | w[vo_length-1][0][0], w[vo_length-1][0][1], w[vo_length-1][0][2], ... , w[vo_length-1][0][plen-1] | w_dqt[vo_length-1][0] | w[vo_length-1][1][0], w[vo_length-1][1][1], w[vo_length-1][1][2], ... , w[vo_length-1][1][plen-1] | w_dqt[vo_length-1][1] | bias[vo_length-1] | relu[vo_length-1] |
 * 
 *   其中vx_length = plen * 段数N + sizeof(x_dqt) * 段数N + sizeof(bias) + sizeof(relu)；
 * 
 * @param wtcm_addr 权重地址,A/B buffer范围中的有效地址，按word对齐，为8bit类型
 * @param xtcm_addr 输入特征地址，NPU TCM中的有效地址，按word对齐，为16bit类型
 * @param otcm_addr 输出数据地址，NPU TCM中的有效地址，按word对齐，为float类型
 * @param vx_length 即vector_length，进行一次wrap运算对应的权重数据个数，带有dqt、bias（若有）、relu（若有）
 * @param vo_length 输出结果个数，即进行几次wrap运算,满足1~512
 * @param plen 即plen，输入特征数据的每段数据个数，不包含dqt、bias（若有）、relu（若有），范围20~508
 * @param bias_en 数据是否有bias：
 *                      - true 带有bias
 *                      - false 没有bias
 * @param relu_en 数据是否有relu,若使能，必须开启bias：
 *                                      - true 带有relu
 *                                      - false 没有relu
 * @param w_signed 权重为无符号还是有符号数据，参考@ref ci_npu_op_is_signed_t枚举值
 * @param x_signed 特征数据为无符号还是有符号数据，参考@ref ci_npu_op_is_signed_t枚举值

 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t mat_mul_vec_i8x16_acc(uint32_t wtcm_addr,
                                      uint32_t xtcm_addr,
                                      uint32_t otcm_addr,
                                      uint16_t vx_length,
                                      uint16_t vo_length,
                                      uint16_t plen,
                                      bool bias_en,
                                      bool relu_en,
                                      ci_npu_op_is_signed_t w_signed,
                                      ci_npu_op_is_signed_t x_signed)
{
    bool block_en = false;
    /* 参数解析与获取 */

    /* 指令参数 */
    uint16_t instr_w_ptr = 0; /**< 传递到指令的权重偏移地址 */
    uint16_t instr_x_ptr = 0; /**< 传递到指令的数据地址 */
    uint16_t instr_pack_length = plen; /**< 传递到指令的每段数据个数 */
    uint16_t instr_vector_length = vx_length; /**< 传递到指令的总权重数据量 */

    /* 权重使用的A/B buffer判断 */
    if((wtcm_addr >= WT_A_BUF_ADDR) && (wtcm_addr < (WT_A_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        instr_w_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_A_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_A);
    }
    else if((wtcm_addr >= WT_B_BUF_ADDR) && (wtcm_addr < (WT_B_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        instr_w_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_B_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_B);
    }
    else
    {
        NPU_BAI_ASSERT(0, "wtcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 特征数据地址检查 */
    if(is_tcm_addr_word_align_check(xtcm_addr) == RET_OK)
    {
        instr_x_ptr = (uint16_t)(xtcm_addr & 0x0000ffff);
    }
    else 
    {
        NPU_BAI_ASSERT(0, "xtcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* bias_en与relu_en检查 */
    if(relu_en && !bias_en)
    {
        NPU_BAI_ASSERT(0, "relu_en or bias_en is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 运算前寄存器配置 */
    uint32_t reg_data = 0x0;

    npu_csr_write(NPU_REG_PACK_8H8B_EN, 0x1); /* 是否为16bit数据*8bit权重 */

    reg_data = ((x_signed & 0x1) << 1) | (w_signed & 0x1);
    npu_csr_write(NPU_REG_SIGN_BIT, reg_data); /* 是否有符号 */

    reg_data = bias_en & 0x1;
    npu_csr_write(NPU_REG_PACK_BAIS_EN, reg_data); /* 是否有bias */

    reg_data = relu_en & 0x1;
    npu_csr_write(NPU_REG_PACK_RELU_EN, reg_data); /* 是否有relu */

    reg_data = (((vo_length - 1) & 0x1FF) << 16) | (1 << 8) | 0x1;
    npu_csr_write(NPU_REG_PACK_CFG, reg_data); /* wrap结果长度配置 */

    npu_csr_write(NPU_REG_WRAP_OFFSET, (uint32_t)((uint32_t)otcm_addr - (uint32_t)NPU_TCM_ADDR)); /* 结果地址配置 */ 

    /* npu指令调用 */
    if(block_en)
    {
        npu_mac_w_8bit_x_16bit_pack_dqt_block(instr_w_ptr, instr_x_ptr, instr_pack_length, instr_vector_length);
    }
    else
    {
        npu_mac_w_8bit_x_16bit_pack_dqt(instr_w_ptr, instr_x_ptr, instr_pack_length, instr_vector_length);
    }
    
    return RET_OK;
}


/**
 * @brief normal_cnn运算函数实现
 * @details 3.5代normal_cnn运算使用特征数据与权重均为8bit有符号类型，带有bias和relu。特征数据由三帧数据拼接计算，地址由frame0_sram_addr、frame1_sram_addr、frame2_sram_addr指定，
 * 其排列方式参考mat_mul_vec_i8x8_acc函数的详细说明中的特征数据格式，in_channels对应plen，in_dimension对应数据段数N。权重地址由wtcm_addr指定，排列格式参考mat_mul_vec_i8x8_acc
 * 函数的详细说明中的权重格式，out_channels对应vo_length。normal_cnn使用卷积核仅支持3x3，即共9个权重段，与bias、relu组合，即为单个输出通道权重格式。
 *    每次跳帧（滑窗）后进行一次mat_mul_vec_i8x8_acc函数运算，其结果放入cnn_rslt_addr地址中，地址随着划窗进行递增，当前计算结果中的最大值放入max_val_addr地址中，结果递增。
 * 
 *    CNN运算时，运算过程的中间数据处于tcm_cmpt_addr处，包含当前划窗的9段数据、当前计算结果，排列如下：
 *    |t-1时刻的帧数据段0|t-1时刻的帧数据段1|t-1时刻的帧数据段2|t时刻的帧数据段0|t时刻的帧数据段1|t时刻的帧数据段2|t+1时刻的帧数据段0|t+1时刻的帧数据段1|t+1时刻的帧数据段2|输出通道0结果|(四字节对齐)|输出通道1结果|...|输出通道out_channels-1结果|
 * 
 * @param frame0_sram_addr t-1时刻的帧地址，处于sram中，int8数据类型
 * @param frame1_sram_addr t时刻的帧地址，处于sram中，int8数据类型
 * @param frame2_sram_addr t+1时刻的帧地址，处于sram中，int8数据类型
 * @param wtcm_addr 权重模型地址，A\B buffer中，此处为A/B buffer的系统地址，int8数据类型
 * @param in_channels 输入通道数,支持20~255
 * @param in_dimension 输入维度，支持5~255
 * @param out_channels 输出通道，支持1~255
 * @param skip_num 跳帧数，0表示不进行跳帧，1表示跳一帧，支持0~2
 * @param tcm_cmpt_addr CNN计算的运算地址，处于TCM中,word对齐
 * @param cnn_rslt_addr CNN计算结果存放地址，处于sram或tcm中，为float数据类型，word对齐
 * @param max_val_addr 每次滑窗得到全部结果中的最大值结果存放地址，每进行一次滑窗，数据自动写入下一个word地址处，处于sram中，为float数据类型，word对齐
 * @param req_rslt_size 需要申请的结果存放字节大小
 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t normal_cnn(uint32_t frame0_sram_addr,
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
                           uint16_t req_rslt_size)
{
    uint16_t wt_ptr = 0; /**< 权重偏移地址 */
    bool is_pad_end = true; /**< 是否需要对最后一次滑窗进行填充0 */
    uint16_t slice_num = 0; /* 总共滑窗次数 */
    uint16_t one_wrap_x_size = (in_channels + sizeof(float)) * 9; /**< 一次wrap计算的数据字节大小 */
    uint16_t can_cmpt_pos = out_channels; /* 一次wrap运算获取的结果点数 */

    /* 参数检查 */
    if(is_tcm_addr_word_align_check(tcm_cmpt_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "tcm_cmpt_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if((is_sram_addr_word_align_check(cnn_rslt_addr) == RET_ADDR_ERR) &&
       (is_tcm_addr_word_align_check(cnn_rslt_addr)  == RET_ADDR_ERR) )
    {
        NPU_BAI_ASSERT(0, "cnn_rslt_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if(is_sram_addr_word_align_check(max_val_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "max_val_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    if((in_channels<20) || (in_channels > 255))
    {
        NPU_BAI_ASSERT(0, "in_channels is invalid !\n");
        return RET_PARAM_ERR;
    }

    if((in_dimension<5) || (in_dimension > 255))
    {
        NPU_BAI_ASSERT(0, "in_dimension is invalid !\n");
        return RET_PARAM_ERR;
    }

    if((out_channels<1) || (out_channels > 255))
    {
        NPU_BAI_ASSERT(0, "out_channels is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 参数配置进寄存器 */
    uint32_t reg_data = 0x0; /**< 寄存器写入值 */
    npu_csr_write(NPU_REG_SIGN_BIT, 0x3); /**< 权重与数据符号位配置为有符号 */
    npu_csr_write(NPU_REG_PACK_BAIS_EN, true); /**< cnn bias配置 */
    npu_csr_write(NPU_REG_PACK_RELU_EN, true); /**< cnn relu配置 */
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR0, frame0_sram_addr); /**< t-1时刻帧的地址配置 */
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR1, frame1_sram_addr); /**< t时刻帧的地址配置 */
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR2, frame2_sram_addr); /**< t+1时刻帧的地址配置 */
    //npu_csr_write(NPU_REG_CNN_SRAM_RSLT_ADDR, cnn_rslt_addr); /**< cnn指令 sram结果存放地址配置，当pw_wr_sram_disable配置为false才有效 */
    npu_csr_write(NPU_REG_PACK_WRAP_BASE_ADDR, max_val_addr); /**< CNN每次运算得到的最大值地址配置，当max_wr_sram_en为true时，才会把每次wrap运算的最大值放在此处 */
    
    /* 尾部填充0判断、滑窗次数判断 */
    if(skip_num == 0)
    {
        is_pad_end = true;
        slice_num = in_dimension;
    }
    else if(skip_num == 1)
    {
        slice_num = (in_dimension + 1) / (skip_num + 1);
        if((1 + (2 * (slice_num - 1))) == in_dimension)
            is_pad_end = true;
        else
            is_pad_end = false;
    }
    else if(skip_num == 2)
    {
        slice_num = in_dimension / (skip_num + 1) + 1;
        if((1 + (3 * (slice_num - 1))) == in_dimension)
            is_pad_end = false;
        else
            is_pad_end = true;
    }
    else
    {
        NPU_BAI_ASSERT(0, "skip_num is invalid !\n");
        return RET_PARAM_ERR;
    }
    reg_data = (is_pad_end << 16) | (skip_num << 8) | (in_channels);
    npu_csr_write(NPU_REG_CNN_CFG, reg_data); /**< cnn 配置寄存器配置 */

    reg_data = ((can_cmpt_pos-1) << 16) | (1 << 8) | 0x1;
    npu_csr_write(NPU_REG_PACK_CFG, reg_data); /**< pack 配置寄存器配置 */
    
    /* 权重使用的A/B buffer判断 */
    if((wtcm_addr >= WT_A_BUF_ADDR) && (wtcm_addr < (WT_A_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        wt_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_A_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_A);
    }
    else if((wtcm_addr >= WT_B_BUF_ADDR) && (wtcm_addr < (WT_B_BUF_ADDR+A_B_BUF_SIZE)) && ((wtcm_addr & 0x3) == 0x0))
    {
        wt_ptr = (uint16_t)((uint32_t)wtcm_addr - (uint32_t)WT_B_BUF_ADDR);
        npu_csr_write(NPU_REG_RD_WBUF_IDX, CI_NPU_W_BUFFER_INDEX_B);
    }
    else
    {
        NPU_BAI_ASSERT(0, "wtcm_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* wrap结果存放地址且word对齐处理 */
    uint32_t wrap_rslt_addr = tcm_cmpt_addr + one_wrap_x_size;
    wrap_rslt_addr = ((wrap_rslt_addr & 0x3) == 0x0) ? wrap_rslt_addr : ((wrap_rslt_addr >> 2) + 1) << 2;
    if(is_tcm_addr_word_align_check(wrap_rslt_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "wrap_rslt_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 使用TCM地址上限检查 */
    uint32_t tcm_cmpt_end_addr = wrap_rslt_addr+(can_cmpt_pos*sizeof(float));
    if(is_tcm_addr_word_align_check(tcm_cmpt_end_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "tcm_cmpt_end_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    /* 计算结果地址有效性检查，不处于tcm的cnn运算范围且大小满足req_rslt_size */
    if((cnn_rslt_addr >= tcm_cmpt_addr) && (cnn_rslt_addr < tcm_cmpt_end_addr))
    {
        NPU_BAI_ASSERT(0, "cnn_rslt_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    // uint32_t cnn_rslt_end_addr = cnn_rslt_addr+req_rslt_size;
    // if(((cnn_rslt_end_addr >= tcm_cmpt_addr) && (cnn_rslt_end_addr < tcm_cmpt_end_addr)) ||
    //    ((is_sram_addr_word_align_check(cnn_rslt_end_addr) == RET_ADDR_ERR) &&
    //     (is_tcm_addr_word_align_check(cnn_rslt_end_addr)  == RET_ADDR_ERR) )             )
    // {
    //     NPU_BAI_ASSERT(0, "cnn_rslt_end_addr is invalid !\n");
    //     return RET_ADDR_ERR;
    // }

    /* req_rslt_size不小于有效计算大小检查 */
    // if(req_rslt_size < (slice_num*can_cmpt_pos*sizeof(float)))
    // {
    //     NPU_BAI_ASSERT(0, "req_rslt_size is invalid !\n");
    //     return RET_PARAM_ERR;
    // }

    /* 指令执行 */
    npu_cnn_cmpt_full((uint16_t)slice_num,
                      (uint16_t)wt_ptr,
                      (uint16_t)wrap_rslt_addr,
                      (uint16_t)tcm_cmpt_addr,
                      (uint16_t)(can_cmpt_pos-1),
                      true, /* 默认不写入sram，手动填入 */
                      true); /* 默认写入sram */

    /* 1.下一次滑窗需要调用cnn_continue指令，不然不继续执行 */
    /* 2.在调用cnn_continue前，将当前的结果放入cnn_rslt_addr地址 */
    uint32_t cur_cnn_rslt_addr = cnn_rslt_addr; /**< 当前CNN结果存放地址 */
    for(int i=0; i<slice_num; i++)
    {
        while(npu_chk() & 0x1);
        memcpy((void *)cur_cnn_rslt_addr, (void *)wrap_rslt_addr, can_cmpt_pos*sizeof(float));
        cur_cnn_rslt_addr += can_cmpt_pos*sizeof(float);

        if(i != (slice_num-1))
        {
            npu_cnn_continue();
        }
    }

    return RET_OK;
}


void npu_batch_normal_quant(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode)
{
    vTaskSuspendAll();
   // NPUC_CI_ASSERT(((size <= 2047)&&(size > 0)),"size err\n"); 
    npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN,out_mode); //选择量化输出为8bit或16bit
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_EN,0);//relu下限使能
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_EN,0);//relu上线使能
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_VAL,0);//relu上限配置
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_VAL,0);//relu下限配置

    uint32_t tmp = *(uint32_t*)(&dqt);
    npu_csr_write(NPU_REG_BATCH_ACTV_DQT_VAL,tmp);
    
    npu_batch_quant_none(dst,src,size);
    xTaskResumeAll();
}


void dpcrn_npu_init_for_mac(bool bias_en,
                            bool relu_en,
                            ci_npu_op_is_signed_t w_signed,
                            ci_npu_op_is_signed_t x_signed,
                            ci_npu_batch_out_mode_t bit_width)
{
    /* 运算前寄存器配置 */
    uint32_t reg_data = 0x0;

    npu_csr_write(NPU_REG_PACK_8H8B_EN, bit_width); /* 是否为16bit数据*8bit权重 */

    reg_data = ((x_signed & 0x1) << 1) | (w_signed & 0x1);
    npu_csr_write(NPU_REG_SIGN_BIT, reg_data); /* 是否有符号 */

    reg_data = bias_en & 0x1;
    npu_csr_write(NPU_REG_PACK_BAIS_EN, reg_data); /* 是否有bias */

    reg_data = relu_en & 0x1;
    npu_csr_write(NPU_REG_PACK_RELU_EN, reg_data); /* 是否有relu */
}

void dpcrn_npu_mac_w_8bit_x_8bit(uint32_t wtcm_addr,
                                  uint32_t xtcm_addr,
                                  uint32_t otcm_addr,
                                  uint16_t vx_length,
                                  uint16_t vo_length,
                                  uint16_t plen)
{
    uint32_t reg_data = (((vo_length - 1) & 0x1FF) << 16) | (1 << 8) | 0x1;
    npu_csr_write(NPU_REG_PACK_CFG, reg_data); /* wrap结果长度配置 */
    npu_csr_write(NPU_REG_WRAP_OFFSET, (uint32_t)((uint32_t)otcm_addr - (uint32_t)NPU_TCM_ADDR)); /* 结果地址配置 */
    npu_mac_w_8bit_x_8bit_pack_dqt((uint16_t)wtcm_addr, (uint16_t)(xtcm_addr & 0x0000ffff), plen, vx_length); /* npu指令调用 */
}

void dpcrn_npu_mac_w_8bit_x_16bit(uint32_t wtcm_addr,
                                  uint32_t xtcm_addr,
                                  uint32_t otcm_addr,
                                  uint16_t vx_length,
                                  uint16_t vo_length,
                                  uint16_t plen)
{
    uint32_t regdata = 0;
    regdata = 1 | ((vo_length-1) << 16) | (1 << 8);
    npu_csr_wr(NPU_REG_PACK_RELU_EN,false);
    npu_csr_wr(NPU_REG_PACK_BAIS_EN,true);
    npu_csr_wr(NPU_REG_PACK_CFG,regdata);
    npu_csr_wr(NPU_REG_WRAP_OFFSET,otcm_addr - NPU_OFFSET_ADDR);

    uint32_t reg_data = (((vo_length - 1) & 0x1FF) << 16) | (1 << 8) | 0x1;
    // npu_csr_write(NPU_REG_PACK_CFG, reg_data); /* wrap结果长度配置 */
    // npu_csr_write(NPU_REG_WRAP_OFFSET, (uint32_t)((uint32_t)otcm_addr - (uint32_t)NPU_TCM_ADDR)); /* 结果地址配置 */
    npu_mac_w_8bit_x_16bit_pack_dqt((uint16_t)wtcm_addr, (uint16_t)(xtcm_addr & 0x0000ffff), plen, vx_length); /* npu指令调用 */
}

/**
 * @brief 数据relu后进行量化批处理操作（带有relu上下限）
 * 
 * @param vec_src_addr 向量地址，在系统SRAM中，类型为float，必须以word对齐
 * @param vec_dst_addr 结果存放地址，仅支持TCM中的地址，必须以word对齐
 * @param vec_length 向量长度,满足1~65535即可
 * @param scale 固定量化缩放因子
 * @param bit_width 输出结果数据位，参考@ref ci_npu_batch_out_mode_t枚举值,仅支持：
 *                      - CI_NPU_BATCH_OUT_8BIT：8bit定点结果
 *                      - CI_NPU_BATCH_OUT_16BIT：16bit定点结果
 * @return ci_nn_cbb_ret_t 运算状态，参考@ref ci_nn_cbb_ret_t枚举值
 */
ci_nn_cbb_ret_t fix_quant_interface(uint32_t vec_src_addr,
                            uint32_t vec_dst_addr,
                            uint16_t vec_length,
                            float scale,
                            ci_npu_batch_out_mode_t bit_width)
{
    bool block_en = false;
    float quant_bit = 0.0f;
    float abs_max = 0.0f;
    float tmp = 0.0f;

    /* 结果输出为int8或int16 */
    if(bit_width == CI_NPU_BATCH_OUT_8BIT)
    {
        quant_bit = 127.0f;
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x0);
    }
    else if(bit_width == CI_NPU_BATCH_OUT_16BIT)
    {
        quant_bit = 32767.0f;
        npu_csr_write(NPU_REG_BATCH_RELU_SHORT_EN, 0x1);
    }
    else
    {
        NPU_BAI_ASSERT(0, "bit_width is invalid !\n");
        return RET_PARAM_ERR;
    }

    /* 检查结果tcm地址正确性 */
    if(is_tcm_addr_word_align_check(vec_dst_addr) != RET_OK)
    {
        NPU_BAI_ASSERT(0, "vec_dst_addr is invalid !\n");
        return RET_ADDR_ERR;
    }

    // if(block_en)
    // {
    //     abs_max = npu_batch_abs_max_block(vec_length, vec_src_addr);
    // }
    // else
    // {
    //     abs_max = npu_batch_abs_max(vec_length, vec_src_addr);
    // }
    // tmp = quant_bit/abs_max;
    /* 标量值写入NPU的CSR寄存器 */
    // uint32_t tmp_fp32 = *(uint32_t*)(&tmp);
    uint32_t tmp_fp32 = *(uint32_t*)(&scale);
    npu_csr_write(NPU_REG_BATCH_ACTV_DQT_VAL, tmp_fp32);
    
    // *dqt = 1.0f / tmp; /* dqt的返回值 */

    /* 关闭relu上下限 */
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_EN, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MAX_VAL, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_EN, 0);
    npu_csr_write(NPU_REG_BATCH_RELU_MIN_VAL, 0);

    if(block_en)
    {
        npu_batch_quant_none_block((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }
    else
    {
        npu_batch_quant_none((uint16_t)(vec_dst_addr), (uint32_t)(vec_src_addr), vec_length);
    }

    return RET_OK;
}

ci_nn_cbb_ret_t fix_quant(uint32_t vec_src_addr,
                              uint32_t vec_dst_addr,
                              uint16_t vec_length,
                              float scale,
                              ci_npu_batch_out_mode_t bit_width)
{
    int max_quant_len = MAX_NPU_FLOAT_TO_INT16_NUM;
    int max_quant_size = 0;
    int roll_num = vec_length / max_quant_len;
    int remain_len = vec_length % max_quant_len;
    int remain_size = 0;
    int src_offset = 0;
    int dst_offset = 0;

    max_quant_size = max_quant_len * (bit_width+1);
    remain_size = remain_len * (bit_width+1);

    for (int i = 0; i < roll_num; i++)
    {
        fix_quant_interface(vec_src_addr + src_offset, vec_dst_addr + dst_offset, max_quant_size, scale, bit_width);
        src_offset += max_quant_len * sizeof(float);
        dst_offset += max_quant_size;
    }
    fix_quant_interface(vec_src_addr + src_offset, vec_dst_addr + dst_offset, remain_size, scale, bit_width);
    return RET_OK;
}