/**
 * @file algebra_test.c
 * @author xushuai (shuai.xu@chipintelli.com)
 * @brief 基础代数运算自测测试
 * @version 0.1
 * @date 2026-01-19
 * 
 * @copyright Copyright (c) 2026
 * 
 */
// #ifndef __ALGEBRA_TEST_C 
// #define __ALGEBRA_TEST_C


#include "ci13lc_nn_cbb.h"


/* 运算函数测试 */
void operator_test(bool block_en)
{
    short vec_src_data0[] = {-3, -5, -100, 0, 4, 15, 120};
    uint16_t vec_dst_data0[7] = {0};
    vec_abs_int16(vec_src_data0, vec_dst_data0, sizeof(vec_src_data0)/sizeof(vec_src_data0[0])); /* 向量元素取绝对值 */

    float real = 3.14f;
    float imag = 4.76f;
    float rslt = 0.0f;
    rslt = cplx_mod(real, imag); /* 复数取模 */

    float *tcm_vec_src_data1 = (float *)(NPU_TCM_ADDR + 0x1000);
    float vec_src_data1[] = {-1.2f, 123.4f, 0.4f, -1088.3f, 999.9f};
    memcpy(tcm_vec_src_data1, vec_src_data1, 5 * sizeof(float));
    /* sram */
    rslt = vec_max(vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最大值 */
    rslt = vec_abs_max(vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量绝对值最大值 */
    rslt = vec_min(vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最小值 */
    rslt = vec_abs_min(vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最小值 */
    /* tcm */
    rslt = vec_max(tcm_vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最大值 */
    rslt = vec_abs_max(tcm_vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量绝对值最大值 */
    rslt = vec_min(tcm_vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最小值 */
    rslt = vec_abs_min(tcm_vec_src_data1, sizeof(vec_src_data1)/sizeof(vec_src_data1[0])); /* 向量最小值 */

    float *tcm_vec_src_data2 = (float *)(NPU_TCM_ADDR + 0x0000);
    float *tcm_vec_dst_data1 = (float *)(NPU_TCM_ADDR + 0x0500);
    float vec_src_data2[] = {8.61f, -183.4f, 823.4f, 18.01823f, -918.9f};
    float vec_dst_data1[5] = {0};
    memcpy(tcm_vec_src_data2, vec_src_data2, 5 * sizeof(float));
    scalar_add_vec(tcm_vec_src_data2, tcm_vec_dst_data1, 5, real); /* 向量加标量 */
    vec_add_vec(vec_src_data1, vec_src_data2, vec_dst_data1, 5); /* 向量元素相加 */
    scalar_mul_vec(tcm_vec_src_data2, tcm_vec_dst_data1, 5, imag); /* 向量乘标量 */

    float scalar = 2.651f;
    rslt = scalar_exp(scalar); /* 标量exp运算 */
    rslt = scalar_ln(scalar); /* 标量ln运算 */

    float *tcm_vec_src_data3 = (float *)(NPU_TCM_ADDR + 0x2000);
    float vec_src_data3[] = {8.61f, -3.4f, 0.3f, 2.3f, -9.9f};
    memcpy(tcm_vec_src_data3, vec_src_data3, 5 * sizeof(float));
    vec_exp(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* 向量exp运算 */
    vec_ln(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* 向量ln运算 */

    float *tcm_vec_src_data4 = (float *)(NPU_TCM_ADDR + 0x2500);
    float vec_src_data4[] = {8.61f, 3.4f, 0.3f, 2.3f, 9.9f};
    memcpy(tcm_vec_src_data4, vec_src_data4, 5 * sizeof(float));
    vec_sqrt(vec_src_data4, vec_dst_data1, 5); /* 向量开方运算 */
    vec_squ(tcm_vec_src_data4, tcm_vec_dst_data1, 5); /* 向量平方运算 */   

    rslt = vec_exp_sum(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* exp后，并进行求和 */
    rslt = vec_exp_sum(tcm_vec_src_data4, tcm_vec_dst_data1, 5); /* exp后，并进行求和 */

    logsoftmax(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* logsoftmax运算 */
    rslt = vec_sum(tcm_vec_src_data3, 5); /* 向量求和运算 */

    sigmoid(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* sigmoid运算 */
    rslt = logsumexp(tcm_vec_src_data3, 5); /* logsumexp运算 */

    ci_tanh(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* tanh运算 */
    softplus(tcm_vec_src_data3, tcm_vec_dst_data1, 5); /* softplus运算 */

    prelu(vec_src_data3, vec_dst_data1, 5, 1.5f); /* prelu运算 */

    float *tcm_vec_src_data5 = NPU_TCM_ADDR + 0x3000;
    float vec_src_data5[] = {-8.61f, 3.4f, -0.3f, 2.3f, 9.9f, -82.0f, 99.99f};
    uint32_t vec_dst_data2 = NPU_TCM_ADDR + 0x0000;
    memcpy(tcm_vec_src_data5, vec_src_data5, 7 * sizeof(float));
    //sram
    // normal_quant(vec_src_data5, vec_dst_data2, 7, 0.3f, CI_NPU_BATCH_OUT_8BIT); /* normal量化，8bit结果 */
    // normal_quant(vec_src_data5, vec_dst_data2, 7, 3.3f, CI_NPU_BATCH_OUT_16BIT); /* normal量化，16bit结果 */
    // relu_quant(vec_src_data5, vec_dst_data2, 7, 0.3f, true, 5.0f, true, 50.0f, CI_NPU_BATCH_OUT_8BIT); /* relu量化，8bit结果 */
    // relu_quant(vec_src_data5, vec_dst_data2, 7, 3.3f, true, -5.0f, true, 5.0f, CI_NPU_BATCH_OUT_16BIT); /* relu量化，8bit结果 */
    //tcm
    // normal_quant(tcm_vec_src_data5, vec_dst_data2, 7, 0.2f, CI_NPU_BATCH_OUT_8BIT); /* normal量化，8bit结果 */
    // normal_quant(tcm_vec_src_data5, vec_dst_data2, 7, 2.2f, CI_NPU_BATCH_OUT_16BIT); /* normal量化，16bit结果 */
    // relu_quant(tcm_vec_src_data5, vec_dst_data2, 7, 0.2f, true, 5.0f, true, 50.0f, CI_NPU_BATCH_OUT_8BIT); /* relu量化，8bit结果 */
    // relu_quant(tcm_vec_src_data5, vec_dst_data2, 7, 2.2f, true, -5.0f, true, 5.0f, CI_NPU_BATCH_OUT_16BIT); /* relu量化，8bit结果 */
}


/* 检查数据搬移后内容是否相同 */
void check_mem(uint32_t src_addr, uint32_t dst_addr, uint16_t len)
{
    uint8_t *src_data = (uint8_t *)src_addr; 
    uint8_t *dst_data = (uint8_t *)dst_addr;

    for(int i=0; i<len; i++)
    {
        if(src_data[i] != dst_data[i])
        {
            while(1);
        }
    }
}

#define GET_SIGN_BIT(x) ((x & (1 << 3)) >> 3)
void cpu_4bit_decompress0(uint32_t src_addr,uint32_t des_addr,uint32_t length,uint8_t p_length,
					bool lut_en,uint32_t des_offset,uint32_t lut_addr)
{
	int8_t bit4_data1,bit4_data2;
	uint32_t point_size_4bit = p_length + 8;
	uint32_t point_size_8bit = p_length*2 + 8;
	uint8_t p_num = length/point_size_4bit;

	uint32_t ip_addr = src_addr;
	uint32_t dst_addr = (des_addr + des_offset);
	int8_t* lut_data = (int8_t*)lut_addr;

	for(int num = 0;num < p_num;num++)
	{
		int8_t* bit4_buf = (int8_t*)ip_addr;
		int8_t* bit8_buf = (int8_t*)dst_addr;
		for(int i = 0;i < p_length;i++)
		{
			/*两个4bit还原成一个4bit有效的8bit数据*/
			bit4_data1 = (int8_t)(*(bit4_buf+i) & 0x0f);         //低八位对应8bit的2i
			bit4_data2 = (int8_t)((*(bit4_buf+i) & 0xf0) >> 4);  //高八位对应8bit的2i+1
			if(!lut_en)
			{
				/*按照符号位扩展*/
				bit8_buf[2*i] = GET_SIGN_BIT(bit4_data1)?(0xf0+bit4_data1):(0x00+bit4_data1);
				bit8_buf[2*i+1] = GET_SIGN_BIT(bit4_data2)?(0xf0+bit4_data2):(0x00+bit4_data2);
			}
			else
			{
				/*查表*/
				bit8_buf[2*i] = lut_data[bit4_data1];
				bit8_buf[2*i+1] = lut_data[bit4_data2];
			}
		}
		ip_addr += point_size_4bit;
		dst_addr += point_size_8bit;
		/*dat bais 保持不变*/
		memcpy((void*)&bit8_buf[p_length*2],(void*)&bit4_buf[p_length],8);
	}
}

/* 数据搬移测试 */
void data_move_test(void)
{
    uint8_t *flash_src_addr = FLASH_SYS_BASE_ADDR + 0x1000;
    load_model_from_flash_to_wt_buf((uint32_t)flash_src_addr, 0x0000, CI_NPU_W_BUFFER_INDEX_A, (uint16_t)128); /* flash搬运数据到A buffer */
    wait_load_wtbuf_done();
    check_mem((uint32_t)flash_src_addr, (uint32_t)((uint32_t)WT_A_BUF_ADDR+0x0000), (uint16_t)128);

    load_model_from_flash_to_wt_buf((uint32_t)flash_src_addr, 0x1000, CI_NPU_W_BUFFER_INDEX_B, (uint16_t)128); /* flash搬移数据到B buffer */
    wait_load_wtbuf_done();
    check_mem((uint32_t)flash_src_addr, (uint32_t)((uint32_t)WT_B_BUF_ADDR+0x1000), (uint16_t)128);


    uint8_t *tcm_src_addr = NPU_TCM_ADDR + 0x0000;
    uint8_t dst_sram_addr[512];
    uint8_t dst_sram_addr0[512];
    for(int i=0; i<1024; i++)
    {
        tcm_src_addr[i] = i;
    }
    store_tcm_to_sram((uint32_t)tcm_src_addr, (uint32_t)dst_sram_addr, (uint16_t)128); /* TCM搬移到SRAM */
    check_mem((uint32_t)tcm_src_addr, (uint32_t)dst_sram_addr, (uint16_t)128);

    store_tcm_to_sram((uint32_t)tcm_src_addr, (uint32_t)dst_sram_addr0, (uint16_t)128); /* TCM搬移到SRAM */
    check_mem((uint32_t)tcm_src_addr, (uint32_t)dst_sram_addr0, (uint16_t)128);

    uint8_t src_sram_addr[128];
    for(int i=0; i<128; i++)
    {
        src_sram_addr[i] = i;
    }
    load_model_from_sram_to_wt_buf((uint32_t)src_sram_addr, 0x1000, CI_NPU_W_BUFFER_INDEX_A, (uint16_t)128); /* sram搬移数据到A buffer */
    wait_load_wtbuf_done();
    check_mem((uint32_t)src_sram_addr, (uint32_t)((uint32_t)WT_A_BUF_ADDR+0x1000), (uint16_t)128);

    load_model_from_sram_to_wt_buf((uint32_t)src_sram_addr, 0x1500, CI_NPU_W_BUFFER_INDEX_B, (uint16_t)128); /* sram搬移数据到B buffer */
    wait_load_wtbuf_done();
    check_mem((uint32_t)src_sram_addr, (uint32_t)((uint32_t)WT_B_BUF_ADDR+0x1500), (uint16_t)128);


    load_fe_from_sram_to_tcm((uint32_t)src_sram_addr, (uint32_t)(tcm_src_addr+0x2000), (uint16_t)128); /* sram搬移数据到TCM */
    check_mem((uint32_t)src_sram_addr, (uint32_t)((uint32_t)tcm_src_addr+0x2000), (uint16_t)128);
    load_fe_from_sram_to_tcm((uint32_t)src_sram_addr, (uint32_t)(tcm_src_addr+0x1500), (uint16_t)128); /* sram搬移数据到TCM */
    check_mem((uint32_t)src_sram_addr, (uint32_t)((uint32_t)tcm_src_addr+0x1500), (uint16_t)128);

    mov_tcm_to_tcm((uint32_t)(tcm_src_addr+0x1000), (uint32_t)(tcm_src_addr+0x0000), (uint16_t)128); /* TCM内部进行搬移 */
    check_mem((uint32_t)(tcm_src_addr+0x1000), (uint32_t)((uint32_t)tcm_src_addr+0x0000), (uint16_t)128);

    /* 4bit解压缩 */
    decompress_4bit_model((uint32_t)flash_src_addr,
                          0x100, 
                          CI_NPU_W_BUFFER_INDEX_A, 
                          12,
                          60,
                          false,
                          NULL);
    wait_load_wtbuf_done();
    cpu_4bit_decompress0((uint32_t)flash_src_addr,
                          0x1fff6000, 
                          60,
                          12,
                          false,
                          0x100, 
                          NULL);

    decompress_4bit_model((uint32_t)src_sram_addr,
                          0x400, 
                          CI_NPU_W_BUFFER_INDEX_B, 
                          12,
                          60,
                          false,
                          NULL);
    wait_load_wtbuf_done();
    cpu_4bit_decompress0((uint32_t)src_sram_addr,
                          0x1fff4000, 
                          60,
                          12,
                          false,
                          0x400, 
                          NULL);

    int8_t lut[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 
                      0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
    for(int i=0; i<128; i++)
    {
        src_sram_addr[i] = i%16;
    }
    decompress_4bit_model((uint32_t)src_sram_addr,
                          0x400, 
                          CI_NPU_W_BUFFER_INDEX_B, 
                          12,
                          60,
                          true,
                          (uint32_t)(lut));
    wait_load_wtbuf_done();
    cpu_4bit_decompress0((uint32_t)src_sram_addr,
                          0x1fff4000, 
                          60,
                          12,
                          true,
                          0x400, 
                          (uint32_t)(lut));
}


/* mac运算测试 */
void mac_test(bool block_en)
{
    /* mac运算参数定义，初始化 */
    uint32_t wtcm_addr = WT_A_BUF_ADDR + 0x1000;
    uint32_t xtcm_addr = NPU_TCM_ADDR + 0x2000;
    uint32_t otcm_addr = xtcm_addr + 0x1000;
    uint16_t vx_length = 24 * 2 + 4 * 2 + 4 + 4; /* 2段数据的每段数据，有bias和relu */
    uint16_t vo_length = 2; /* 2个结果输出 */
    uint16_t plen = 24;
    bool bias_en = true;
    bool relu_en = true;
    ci_npu_op_is_signed_t w_signed = CI_NPU_OP_SIGNED;
    ci_npu_op_is_signed_t x_signed = CI_NPU_OP_SIGNED;

    /* data */
    int8_t x_val[] = {/* 数据段0 */
                      -1, -1, -1, -1, -1, -1, -1, -1,
                      -1, -1, -1, -1, -1, -1, -1, -1,
                      -1, -1, -1, -1, -1, -1, -1, -1,   
                      0x00, 0x00, 0x80, 0x3F,  /* 数据段0的dqt */
                      
                      /* 数据段1 */
                      2, 2, 2, 2, 2, 2, 2, 2,
                      2, 2, 2, 2, 2, 2, 2, 2,
                      2, 2, 2, 2, 2, 2, 2, 2,       
                      0x00, 0x00, 0x80, 0x3F /* 数据段1的dqt */ };
    memcpy((void *)(xtcm_addr), (void *)x_val, (plen+4)*2);

    /* wt */
    int8_t w_val[] =  {/* 计算结果0的权重，对应权重段 */
                       2, 2, 2, 2, 2, 2, 2, 2,
                       2, 2, 2, 2, 2, 2, 2, 2,
                       2, 2, 2, 2, 2, 2, 2, 2, 
                       0x00, 0x00, 0x80, 0x3F, /* 权重段0的dqt */
                       4, 4, 4, 4, 4, 4, 4, 4,
                       4, 4, 4, 4, 4, 4, 4, 4,
                       4, 4, 4, 4, 4, 4, 4, 4, 
                       0x00, 0x00, 0x80, 0x3F, /* 权重段1的dqt */
                       0x00, 0x00, 0x80, 0x3F, /* 计算结果0的权重的bias */
                       0x00, 0x00, 0x80, 0x3F, /* 计算结果0的权重的relu */

                       /* 计算结果1的权重 */
                       8, 8, 8, 8, 8, 8, 8, 8,
                       8, 8, 8, 8, 8, 8, 8, 8,
                       8, 8, 8, 8, 8, 8, 8, 8, 
                       0x00, 0x00, 0x80, 0x3F, /* 权重段0的dqt */
                       10, 10, 10, 10, 10, 10, 10, 10,
                       10, 10, 10, 10, 10, 10, 10, 10,
                       10, 10, 10, 10, 10, 10, 10, 10, 
                       0x00, 0x00, 0x80, 0x3F, /* 权重段1的dqt */
                       0x00, 0x00, 0x80, 0x3F, /* 计算结果0的权重的bias */
                       0x00, 0x00, 0x80, 0x3F, /* 计算结果0的权重的relu */}; 
    memcpy((void *)(wtcm_addr), (void *)w_val, (((plen+4)*2)+4+4)*2);

    mat_mul_vec_i8x8_acc(wtcm_addr,
                         xtcm_addr,
                         otcm_addr,
                         vx_length,
                         vo_length,
                         plen,
                         bias_en,
                         relu_en,
                         w_signed,
                         x_signed);


    /* data */
    int16_t x_val0[] = {/* 数据段0 */
                       -2, -2, -2, -2, -2, -2, -2, -2,
                       -2, -2, -2, -2, -2, -2, -2, -2,
                       -2, -2, -2, -2, -2, -2, -2, -2,   
                       0x0000, 0x3F80,  /* 数据段0的dqt */
                       0x0000, 0x0000,  /* 数据段0的占位dqt，任意值均可 */
                       
                       /* 数据段1 */
                       2, 2, 2, 2, 2, 2, 2, 2,
                       2, 2, 2, 2, 2, 2, 2, 2,
                       2, 2, 2, 2, 2, 2, 2, 2,       
                       0x0000, 0x3F80, /* 数据段1的dqt */
                       0x0000, 0x0000  /* 数据段1的占位dqt，任意值均可 */ };
    memcpy((void *)(xtcm_addr), (void *)x_val0, (plen+4)*2*2);

    mat_mul_vec_i8x16_acc(wtcm_addr,
                          xtcm_addr,
                          otcm_addr,
                          vx_length,
                          vo_length,
                          plen,
                          bias_en,
                          relu_en,
                          w_signed,
                          x_signed);
}

extern int8_t sram0_addr[];
extern int8_t sram1_addr[];
extern int8_t sram2_addr[];
extern int8_t model_addr[];
/* cnn一维卷积实现测试：不跳帧 */
void normal_cnn_test(void)
{
    /* 卷积参数配置 */
    const uint32_t in_ch = 24; /**< 输入通道数 */
    const uint32_t in_dim = 5; /**< 输入维度 */
    const uint32_t out_ch = 2; /**< 输出通道数 */
    // const uint32_t out_dim = 2; /**< 输出维度,由输入维度与跳帧计算获取 */
    const uint32_t skip_num = 0; /**< 跳帧数 */
    const bool w_sign = true; /**< 权重是否有符号，必须带符号 */
    const bool x_sign = true; /**< 特征是否有符号，必须带符号 */
    const bool is_pad = true; /**< 是否填充 */
    const bool pw_wr_sram_disable = false; /**< 计算结果写入sram还是tcm */
    const bool max_wr_sram_en = true; /**< 计算结果写入sram还是csr */
    const uint32_t cnn_wrap_cnt = 2; /**< 一次wrap运算输出的结果个数 */
    const uint32_t slice_num = 5; /**< 滑动卷积计算次数 */

    const int8_t *frame0_addr = (int8_t *)sram0_addr; /**< 前一帧的地址 */ 
    const int8_t *frame1_addr = (int8_t *)sram1_addr; /**< 当前帧的地址 */
    const int8_t *frame2_addr = (int8_t *)sram2_addr; /**< 后一帧的地址 */

    const int8_t *wt_buf_addr = (int8_t *)(WT_A_BUF_ADDR + 0x0000); /**< 权重地址，固定A buffer */
    float max_val_addr[30] = {0}; /**< 存放一次wrap的结果中的最大值的sram地址 */
    const int8_t *max_rslt_addr = (int8_t *)(max_val_addr); /**< 无用，修改为sram中 */
    // const int8_t *max_val_addr = (int8_t *)(NPU_TCM_ADDR + 0x0500); /**< 最大值存放地址 */
    const int8_t *tcm_base_addr = (int8_t *)(NPU_TCM_ADDR + 0x1000); /**< 数据重组后的存放地址,即当前划窗计算的数据排布 */
    const int8_t *tcm_dst_addr = (int8_t *)(NPU_TCM_ADDR + 0x1500); /**< 一次wrap计算结果存放地址，此地址下一次wrap时被覆盖 */

    float sram_addr[30] = {0}; /**< 存放cnn结果sram地址 */
    const float *rslt_sram_addr = (float *)sram_addr;


#if 0 /* 测试寄存器与指令 */
    /* 参数配置进寄存器 */
    uint32_t reg_data = 0x0;
    reg_data = (x_sign << 1) | (w_sign << 0);
    npu_csr_write(NPU_REG_SIGN_BIT, reg_data); /**< 权重与数据符号位配置 */
    reg_data = max_rslt_addr;
    npu_csr_write(NPU_REG_PACK_WRAP_BASE_ADDR, reg_data); /**< CNN每次运算得到的最大值地址配置，当max_wr_sram_en为true时，才会把每次wrap运算的最大值放在此处 */

    npu_csr_write(NPU_REG_RD_WBUF_IDX, NPU_W_BUFFER_A); /**< A buffer作为权重地址配置 */
    reg_data = (((24+4)*9)+4+4)*2;
    memcpy((void *)wt_buf_addr, (void *)model_addr, reg_data); /* 模型搬移到A buffer中 */

    reg_data = frame0_addr;
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR0, reg_data); /**< 前一帧的地址配置 */
    reg_data = frame1_addr;
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR1, reg_data); /**< 当前帧的地址配置 */
    reg_data = frame2_addr;
    npu_csr_write(NPU_REG_CNN_SRAM_ADDR2, reg_data); /**< 后一帧的地址配置 */

    reg_data = rslt_sram_addr;
    npu_csr_write(NPU_REG_CNN_SRAM_RSLT_ADDR, reg_data); /**< cnn指令 sram结果存放地址配置，当pw_wr_sram_disable配置为false才有效 */

    reg_data = (is_pad << 16) | (skip_num << 8) | (in_ch);
    npu_csr_write(NPU_REG_CNN_CFG, reg_data); /**< cnn 配置寄存器配置 */

    npu_csr_write(NPU_REG_PACK_BAIS_EN, true); /**< cnn bias配置 */
    npu_csr_write(NPU_REG_PACK_RELU_EN, true); /**< cnn relu配置 */
    reg_data = ((cnn_wrap_cnt-1) << 16) | (1 << 8) | 0x1;
    npu_csr_write(NPU_REG_PACK_CFG, reg_data); /**< pack 配置寄存器配置 */

    /* 指令执行 */
    NPU_NAME_cnn_cmpt_full((uint16_t)slice_num,
                           (uint16_t)wt_buf_addr,
                           (uint16_t)tcm_dst_addr,
                           (uint16_t)tcm_base_addr,
                           (uint16_t)(cnn_wrap_cnt-1),
                           pw_wr_sram_disable,
                           max_wr_sram_en);

    while(NPU_NAME_chk() & 0x1); /* pad0，维度0，维度1 */

    NPU_NAME_cnn_continue();
    while(NPU_NAME_chk() & 0x1); /* 维度0，维度1，维度2 */
    
    NPU_NAME_cnn_continue();
    while(NPU_NAME_chk() & 0x1); /* 维度1，维度2，维度3 */
    
    NPU_NAME_cnn_continue();
    while(NPU_NAME_chk() & 0x1); /* 维度3，维度4，维度5 */
    
    NPU_NAME_cnn_continue();
    while(NPU_NAME_chk() & 0x1); /* 维度4，维度5，pad0 */
#else /* 测试实现接口 */ 
    uint32_t reg_data = 0x0;
    reg_data = (((24+4)*9)+4+4)*2;
    memcpy((void *)wt_buf_addr, (void *)model_addr, reg_data); /* 模型搬移到A buffer中 */

    normal_cnn(frame0_addr,
               frame1_addr,
               frame2_addr,
               wt_buf_addr,
               in_ch,
               in_dim,
               out_ch,
               skip_num,
               tcm_base_addr,
               rslt_sram_addr,
               max_rslt_addr,
               160);
#endif
}


extern void NPU_IRQHandler_tmp(void);


void bai_test_main(void)
{
    ci13lc_npu_init();
    __eclic_irq_set_vector(NPU_IRQn, (int32_t)NPU_IRQHandler_tmp);

    operator_test(false);
    // operator_test(true); /* block_en已删除 */
    data_move_test();
    mac_test(false);
    // mac_test(true); /* block_en已删除 */
    normal_cnn_test();
}

void NPU_IRQHandler_tmp(void)
{
    uint32_t res_int = npu_csr_rd(NPU_REG_INTSTATUS);
	if(res_int & (1 << NPU_IRQ_LOAD_W_DONE))
	{
        load_wtbuf_done_flag = true;
        npu_csr_wr(NPU_REG_INTCLR, 1 << NPU_IRQ_LOAD_W_DONE);
    }
}

int8_t sram0_addr[] = {
    /* 维度0:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x00,0x00,0x80,0x3e,
    
    /* 维度1:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x00,0x3f,
    
    /* 维度2:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
           
    /* 维度3:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0x00,0x00,0x80,0x3f,
    
    /* 维度4:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x80,0x3e,
        
    /* 维度5:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
};

int8_t sram1_addr[] = {
    /* 维度0:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x00,0x00,0x80,0x3e,
    
    /* 维度1:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x00,0x3f,
    
    /* 维度2:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
           
    /* 维度3:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0x00,0x00,0x80,0x3f,
    
    /* 维度4:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x80,0x3e,
    
    /* 维度5:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
};

int8_t sram2_addr[] = {
    /* 维度0:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x00,0x00,0x80,0x3e,
    
    /* 维度1:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x00,0x3f,
    
    /* 维度2:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
           
    /* 维度3:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0x00,0x00,0x80,0x3f,
    
    /* 维度4:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0x00,0x00,0x80,0x3e,
    
    /* 维度5:
    通道号：0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前维度的dqt| */
           3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0x00,0x00,0x40,0x3f,
};

/* 卷积核为3x3大小，[x,y]对x行y列 */
int8_t model_addr[] = {
    /* 输出通道0 */
    /* 卷积核[0,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0xcc,0x3d,
    /* 卷积核[0,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0x4c,0x3e,
    /* 卷积核[0,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x9a,0x99,0x99,0x3e,
    /* 卷积核[1,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0xcc,0x3e,
    /* 卷积核[1,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x00,0x00,0x00,0x3f,
    /* 卷积核[1,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x9a,0x99,0x19,0x3f,
    /* 卷积核[2,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x33,0x33,0x33,0x3f,
    /* 卷积核[2,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0x4c,0x3f,
    /* 卷积核[2,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x66,0x66,0x66,0x3f,
    /* 输出通道的bias、relu */
    0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,

    /* 输出通道1 */
    /* 卷积核[0,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0xcc,0x3d,
    /* 卷积核[0,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0x4c,0x3e,
    /* 卷积核[0,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x9a,0x99,0x99,0x3e,
    /* 卷积核[1,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0xcc,0x3e,
    /* 卷积核[1,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x00,0x00,0x00,0x3f,
    /* 卷积核[1,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x9a,0x99,0x19,0x3f,
    /* 卷积核[2,0]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x33,0x33,0x33,0x3f,
    /* 卷积核[2,1]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0xcd,0xcc,0x4c,0x3f,
    /* 卷积核[2,2]：
    每个输入通道权重: 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|当前权重的dqt| */
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0x66,0x66,0x66,0x3f,
    /* 输出通道的bias、relu */
    0x00,0x00,0x00,0x40,
    0x00,0x00,0x00,0x00,
};







// #endif