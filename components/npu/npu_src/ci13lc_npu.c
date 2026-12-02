#include "ci13lc_npu_instr.h"
#include "ci13lc_npu.h"
#include "ci_system.h"
#include "ci_core_eclic.h"
#include "ci_assert.h"
#include "NN_memmap.h"
#include <string.h>
#include "sdk_default_config.h"
#include "romlib_api.h"
#include "ci_log.h"
#include "npu_csr.h"
#include "ci_scu.h"
#include "ci_npu_base_instr_ls.h"


#if ASSERT_OPEN_PRINT
#define NPUC_CI_ASSERT(x,msg)                                                                                                    \
    if( ( x ) == 0 )                                                                                                        \
    {                                                                                                                       \
        ci_logassert(LOG_CINN, "%s",msg);                                                                                                   \
        ci_logassert(LOG_CINN, "NPUC Line:%d\n",__LINE__);                                                                                   \
        while(1)  asm volatile ("ebreak");                                                                                  \
    }
#else
#define NPUC_CI_ASSERT(x,msg)                                                                                                    \
    if( ( x ) == 0 )                                                                                                        \
    {                                                                                                                       \
        while(1)  asm volatile ("ebreak");                                                                                  \
    }
#endif


// void npu_init(void)
// {
//     scu_set_device_gate(HAL_NPU_BASE,ENABLE);
//     scu_set_device_reset(HAL_NPU_BASE);
//     scu_set_device_reset_release(HAL_NPU_BASE);

//     //开启NPU所有中断
//     uint32_t reg_data = NPU_IRQ_ALL;
//     reg_data &= ~(1 << NPU_IRQ_CNN_CAL_DONE);
//     npu_csr_wr(NPU_REG_INTEN,reg_data);
// 	eclic_irq_enable(NPU_IRQn);

//     //配置模型和数据类型都为有符号
//     npu_csr_wr(NPU_REG_SIGN_BIT,3);

//     //按浮点输出结果
//     npu_csr_wr(NPU_REG_RSLT_FLOAT_EN,1);

//     //8 half word x 8 byte MAC运算分段打包指令使能
//     npu_csr_wr(NPU_REG_PACK_8H8B_EN,1);

//     // load w时，时候使能offset功能
//     npu_csr_wr(NPU_REG_W_TCM_DISABLE,1<<16);
    
//     //初始化CNN寄存器状态
//     npu_csr_wr(NPU_REG_CNN_STATUS,0x1000000); 
// }


/**
 * @brief 当前NPU的w有符号还是无符号
 * 
 * @param is_signed 
 */
void npu_operate_w_signed_ctr(ci_npu_op_is_signed_t is_signed)
{
    uint32_t tmp = npu_csr_rd(NPU_REG_SIGN_BIT);
    tmp &= ~(0x1 << 0);
    tmp |= is_signed << 0;
    npu_csr_wr(NPU_REG_SIGN_BIT,tmp);
}


/**
 * @brief 当前NPU的输入向量有符号还是无符号
 * 
 * @param is_signed 
 */
void npu_operate_x_signed_ctr(ci_npu_op_is_signed_t is_signed)
{
    uint32_t tmp = npu_csr_rd(NPU_REG_SIGN_BIT);
    tmp &= ~(0x1 << 1);
    tmp |= is_signed << 1;
    npu_csr_wr(NPU_REG_SIGN_BIT,tmp);
}


// #pragma GCC optimize("O0")
void npu_memcpy_block(void* dst,void* src,uint32_t size)
{
    uint32_t src_addr = (uint32_t)src;
    uint32_t dst_addr = (uint32_t)dst;
    uint32_t src_end_addr = src_addr + size;
    uint32_t dst_end_addr = dst_addr + size;

    if((size % 4 != 0) || (src_addr % 4 != 0) || (dst_addr % 4 != 0) || (src_addr >= 0x20000000) || (dst_addr >= 0x20000000))
    {
        memcpy(dst,src,size);
        return;
    }

    if( (src_end_addr < NN_TCM_START_ADDR) && (dst_addr > NN_TCM_START_ADDR) )
    {
        npu_load_block((uint16_t)((uint32_t)dst & 0x0000ffff),(uint32_t)src_addr,size);
    }
    else if( (src_addr > NN_TCM_START_ADDR) && (dst_end_addr < NN_TCM_START_ADDR) )
    {
        npu_store_block((uint32_t)dst_addr,(uint16_t)src_addr,size);
    }
    else if((src_addr >= NN_TCM_START_ADDR) && (dst_addr >= NN_TCM_START_ADDR))
    {
        npu_tcm_move_block((uint16_t)dst_addr,(uint16_t)src_addr,size); 
    }
    else
    {
        memcpy((void*)dst,(void*)src,size);
    }
}


void npu_memcpy(void* dst,void* src,uint32_t size)
{
    uint32_t src_addr = (uint32_t)src;
    uint32_t dst_addr = (uint32_t)dst;
    uint32_t src_end_addr = src_addr + size;
    uint32_t dst_end_addr = dst_addr + size;

    if((size % 4 != 0) || (src_addr % 4 != 0) || (dst_addr % 4 != 0) || (src_addr >= 0x20000000) || (dst_addr >= 0x20000000))
    {
        memcpy(dst,src,size);
        return;
    }
    
    if( (src_end_addr < NN_TCM_START_ADDR) && (dst_addr > NN_TCM_START_ADDR) )
    {
        npu_load((uint16_t)(dst_addr & 0x0000ffff),(uint32_t)src_addr,size);
    }
    else if( (src_addr > NN_TCM_START_ADDR) && (dst_end_addr < NN_TCM_START_ADDR) )
    {
        npu_store(dst_addr,(uint16_t)(src_addr & 0x0000ffff),size);
    }
    else if((src_addr >= NN_TCM_START_ADDR) && (dst_addr >= NN_TCM_START_ADDR))
    {
        npu_tcm_move((uint16_t)(dst_addr & 0x0000ffff),(uint16_t)(src_addr & 0x0000ffff),size); 
    }
    else
    {
        memcpy((void*)dst,(void*)src,size);
    }
}


int npu_memcpy_chk(void* dst,void* src,uint32_t size)
{
    uint32_t src_addr = (uint32_t)src;
    uint32_t dst_addr = (uint32_t)dst;
    uint32_t src_end_addr = src_addr + size;
    uint32_t dst_end_addr = dst_addr + size;

    if((size % 4 != 0) || (src_addr % 4 != 0) || (dst_addr % 4 != 0) || (src_addr >= 0x20000000) || (dst_addr >= 0x20000000))
    {
        memcpy(dst,src,size);
        return 0;
    }
    int ret = 1;
    if( (src_end_addr < NN_TCM_START_ADDR) && (dst_addr > NN_TCM_START_ADDR) )
    {
        npu_load((uint16_t)(dst_addr & 0x0000ffff),(uint32_t)src_addr,size);
    }
    else if( (src_addr > NN_TCM_START_ADDR) && (dst_end_addr < NN_TCM_START_ADDR) )
    {
        npu_store(dst_addr,(uint16_t)(src_addr & 0x0000ffff),size);
        ret = 2;
    }
    else if((src_addr >= NN_TCM_START_ADDR) && (dst_addr >= NN_TCM_START_ADDR))
    {
        npu_tcm_move((uint16_t)(dst_addr & 0x0000ffff),(uint16_t)(src_addr & 0x0000ffff),size); 
        ret = 3;
    }
    else
    {
        memcpy((void*)dst,(void*)src,size);
        ret = 4;
    }
    return ret;
}


static uint32_t cinn_compute_buffer_addr = NN_TCM_START_ADDR;
static uint32_t npu_tcm_used_space = 0;
uint32_t tcm_buffer_alloc(uint16_t size)//TCM内部内存分配
{
    if((size % 4) != 0)//必须按word对齐
    {
        size = (size/4 + 1) * 4;
    }
    npu_tcm_used_space += size;
    if(npu_tcm_used_space > NN_MEM_MAP_SIZE)
    {
        NPUC_CI_ASSERT(0,"tcm alloc err\n");
    }
    uint32_t addr = cinn_compute_buffer_addr;
    cinn_compute_buffer_addr += size;
    return addr;
}



/**
 * @brief 从查找表获取输出个数
 * 
 * @param lut_addr 查找表的位置
 * @param num 需要检查多少个点的输出在查找表中
 * @return uint32_t 需要输出的个数
 */
#if 0   //被硬件替换
uint32_t get_output_num_from_lut(uint32_t lut_addr,uint32_t num)
{
    uint32_t out_num = 0;
    uint32_t* lut_p = (uint32_t*)lut_addr;
	uint16_t word_num = num/32;
	int rev_num = 0;//还有多少个bit没有检查
	rev_num = num%32;
    for(int i=0;i<word_num;i++)
    {
        for(int j=0;j<32;j++)
        {
            if( (lut_p[i] >> j) & 0x1 )
            {
                out_num++;
            }
        }
    }
	if(rev_num)
	{//余下的不足32个bit的word
		for(int j=0;j<rev_num;j++)
        {
            if( (lut_p[word_num] << j) & 0x80000000 )
            {
                out_num++;
            }
        }
	}
    return out_num;
}
#endif


/**
 * @brief gate打开 + bias_gate打开 + dynamic_relu打开：OK，但cnt需减1
 *        gate打开 + bias_gate打开 + dynamic_relu关闭：OK，但cnt需减1
 *        不支持bias和relu都没有的情况，实在需要请至少补位bias
 * @param dst_addr 
 * @param cnt 
 * @param gate 
 * @param bias_gate 
 * @param dynamic_relu 
 */
void npu_pack_wrap_config(uint16_t dst_addr,uint16_t cnt,bool gate,bool bias_gate,bool dynamic_relu)
{
    uint32_t regdata = 0;
    regdata = 1 | (cnt << 16) | (1 << 8);
    npu_csr_wr(NPU_REG_PACK_RELU_EN,dynamic_relu);
    npu_csr_wr(NPU_REG_PACK_BAIS_EN,bias_gate);
    npu_csr_wr(NPU_REG_PACK_CFG,regdata);
    npu_csr_wr(NPU_REG_WRAP_OFFSET,dst_addr - NPU_OFFSET_ADDR);
}


/**
 * @brief 有符号的量化的批处理操作(不带上下限的量化)
 * 
 * @param size 需要操作的数的个数(size:1-256)
 * @param src 源地址（需在SYSRAM里面）
 * @param dst 输出地址（需在TCM内部）（TCM绝对地址）                
 * @param dqt 量化使用的dqt（比如127/max）
 * @param out_mode 输出类型 0:8bit 1:16bit 只有这两种
 */
void npu_batch_normal_quant_block(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode)
{
    NPUC_CI_ASSERT(((size <= 2047)&&(size > 0)),"size err\n"); 
    npu_csr_wr(NPU_REG_BATCH_RELU_SHORT_EN,out_mode); //选择量化输出为8bit或16bit
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_EN,0);//relu下限使能
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_EN,0);//relu上线使能
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_VAL,0);//relu上限配置
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,0);//relu下限配置

    uint32_t tmp = *(uint32_t*)(&dqt);
    npu_csr_wr(NPU_REG_BATCH_ACTV_DQT_VAL,tmp);
    
    npu_batch_quant_none_block(dst,src,size);
}

// void npu_batch_normal_quant(uint32_t dst,uint32_t src,uint16_t size,float dqt,ci_npu_batch_out_mode_t out_mode)
// {
//     NPUC_CI_ASSERT(((size <= 2047)&&(size > 0)),"size err\n"); 
//     npu_csr_wr(NPU_REG_BATCH_RELU_SHORT_EN,out_mode); //选择量化输出为8bit或16bit
//     npu_csr_wr(NPU_REG_BATCH_RELU_MIN_EN,0);//relu下限使能
//     npu_csr_wr(NPU_REG_BATCH_RELU_MAX_EN,0);//relu上线使能
//     npu_csr_wr(NPU_REG_BATCH_RELU_MAX_VAL,0);//relu上限配置
//     npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,0);//relu下限配置

//     uint32_t tmp = *(uint32_t*)(&dqt);
//     npu_csr_wr(NPU_REG_BATCH_ACTV_DQT_VAL,tmp);
    
//     npu_batch_quant_none(dst,src,size);
// }

/**
 * @brief 有符号的量化的批处理操作(带有relu上下限的量化)
 * 
 * @param size 需要操作的数的个数(size:1-256)
 * @param src 源地址（需在SYSRAM里面）
 * @param dst 输出地址（需在TCM内部）（TCM绝对地址）                 
 * @param dqt 量化使用的dqt（比如127/max）
 * @param out_mode 输出类型 0:8bit 1:16bit 只有这两种
 */
void npu_batch_relu_quant_block(uint32_t dst,uint32_t src,uint16_t size,
                                float dqt,float max_val,float min_val,
                                ci_npu_batch_out_mode_t out_mode)
{
    NPUC_CI_ASSERT(((size <= 2047)&&(size > 0)),"size err\n"); 
    uint32_t reg_data = *(uint32_t*)(&dqt);
    npu_csr_wr(NPU_REG_BATCH_ACTV_DQT_VAL,reg_data);
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_EN,1);//relu上限使能
    reg_data = *(uint32_t*)(&max_val);
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_VAL,reg_data);//relu上限配置
    npu_csr_wr(NPU_REG_BATCH_RELU_SHORT_EN,out_mode); //选择量化输出为8bit或16bit
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_EN,1);//relu下限使能
    reg_data = *(uint32_t*)(&min_val);
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,reg_data);//relu下限配置
    
    npu_batch_quant_relu_block(dst,src,size);
}


void npu_batch_relu_quant(uint32_t dst,uint32_t src,uint16_t size,
                            float dqt,float max_val,float min_val,
                            ci_npu_batch_out_mode_t out_mode)
{
    NPUC_CI_ASSERT(((size <= 2047)&&(size > 0)),"size err\n"); 
    uint32_t reg_data = *(uint32_t*)(&dqt);
    npu_csr_wr(NPU_REG_BATCH_ACTV_DQT_VAL,reg_data);
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_EN,1);//relu上限使能
    reg_data = *(uint32_t*)(&max_val);
    npu_csr_wr(NPU_REG_BATCH_RELU_MAX_VAL,reg_data);//relu上限配置
    npu_csr_wr(NPU_REG_BATCH_RELU_SHORT_EN,out_mode); //选择量化输出为8bit或16bit
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_EN,1);//relu下限使能
    reg_data = *(uint32_t*)(&min_val);
    npu_csr_wr(NPU_REG_BATCH_RELU_MIN_VAL,reg_data);//relu下限配置
    
    npu_batch_quant_relu(dst,src,size);
}


/**
 * @brief 初始化4bit 解压缩之后查找表
 * 
 * @param lut_en 查找表使能，不使能默认按照符号位扩展
 * @param lut_addr 查找表地址（查找表为16个int8数据）
 */
void npu_4bit_lut_init(uint8_t lut_en,uint32_t lut_addr)
{
	uint32_t* lut_word = (uint32_t*)lut_addr;
	if(lut_en)
	{
		npu_csr_wr(NPU_REG_4BIT_LUT0,lut_word[0]);
		npu_csr_wr(NPU_REG_4BIT_LUT1,lut_word[1]);
		npu_csr_wr(NPU_REG_4BIT_LUT2,lut_word[2]);
		npu_csr_wr(NPU_REG_4BIT_LUT3,lut_word[3]);
	}
}

/**
 * @brief int 4bit 模型解压缩至int 8bit模型
 * 
 * 解压格式：将一个点的int4数据解压至int8数据，其中的dqt和bais保持不变
 * 输入数据格式X为int4(n个数),dqt/bais为float: X1..X2................Xn..dqt1..bais1
 * 输出数据格式Y为int8（2n个数）,dqt/bais为float: Y11..Y12..Y21..Y22...........Yn1..Yn2..dqt1..bais1
 * 
 * @param src_addr 输入数据的地址
 * @param des_addr 输出数据的地址（W_A_BUFFER_ADDR/W_B_BUFFER_ADDR）
 * @param length 解压缩的数据的总长度(byte) （需要小于W_BUFFER_SIZE）
 * @param plength  每一点数据有效数据的长度（byte）（需要4字节对齐） （不包含dqt(word)和bais(word)）
 * @param lut_en 查找表使能（输入数据为无符号4bit时必须使能）
 * @param des_offset 输出地址偏移
 */
void npu_4bit_decompress(uint32_t src_addr,uint32_t des_addr,uint32_t length,uint8_t p_length,
					bool lut_en,uint32_t des_offset)
{
	if(W_BUFFER_SIZE < (length+des_offset))
	{
		CI_ASSERT(0,"\n");
	}

    CI_ASSERT(!(p_length % 4),"\n");

    CI_ASSERT(!(des_offset % 4),"\n");

	uint8_t w_idx = 0;
	
	npu_csr_wr(NPU_REG_LDM_4BIT_OFFSET_ADDR,des_offset);

	if(W_A_BUFFER_ADDR == des_addr)
	{
		w_idx = 0;
	}
	else if(W_B_BUFFER_ADDR == des_addr)
	{
		w_idx = 1;
	}
	else
	{
		CI_ASSERT(0,"\n");
	}

	is_ldm_4bit_lut(src_addr,w_idx,length,p_length,lut_en);	
}

/**
 * @brief npu buf读写上锁
 * 
 * @param tcm_dis 0：tcm 不锁  1：tcm 上锁
 * @param w_dis 0：wbuf 不锁  1：wbuf 上锁
 */
void npu_buffer_wr_ctr(bool tcm_dis,bool w_dis)
{
    uint32_t reg_data = npu_csr_rd(NPU_REG_W_TCM_DISABLE);
    reg_data &= ~((1 << 24) | (1 << 8));
    reg_data |= ((tcm_dis << 24) | (w_dis << 8));
    npu_csr_wr(NPU_REG_W_TCM_DISABLE,reg_data);
}


/**
 * @brief 设置计算 npu_exp_sum/npu_vexp_sum 的初始值
 * 
 * 
 * @param value 
 */
void npu_set_exp_sum_value(float value)
{
    uint32_t reg_data = *(uint32_t*)(&value);
    npu_csr_wr(NPU_REG_EXP_SUM_INIT_VAL,reg_data);
}



/**
 * @brief CNN计算配置接口
 * 
 * @param addr x数据的3个地址(sram)
 * @param is_end_pad 末尾是否需要补一帧数据的0（前面是CNN指令默认补的）
 * @param skip_num 跳帧数
 * @param chnl_num 输入通道数
 * @param wrap_cnt 一次wrap计算的输出结果个数（配置为可以计算的输出通道数-1）
 * @param sram_addr cnn计算结果的地址(sram)（对应原来流程的tcm拷贝到sram的地址,也即是量化输入的地址）
 *                 （重要：这个buffer的大小是wr:wap_cnt*sizeof(float)*2） 
 */
void cnn_cmpt_csr_config(uint32_t* addr,bool is_end_pad,int skip_num,int chnl_num,uint16_t wrap_cnt,uint32_t sram_addr)
{
    npu_csr_wr(NPU_REG_CNN_SRAM_ADDR0,addr[0]);
    npu_csr_wr(NPU_REG_CNN_SRAM_ADDR1,addr[1]);
    npu_csr_wr(NPU_REG_CNN_SRAM_ADDR2,addr[2]);
    npu_csr_wr(NPU_REG_CNN_SRAM_RSLT_ADDR,sram_addr);

    uint32_t reg_data = (is_end_pad << 16) | (skip_num << 8) | (chnl_num);
    npu_csr_wr(NPU_REG_CNN_CFG,reg_data);

    reg_data = 1 | (wrap_cnt << 16) | (1 << 8);
    npu_csr_wr(NPU_REG_PACK_RELU_EN,1);
    npu_csr_wr(NPU_REG_PACK_BAIS_EN,1);
    npu_csr_wr(NPU_REG_PACK_CFG,reg_data);
}


//获取所有nb指令下的返回值（浮点）
/**
 * @brief 获取cnn一次计算wrap的结果的最大值
 * 
 * @return float 
 */
// float get_cnn_one_wrap_max(void)
// {
//     float ret;
//     uint32_t reg_data = npu_csr_rd(NPU_REG_NB_INSTR_RSLT_VAL);
//     ret = *(float*)&reg_data;
//     return ret;
// }


static uint32_t rslt_reg_value;
void npu_back_up_rslt_reg(void)
{   
    rslt_reg_value = npu_csr_rd(NPU_REG_NB_INSTR_RSLT_VAL);
}


void npu_chk_rslt_reg(void)
{
    npu_chk();
    uint32_t reg_data = npu_csr_rd(NPU_REG_NB_INSTR_RSLT_VAL);
    CI_ASSERT(rslt_reg_value == reg_data,"\n");
}


/**
 * @brief 从查找表获取NN输出层真正输出的点数
 * 
 * @param p 查找表位置
 * @param size 查找表打下
 * @return uint32_t 真实输出点数
 */
uint32_t get_real_out_num_from_lut_table(uint32_t* p,uint32_t size)
{
    uint32_t real_out_num = 0;
    for(int i=0;i<size;i++)
    {
        uint32_t tmp = p[i];
        #if 0
        for(int j=0;j<32;j++)
        {
            if(tmp & 1)
            {
                real_out_num++;
            }
            tmp = tmp >> 1;
        }
        #else
        int num = get_valid_bit1_from_one_word(tmp);
        /*快0.5ms@60MHz,3700+个点*/
        real_out_num += num;
        #endif
    }
    return real_out_num;
}
