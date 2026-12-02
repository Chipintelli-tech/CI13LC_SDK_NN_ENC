#ifndef __NPU_CSR_H_
#define __NPU_CSR_H_


#include "ci_system.h"
#include "sdk_default_config.h"
#include "NN_memmap.h"
#include "ci_log.h"


#define NPU_IRQ_NUM  7
#define NUM_HEX_COV_TO_FLOAT_1(x) (*(float*)(&(x)))


typedef enum
{
    NPU_REG_INTSTATUS               = 0x00, /*NPU中断状态寄存器*/
    NPU_REG_INTEN                   = 0x01, /*NPU中断使能寄存器*/
    NPU_REG_INTCLR                  = 0x02, /*NPU中断清除寄存器*/
    NPU_REG_SIGN_BIT                = 0x03, /*向量计算符号位指示寄存器*/
    NPU_REG_RD_WBUF_IDX             = 0x04, /*NPU读模型Buffer指示*/
    /*CNN 及 wrap输出的SRAM地址*/
    NPU_REG_CNN_SRAM_RSLT_ADDR      = 0x05, /*cnn指令 sram结果存放地址*/
    NPU_REG_BATCH_ACTV_DQT_VAL     = 0x06, /*批处理激活时的归一化系数*/
    NPU_REG_RSLT_FLOAT_EN           = 0x07, /*结果是否按照浮点数输出*/
    NPU_REG_CNN_CFG                 = 0x08, /*cnn 配置寄存器*/
    NPU_REG_EXP_SUM_INIT_VAL        = 0x09, /*指数累加的初始值*/
    NPU_REG_INSTR_TIMEOUT_VAL       = 0x0a, /*指令执行超时寄存器*/
    NPU_REG_BATCH_RELU_MAX_EN       = 0x0b, /*Relu函数上限使能*/
    NPU_REG_BATCH_RELU_MAX_VAL      = 0x0c, /*Relu函数上限值*/
    NPU_REG_BATCH_RELU_SHORT_EN     = 0x0d, /*激活函数的结果short_en*/
    NPU_REG_BATCH_RELU_MIN_EN       = 0x0e, /*Relu函数下限使能*/
    NPU_REG_BATCH_RELU_MIN_VAL      = 0x0f, /*Relu函数下限值*/
    NPU_REG_LSFR_BYPASS_EN          = 0x10, /*LFSR模块旁路使能*/
    NPU_REG_LSFR_DIN_CLR            = 0x11, /*LFSR模块din_clr重置寄存器*/
    NPU_REG_LSFR_DIN_WEN_DONE       = 0x12, /*LFSR模块din_wen_done寄存器*/
    NPU_REG_CNN_SRAM_ADDR0          = 0x13, /*cnn sram数据地址0*/
    NPU_REG_CNN_SRAM_ADDR1          = 0x14, /*cnn sram数据地址1*/
    NPU_REG_CNN_SRAM_ADDR2          = 0x15, /*cnn sram数据地址2*/
    /*CNN将每次wrap的最大值存到SRAM的基地址*/
    NPU_REG_PACK_WRAP_BASE_ADDR     = 0x16, /*pack wrap结果基地址*/
    NPU_REG_PACK_8H8B_EN            = 0x17, /*8 half word x 8 byte 运算分段打包指令使能*/
    NPU_REG_NB_INSTR_RSLT_VAL       = 0x18, /*非阻塞指令结果寄存器*/
    NPU_REG_RESERVED0               = 0x19, /*保留*/
    NPU_REG_W_TCM_DISABLE           = 0x1a, /*wbuf tcm cpu禁止访问*/    
    NPU_REG_PACK_RELU_EN            = 0x1b, /*pack_relu使能寄存器*/
    NPU_REG_PACK_BAIS_EN            = 0x1c, /*pack_bias使能寄存器*/
    NPU_REG_PACK_CFG                = 0x1d, /*pack_cfg配置寄存器*/
    NPU_REG_WRAP_OFFSET             = 0x1e, /*csr_wrap_offset配置寄存器*/
    NPU_REG_CNN_STATUS              = 0x1f, /*cnn 状态寄存器*/
    NPU_REG_4BIT_LUT0               = 0x20, /*4bit模型加载查找表寄存器0*/
    NPU_REG_4BIT_LUT1               = 0x21, /*4bit模型加载查找表寄存器1*/
    NPU_REG_4BIT_LUT2               = 0x22, /*4bit模型加载查找表寄存器2*/
    NPU_REG_4BIT_LUT3               = 0x23, /*4bit模型加载查找表寄存器3*/
    NPU_REG_LDM_4BIT_OFFSET_ADDR    = 0x24, /*4bit模型加载偏移地址,16bit有效,word对齐*/
}npu_csr_t;

typedef enum
{
    NPU_IRQ_LOAD_W_DONE         = 0x00, /*权重搬运中断*/
    NPU_IRQ_TIMEOUT_ERR         = 0x01, /*执行超时中断*/
    NPU_IRQ_CNN_CAL_DONE        = 0x02, /*cnn指令完成中断*/
    NPU_IRQ_NICE_BUSY_ERR       = 0x03, /*npu处于非阻塞的状态下，有nice运算指令error中断*/
    NPU_IRQ_INSTR_ERR           = 0x04, /*检测到非法指令中断*/
    NPU_IRQ_EXP_OVERFLOW_ERR    = 0x05, /*exp计算超上限中断*/
    NPU_IRQ_LN_OVERFLOW_ERR     = 0x06, /*ln计算超上限中断*/   
    NPU_IRQ_ALL                 = 0xff,
}npu_irq_type_t;


typedef enum
{
    NPU_W_BUFFER_A = 0,
    NPU_W_BUFFER_B = 1,
}npu_w_buffer_num_t;

extern float get_cnn_one_wrap_max(void);

#endif