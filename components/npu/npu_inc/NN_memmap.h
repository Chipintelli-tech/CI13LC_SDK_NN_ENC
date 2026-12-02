/**
  ******************************************************************************
  * @文件    NN_memmap.h
  * @版本    V1.0.1
  * @日期    2019-3-15
  * @概要
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */ 

#ifndef _NN_MEMMAP_H
#define _NN_MEMMAP_H

#include <stdbool.h>
#include <stdint.h>


#define CINN_CINN2_USE_SAME_TMP_BUFFER  0

#define TCM_MAX_USE  0

#define WRAP_MIN_PLENGTH  16
#define WRAP_MAX_PLENGTH  508

#define W_A_BUFFER_ADDR       (0x1fff4000)
#define W_B_BUFFER_ADDR       (0x1fff6000)
  
#define W_BUFFER_SIZE         (8*1024)
  
#define NN_MAP_OFFSET_SIZE    (0*1024U)
#define NN_MAP_START_ADDR     (0x1fff0000 + NN_MAP_OFFSET_SIZE)//NPU的malloc的起始边界
#define NN_MEM_MAP_SIZE       (16*1024U - NN_MAP_OFFSET_SIZE)//NPU malloc的大小
#define NN_MAP_END_ADDR       (0x1fff8000)
  
#define NN_TCM_START_ADDR     (0x1fff0000)//NPU的TCM从哪个地址开始
#define NPU_OFFSET_ADDR	      (0x0000)
#define TCM_BUF_SZIE          (16*1024)
#define NN_TCM_END_ADDR       (NN_TCM_START_ADDR + TCM_BUF_SZIE)

#define NPU_MODEL_BUFFER_SIZE (8*1024)
#define NPU_MIN_SEG_NUM_8x8   (28)


#define MAX_NPU_FLOAT_TO_INT16_NUM  (2047)//每次float到int只能最多256个

void check_npu_malloc_is_right(int malloc_size,bool is_clear);

#define CI_NPU_CHECK_SRC_IN_TCM(addr)   {CI_ASSERT((addr >= NN_TCM_START_ADDR) && (addr <= NN_MAP_END_ADDR), "\n");}
#define CI_NPU_CHECK_SRC_IN_SRAM(addr)  {CI_ASSERT(addr < NN_TCM_START_ADDR, "\n");}

#endif //_NN_MEMMAP_H

/***************** (C) COPYRIGHT Chipintelli Technology Co., Ltd. *****END OF FILE****/  
