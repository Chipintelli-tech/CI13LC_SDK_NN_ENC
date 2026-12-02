/**
 * @file system_msg_deal.c
 * @brief  
 * @version V1.0.0
 * @date 2019.01.22
 * 
 * @copyright Copyright (c) 2019  Chipintelli Technology Co., Ltd.
 * 
 */

#pragma once

#ifndef _SYSTEM_MSG_DEAL_H_
#define _SYSTEM_MSG_DEAL_H_


#include <stdbool.h>
#include "FreeRTOS.h"
#include "task.h"
#include "ci_flash_data_info.h"
#include "ci_audio_wrapfft.h"
#include "ci_uart_eq_param.h"
#ifdef __cplusplus
extern "C"
{
#endif



#define SYS_MAX_MSG_LEN       32



/************************************
         KEY
*************************************/
typedef enum
{
    MSG_KEY_STATUS_PRESS = 0x10,
    MSG_KEY_STATUS_PRESS_LONG,    
    MSG_KEY_STATUS_RELEASE,    
}sys_msg_key_status_t;


typedef struct
{
    sys_msg_key_status_t key_status;
    uint32_t key_index;
    uint32_t key_time_ms;           /*!< 按键首次被按下到现在的时间*/
}sys_msg_key_data_t;

//!宏定义，无按键值
#define KEY_NULL                (0xff) 


/************************************
         MSG
*************************************/
#pragma pack(1)
typedef enum
{
    SYS_MSG_TYPE_KEY = 2,
    SYS_MSG_TYPE_COM,
    SYS_MSG_TYPE_AUDIO_IN_STARTED,
    SYS_MSG_TYPE_I2C,
}sys_msg_type_t;


typedef struct
{
    sys_msg_type_t msg_type;/*here will be modify use union*/
    uint8_t msg_data[SYS_MAX_MSG_LEN];
}sys_msg_t;
#pragma pack()

void userapp_initial(void);

typedef enum
{
    CI_RTC_MODE_UP = 0,
    CI_RTC_MODE_DOWN = 1,
}ci_rtc_mode_t;


typedef enum
{  
    CI_RTC_ALG_NULL = 0, 
    CI_RTC_ALG_AHS = 1<<0, //防啸叫算法
    CI_RTC_ALG_AEC = 1<<1, //回音消除
    CI_RTC_ALG_DN = 1<<2,  //降噪算法
    CI_RTC_ALG_EQ = 1<<3,  //均衡算法
    CI_RTC_ALG_DRC = 1<<4, //动态范围压缩算法
}ci_rtc_alg_t;


typedef struct 
{
    ci_rtc_mode_t mode;    //上行还是下行
}ci_rtc_state_t;

typedef struct 
{
    int32_t cha_num;//通道数
    uint32_t channel_flag; /*!< 声道选择，bit[0] = 1选择左声道，bit[1]=1选择右声道，可以用或运算组合 */
    uint32_t addr1;//最多支持两个声道，两个声道的地址
    uint32_t addr2;
    uint32_t size; 
}audio_in_get_voice_t;

int ifft_data_handle_task_rtc_init(void);
void ifft_data_handle_task_rtc(void *p);
void get_denoise_model_addr(void);
void audio_in_manage_inner_task_rtc(void *p);
void voice_recode_task(void* p);
bool get_rtc_flash_record_play_enable();
int get_rtc_fft_parame();
int get_rtc_ifft_parame();
#ifdef __cplusplus
}
#endif
  
#endif


