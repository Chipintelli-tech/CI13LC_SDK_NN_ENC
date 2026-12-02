/**
 * @file system_msg_deal.c
 * @brief  系统消息处理任务
 * @version V1.0.0
 * @date 2019.01.22
 *
 * @copyright Copyright (c) 2019  Chipintelli Technology Co., Ltd.
 *
 */
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include "system_msg_deal.h"
#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"
#include "timers.h"
#include "semphr.h"
#include "message_buffer.h"
#include "ci_log.h"
#include "ci_assert.h"
#include "ci13lc_iwdg.h"
#include "sdk_default_config.h"
#include "ci_iisdma.h"
#include "ci_iis.h"
#include "ci_lowpower.h"
#include "ci_core_misc.h"
#include "voice_module_uart_protocol.h"
#include "ci_nvdata_manage.h"
#include "status_share.h"
#include "codec_manager.h"
#include "simple_mp3_player.h"
#include "board.h"
#include "alg_preprocess.h"
#include "ci13lc_gpio.h"
#include "ci_flash_record_play_handle.h"
#include "debug_time_consuming.h"

//通话降噪相关函数
ci_rtc_state_t rtc_state;

_XIF_ void set_rtc_mode(ci_rtc_mode_t mode)
{
    rtc_state.mode = mode;
}

//通道数据选择
short *iis_audio_choose(audio_channel_model channel_model, ci_wrapfft_audio *wrapfft_audio_t, short *iis_dst_data)
{
    short *dst_data;
    switch (channel_model)
    {
    case MICL: //mic左通道
    {
        dst_data = wrapfft_audio_t->mic[0];
        break;
    }
    case MICR: //mic右通道
    {
        dst_data = wrapfft_audio_t->mic[1];
        break;
    }
    case REFL: //ref左通道
    {
        dst_data = wrapfft_audio_t->ref[0];
        break;
    }
    case REFR: //ref右通道
    {
        dst_data = wrapfft_audio_t->ref[1];
        break;
    }
    case DST1: //数据处理后的通道
    {
        if (iis_dst_data == NULL)
            dst_data = wrapfft_audio_t->dst[0];
        else
            dst_data = iis_dst_data;
        break;
    }
    case DST2: //数据处理后的通道，算法处理存在输出双通道的情况
    {
        dst_data = wrapfft_audio_t->dst[1];
        break;
    }
    default: //默认配置mic左通道
    {
        dst_data = wrapfft_audio_t->mic[0];
    }
    }
    if (NULL != dst_data)
    {
        //32k采样率数据通过采音板输出需要抽取转成16k数据
        if (32000 == wrapfft_audio_t->module_config->sample_frequency)
        {
            //32k数据进过istft处理后会降采样成16k采样率数据跳过抽取操作
            if (DST1 != channel_model && DST2 != channel_model)
            {
                int frame_len = wrapfft_audio_t->iis_input_frame_len / 2;
                for (int i = 0; i < frame_len; i++)
                {
                    dst_data[i] = dst_data[2 * i];
                }
                //mprintf("DST1:dst_data=%p\n",dst_data);
            }
        }
    }
    else
    {
        ci_logdebug(LOG_SSP_MODULE, "iis_result_out_error:\n");
    }

    return dst_data;
}

//ifft数据处理队列
typedef struct
{
    uint32_t eq_config_addr;
    uint32_t drc_config_addr;
    ci_wrapfft_audio wrapfft_audio_st;
    uint32_t iis_out_audio_addr;
    short dst_data[256];
} ifft_data_msg_t;

npu_eq_param_t *g_eq_param = NULL;
npu_drc_param_t *g_drc_param = NULL;
QueueHandle_t ifft_data_queue = NULL;
ifft_data_msg_t send_ifft_data_msg;
extern eq_param_t init_eq_drc_val;
_XIF_ int ifft_data_handle_task_rtc_init(void)
{
    ifft_data_queue = xQueueCreate(16, sizeof(ifft_data_msg_t));
    if (!ifft_data_queue)
    {
        mprintf("ifft_data_queue create error !\r\n", __LINE__, __FUNCTION__);
        return -1;
    }
    mprintf("ifft_data_queue create success ..\r\n");
    return 0;
}
/**
* @brief   将EQ和DRC前端算法移到host端来执行，传递过来的参数结构体都是在NPU端初始化
* 
* @param eq_config_addr       EQ参数结构体地址             
* @param drc_config_addr      DRC参数结构体地址             
* @param wrapfft_audio_addr   前端算法处理语音数据结构体地址             
* @param iis_out_audio_addr   IIS参数结构体地址             
* @return int     -1:失败; 0:成功.
*/
int ifft_data_to_eq_drc_handle(uint32_t eq_config_addr, uint32_t drc_config_addr, ci_wrapfft_audio *wrapfft_audio_st, short *dst_data, uint32_t iis_out_audio_addr)
{
    int ret = 0;
    g_eq_param = (npu_eq_param_t *)eq_config_addr;
    g_drc_param = (npu_drc_param_t *)drc_config_addr;
    //EQ和DRC处理
#if USE_EQ_MODULE
    ret = ci_eq_deal((void *)eq_config_addr, dst_data, dst_data);
#endif
#if USE_DRC_MODULE
    ret = ci_drc_deal((void *)drc_config_addr, dst_data, dst_data);
#endif
    iis_out_audio_config_t *iis_out_audio = (iis_out_audio_config_t *)iis_out_audio_addr;
    int frame_len = wrapfft_audio_st->iis_input_frame_len;
    if (32000 == wrapfft_audio_st->module_config->sample_frequency)
    {
        frame_len /= 2;
    }

    if (iis_out_audio->iis_out_enable)
    {
        short *left_data, *right_data;
        audio_channel_model left_channel_model = iis_out_audio->iis_left_channel;
        audio_channel_model right_channel_model = iis_out_audio->iis_right_channel;

#if SYS_BOOT_AUDIO_DATA_PREPROCESS
        static int frame_count = 0;
        if (frame_count < 3)
        {
            left_data = iis_audio_choose(MICL, wrapfft_audio_st, NULL);
            right_data = iis_audio_choose(MICR, wrapfft_audio_st, NULL);
            frame_count++;
        }
        else
        {
#if USE_EQ_MODULE | USE_DRC_MODULE
            left_data = iis_audio_choose(left_channel_model, wrapfft_audio_st, dst_data);
#else
            left_data = iis_audio_choose(left_channel_model, wrapfft_audio_st, NULL);

#endif
            right_data = iis_audio_choose(right_channel_model, wrapfft_audio_st, NULL);
        }
#else
#if USE_EQ_MODULE | USE_DRC_MODULE
        left_data = iis_audio_choose(left_channel_model, wrapfft_audio_st, dst_data);
#else
        left_data = iis_audio_choose(left_channel_model, wrapfft_audio_st, NULL);

#endif
        right_data = iis_audio_choose(right_channel_model, wrapfft_audio_st, NULL);
#endif

        audio_pre_rslt_write_data(right_data, left_data);
        #if USE_UART_SEND_SPEEX_ENABLE
        audio_pre_rslt_record_write_data(right_data, left_data);
        #endif
    }

    if ((iis_out_audio->ssp_dst_cover_micl_enble) && (NULL != dst_data))
    {

        MASK_ROM_LIB_FUNC->newlibcfunc.memcpy_p(wrapfft_audio_st->mic[0], dst_data, sizeof(int16_t) * frame_len);
    }
    return ret;
}

ifft_data_msg_t rcv_ifft_data_msg;
void ifft_data_handle_task_rtc(void *p)
{
    BaseType_t ret = 0;

    while (1)
    {
        //阻塞接收数据
        ret = xQueueReceive(ifft_data_queue, &rcv_ifft_data_msg, portMAX_DELAY);
        if (ret == pdPASS)
        {
            ifft_data_to_eq_drc_handle(rcv_ifft_data_msg.eq_config_addr, rcv_ifft_data_msg.drc_config_addr, &(rcv_ifft_data_msg.wrapfft_audio_st), rcv_ifft_data_msg.dst_data, rcv_ifft_data_msg.iis_out_audio_addr);
        }
        else
        {
            mprintf("ifft_data_queue rcv error....\r\n");
        }
    }
}

//获取模型
_XIF_ void get_denoise_model_addr(void)
{
    uint32_t addr;
    uint32_t size;
    get_dnn_addr_by_id(CI_AI_DENOISE_MODEL_ID, &addr, &size);
    ciss_set(CI_SS_AI_DENOISE_MODEL_ADDR, addr);
}

int rtc_voice_buffer_read(uint32_t* data);
void rtc_voice_buffer_write(int16_t* addr);

//通话降噪任务处理
extern ci_wrapfft_audio *p_wrapfft_audio;
extern void *drc;
extern void *eq;
extern void *agc;
extern void *iis_out_audio;

static int is_rtc_deal_task_init_done = false;

#pragma GCC optimize("O2")
void audio_in_manage_inner_task_rtc(void *p)
{
    int ret = 0;
    cm_start_codec(HOST_MIC_RECORD_CODEC_ID, CODEC_INPUT);
    ciss_set(CI_SS_MIC_VOICE_STATUE, CI_SS_MIC_VOICE_NORMAL);
    audio_pre_rslt_out_play_card_init();
    cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA, RTC_HPOUT_DEFAULT_VOL);
    is_rtc_deal_task_init_done = true;
    for (;;)
    {
        if (rtc_state.mode == CI_RTC_MODE_UP)
        {
            vTaskDelay(pdMS_TO_TICKS(0));
            //上行模式，MIC收音，处理之后发送出去
            uint32_t data_addr = 0, data_size;
            int ret = rtc_voice_buffer_read(&data_addr);
            if(ret)
            {
                if (!data_addr)
                {
                    mprintf("iisdma int too slow\n");
                    continue;
                }
                if(rtc_play_status != PLAY_END)  //播放中，不进行录音操作
                {
                    continue;
                }
                p_wrapfft_audio->mic[0] = (int16_t *)data_addr;
                ret = ci_ssp_processing();
                audio_pre_rslt_write_data((int16_t*)p_wrapfft_audio->mic[0],(int16_t*)(int16_t*)p_wrapfft_audio->dst[0]);
                #if USE_UART_SEND_SPEEX_ENABLE
                audio_pre_rslt_record_write_data((int16_t*)p_wrapfft_audio->mic[0],(int16_t*)p_wrapfft_audio->dst[0]);
                #endif
            }
        }
    }
}
#pragma GCC optimize("O0")


// #define RTC_VOICE_BUFFER_FRM AUDIO_IN_BUFFER_NUM
#define RTC_VOICE_BUFFER_FRM 14
static int16_t rtc_voice_tmp_buffer[RTC_VOICE_BUFFER_FRM][AUDIO_CAP_POINT_NUM_PER_FRM];
static uint32_t rtc_voice_cnt_r = 0;
static uint32_t rtc_voice_cnt_w = 0;


int rtc_voice_buffer_read(uint32_t* data)
{
    if(rtc_voice_cnt_w - rtc_voice_cnt_r > 0)
    {
        //mprintf("R W %d  R %d\n", rtc_voice_cnt_w, rtc_voice_cnt_r);
        vTaskSuspendAll();
        int r_ptr = rtc_voice_cnt_r % RTC_VOICE_BUFFER_FRM;
        *data = (uint32_t)&rtc_voice_tmp_buffer[r_ptr][0];
        rtc_voice_cnt_r++;
        xTaskResumeAll();
        return 1;
    }
    else{
        return 0;
    }
}


void rtc_voice_buffer_write(int16_t* addr)
{
    //mprintf("W W %d  R %d\n", rtc_voice_cnt_w, rtc_voice_cnt_r);
    int tmp_counrt = rtc_voice_cnt_w - rtc_voice_cnt_r;
    if(tmp_counrt >= RTC_VOICE_BUFFER_FRM)
    {
        rtc_voice_cnt_r = rtc_voice_cnt_w;
        mprintf("w full\n");
    }

    vTaskSuspendAll();
    int w_ptr = rtc_voice_cnt_w % RTC_VOICE_BUFFER_FRM;
    memcpy((void*)&rtc_voice_tmp_buffer[w_ptr][0], (void*)addr, AUDIO_CAP_POINT_NUM_PER_FRM * sizeof(int16_t));
    rtc_voice_cnt_w++;
    xTaskResumeAll();
    // mprintf("dst_db2 = %d,w_ptr = %d\n", (int)smooth_db_long, tmp_counrt);
    
}



void voice_recode_task(void* p)
{
    // vTaskDelay(pdMS_TO_TICKS(2000));
    while(!is_rtc_deal_task_init_done)
    {
        vTaskDelay(pdMS_TO_TICKS(10));
        // mprintf("wait rtc deal init done\n");
    }
    // mprintf("RTC_VOICE_BUFFER_FRM = %d\n",RTC_VOICE_BUFFER_FRM);
    while(1)
    {
        uint32_t data_addr = 0, data_size;
        if (0 == cm_read_codec(HOST_MIC_RECORD_CODEC_ID, &data_addr, &data_size, 0))
        {
            rtc_voice_buffer_write((int16_t*)data_addr);
        }
        vTaskDelay(pdMS_TO_TICKS(2));
    }

}

bool get_rtc_flash_record_play_enable()
{
    return USE_FLASH_RECORD_PLAY_ENABLE;
}


// fft获取输入信号的高通滤波器的截止频率
int get_rtc_fft_parame()
{
    int hpf = HPF_FILTER_CUT_OFF_FREQ/31.25 + 1;

    return hpf;
}

// ifft获取出信号的低通滤波器的截止频率
int get_rtc_ifft_parame()
{
    int lpf = USE_OUTPUT_BANDWIDTH/31.25 + 1;

    return lpf;
}
