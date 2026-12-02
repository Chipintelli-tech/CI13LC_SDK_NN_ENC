
#include "FreeRTOS.h"
#include "task.h"
#include "timers.h"
#include "semphr.h"
#include "ci_flash_record_play_handle.h"
#include "ci_flash_data_info.h"
#include "ci_uart_audio_data_handle.h"
#include "stream_buffer.h"
#include "ci_nvdata_manage.h"
#include "ci13lc_dpmu.h"
#include "voice_module_uart_protocol.h"
#include "crc.h"
#include "ci13lc_gpio.h"
#include "ci13lc_codec.h"
#define RTC_RECORD_LOG_ON   0
vox_info_t vox_info;
test_info_t test_info;
// 按键参数配置
#define SINGLE_PRESS_VALID_MIN_TIME_MS 100               //短按最小触发时间-消抖 防毛刺
#define LONG_PRESS_VALID_MIN_TIME_MS  1300               //长按最小触发时间
#define LONG_PRESS_VALID_MAX_TIME_MS  10000              //长按最大触发时间-超过该时间，长按无效(异常处理)
#define DOUBLE_CLICK_TIME_MS 500                         //双击有效的间隔时间
#define UART_SPEEX_FRAME_LEN 43                          //speex编码后每帧长度-----不可修改
#define UART_SPEEX_FRAME_WITH_CRC_LEN (UART_SPEEX_FRAME_LEN + 2)  //带CRC的帧长度=45
#define WRITE_FLASH_SPEEX_SIZE 512                       //读/写Flash一次的字节数(必须是UART_SPEEX_FRAME_WITH_CRC_LEN的整数倍)
#define WRITE_FLASH_SPEEX_NUM (WRITE_FLASH_SPEEX_SIZE / UART_SPEEX_FRAME_WITH_CRC_LEN)   //读/写Flash一次包含speex压缩包个数
#define WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE WRITE_FLASH_SPEEX_NUM * UART_SPEEX_FRAME_WITH_CRC_LEN   //读/写Flash一次包含speex编码数据字节数

uint8_t record_vol = RTC_HPOUT_DEFAULT_VOL;              //录音回放音量
uint8_t new_play_index = 0;                              //记录录音后需要回放的最新音频
uint8_t rtc_flash_record_left = 0;                       //录音降噪后
uint8_t rtc_audio_out_switch_key_func_status = 1;        //音频输出模式切换按键功能状态，如果是下拉，默认配置为0
StreamBufferHandle_t gFlashEncodeStreamBuffer = NULL;    //Flash接收音频speex编码数据队列
rtc_record_status_t rtc_record_status = RECORD_END;
rtc_play_status_t rtc_play_status = PLAY_END;
QueueHandle_t rtc_protocol_msg_recv_queue = NULL;        //电控协议消息接收队列
uint32_t flash_available_offset;
uint32_t record_flash_start_addr = 0;
extern bool speex_request_play_flag;                           //解码任务数据请求标志
extern QueueHandle_t gSpeexdecodeDataQueue;             //解码队列
extern StreamBufferHandle_t gSpeexPlayStreamBuffer;      //hpout播放流

static rtc_flash_record_play_info_t rtc_record_info = {0};
static rtc_flash_record_play_info_t rtc_play_info = {0};
static uint32_t rtc_flash_record_play_info_addr = 0;  //录音播放信息的flash存放地址

//打印当前录音信息
_XIF_ void print_rtc_flash_record_play_info()
{
    //mprintf("录音信息：write_index %d, play_index %d, write_addr %x, crc %x\r\n", rtc_record_info.write_index, rtc_record_info.play_index, rtc_record_info.write_addr, rtc_record_info.crc);
    for (int i = 0; i < RECORD_INFO_MAX; i++)
    {
        mprintf("  %d:%d, [%x, %x];", i, rtc_record_info.info[i].available, rtc_record_info.info[i].start_addr, rtc_record_info.info[i].end_addr);
    }
    //mprintf("\r\n");
}

//更新录音信息到flash
uint32_t head_cover_addr = 0;
uint32_t head_cover_end_addr = 0;
uint32_t record;
#pragma GCC optimize("O2")   // 录音信息更新，每帧调用，O2加速
static void updata_rtc_record_info()
{
    uint16_t crc = crc16_ccitt(0, &rtc_record_info, sizeof(rtc_flash_record_play_info_t)-2);
    rtc_record_info.crc = crc;
    post_write_flash(&rtc_record_info, head_cover_addr, sizeof(rtc_flash_record_play_info_t));
    head_cover_addr += sizeof(rtc_flash_record_play_info_t);
    #if RTC_RECORD_LOG_ON
    mprintf("record_info updata %x\r\n", head_cover_addr);
    #endif
    if(head_cover_addr >= head_cover_end_addr-sizeof(rtc_flash_record_play_info_t))
    {
        #if RTC_RECORD_LOG_ON
        mprintf(">>>>>>>updata record info end........\r\n");
        #endif
        head_cover_addr = RECORD_HEAD_INFO_ADDR;
        record = test_info.w_full;
        post_erase_flash(head_cover_addr, ERASE_4K*RECORD_HEAD_INFO_PAGE);
        test_info.w_full = record;
        post_write_flash(&rtc_record_info, head_cover_addr, sizeof(rtc_flash_record_play_info_t));
        head_cover_addr += sizeof(rtc_flash_record_play_info_t);
        #if RTC_RECORD_LOG_ON
        mprintf("success %x\r\n", head_cover_addr);
        #endif
    }
    print_rtc_flash_record_play_info();
}
#pragma GCC optimize("O0")   // 恢复默认优化级别；下面写/擦flash的接口已移出XIF在RAM执行

void reset_rtc_record_index(uint8_t index)
{
    rtc_record_info.info[index].available = false;
    rtc_record_info.info[index].start_addr = 0;
    rtc_record_info.info[index].end_addr = 0;
    updata_rtc_record_info();
}

void check_rtc_record_data()
{
    for(int i = 0; i < RECORD_INFO_MAX; i++)
    {
        if(rtc_record_info.info[i].available == true)
        {
            // 段跨度非法(start>=end)、越出录音数据区边界或起始未4K对齐，均为异常残留的脏索引。
            // 仅对start强制4K对齐：end可为手动停止时的任意地址，只需落在数据区内。
            if (rtc_record_info.info[i].start_addr >= rtc_record_info.info[i].end_addr
                || rtc_record_info.info[i].start_addr < record_flash_start_addr
                || rtc_record_info.info[i].end_addr > RECORD_HEAD_INFO_ADDR
                || rtc_record_info.info[i].start_addr % ERASE_4K != 0)
            {
                reset_rtc_record_index(i);
            }
        }
    }
}

_XIF_ void rtc_record_data_init(uint32_t addr)
{
    rtc_record_info.play_index = 0;
    rtc_record_info.write_index = 0;
    rtc_record_info.write_addr = addr;
    for(int i = 0; i < RECORD_INFO_MAX; i++)
    {
        rtc_record_info.info[i].available = false;
        rtc_record_info.info[i].start_addr = 0;
        rtc_record_info.info[i].end_addr = 0;
    }
}


//每存够4k判断一次是否需要把前一个index存储的录音信息覆盖掉
static void updata_rtc_record_index()
{
    #if RTC_RECORD_LOG_ON
    mprintf("updata_rtc_record_index %d %x:", rtc_record_info.write_index, rtc_record_info.write_addr);
    #endif
    uint8_t next_index;
    if((rtc_record_info.write_index + 1) == RECORD_INFO_MAX)
    {
        for(int i = 0; i < rtc_record_info.write_index; i++)
        {
            if(rtc_record_info.info[i].available == true)
            {
                #if RTC_RECORD_LOG_ON
                mprintf("[back %d %x]", i, rtc_record_info.info[i].start_addr);
                #endif
                if(rtc_record_info.write_addr == rtc_record_info.info[i].start_addr)
                {
                    reset_rtc_record_index(i);
                }
                return;
            }
            
        }
    }
    else
    {
        next_index = rtc_record_info.write_index + 1;
        for(int i = next_index; i < RECORD_INFO_MAX; i++)
        {
            if(rtc_record_info.info[i].available == true)
            {
                #if RTC_RECORD_LOG_ON
                mprintf("[fornt %d %x]", i, rtc_record_info.info[i].start_addr);
                #endif
                if(rtc_record_info.write_addr == rtc_record_info.info[i].start_addr)
                {
                    reset_rtc_record_index(i);
                }
                return;
            }
        }
        for(int i = 0; i < rtc_record_info.write_index; i++)
        {
            if(rtc_record_info.info[i].available == true)
            {
                #if RTC_RECORD_LOG_ON
                mprintf("[back %d %x]", i, rtc_record_info.info[i].start_addr);
                #endif
                if(rtc_record_info.write_addr == rtc_record_info.info[i].start_addr)
                {
                    reset_rtc_record_index(i);
                }
                return;
            }
        }
    }
    #if RTC_RECORD_LOG_ON
    mprintf("\r\n");
    #endif
}

/* 开始录音 */
static uint32_t record_write_addr = 0;
#if RTC_DEMO_ENABLE
// 指示灯初始化：录音灯PA3、VOX灯PB6(复用串口0RX)配置为推挽输出，默认熄灭(高电平点亮)
_XIF_ static void rtc_record_led_init(void)
{
    scu_set_device_gate(RTC_RECORD_LED_GPIO_BASE, ENABLE);
    dpmu_set_io_reuse(RTC_RECORD_LED_GPIO, FIRST_FUNCTION);
    dpmu_set_io_direction(RTC_RECORD_LED_GPIO, DPMU_IO_DIRECTION_OUTPUT);
    dpmu_set_io_pull(RTC_RECORD_LED_GPIO, DPMU_IO_PULL_DISABLE);
    gpio_set_output_mode(RTC_RECORD_LED_GPIO_BASE, RTC_RECORD_LED_GPIO_PIN);
    gpio_set_output_level_single(RTC_RECORD_LED_GPIO_BASE, RTC_RECORD_LED_GPIO_PIN, 0);   // 默认熄灭

    scu_set_device_gate(RTC_VOX_LED_GPIO_BASE, ENABLE);
    dpmu_set_io_reuse(RTC_VOX_LED_GPIO, FIRST_FUNCTION);
    dpmu_set_io_direction(RTC_VOX_LED_GPIO, DPMU_IO_DIRECTION_OUTPUT);
    dpmu_set_io_pull(RTC_VOX_LED_GPIO, DPMU_IO_PULL_DISABLE);
    gpio_set_output_mode(RTC_VOX_LED_GPIO_BASE, RTC_VOX_LED_GPIO_PIN);
    gpio_set_output_level_single(RTC_VOX_LED_GPIO_BASE, RTC_VOX_LED_GPIO_PIN, 1);   // 默认熄灭
}

// 录音指示灯控制
_XIF_ void rtc_record_led_ctrl(uint8_t on)
{
    gpio_set_output_level_single(RTC_RECORD_LED_GPIO_BASE, RTC_RECORD_LED_GPIO_PIN, on);
}

// VOX指示灯控制
_XIF_ void rtc_vox_led_ctrl(uint8_t on)
{
    gpio_set_output_level_single(RTC_VOX_LED_GPIO_BASE, RTC_VOX_LED_GPIO_PIN, on);
}
#endif

void rtc_record_start(void)
{
    rtc_play_stop();
    if (rtc_record_status == RECORD_END)
    {
        #if USE_SPEEX_STORE_LOCAL_ENABLE
        if(rtc_record_info.write_addr % ERASE_4K != 0)
            rtc_record_info.write_addr = rtc_record_info.write_addr - (rtc_record_info.write_addr % ERASE_4K) + ERASE_4K;   //开始地址,4k对齐
        #if RTC_RECORD_LOG_ON
        mprintf("开始录音,id: %d, 起始地址: %x\r\n", rtc_record_info.write_index, rtc_record_info.write_addr);
        #endif
        record_write_addr = rtc_record_info.write_addr;
        if(rtc_record_info.write_addr == RECORD_HEAD_INFO_ADDR)
        {
            #if RTC_RECORD_LOG_ON
            mprintf("上次已经到了flash结尾,自动从新开始\r\n");
            #endif
            rtc_record_info.write_addr = flash_available_offset;
        }
        // 地址非法(越过录音区上界)，说明上次录音未正常收尾(断电/崩溃)；丢弃损坏索引并从起点重录，避免永久无法录音
        else if(!(rtc_record_info.write_addr >= record_flash_start_addr && rtc_record_info.write_addr + ERASE_4K <= RECORD_HEAD_INFO_ADDR))
        {
            mprintf("Error: Invalid flash address for erase: 0x%x, reset from start\r\n", rtc_record_info.write_addr);
            rtc_record_data_init(flash_available_offset);   // 复位写索引/写地址/录音信息到录音区起点
            head_cover_addr = RECORD_HEAD_INFO_ADDR;         // 录音信息头部写入位置复位到头部首址
            record_write_addr = rtc_record_info.write_addr;
        }
        rtc_record_info.info[rtc_record_info.write_index].available = true;
        rtc_record_info.info[rtc_record_info.write_index].start_addr = rtc_record_info.write_addr;
        post_erase_flash(rtc_record_info.write_addr, ERASE_4K);    //开始录音4k擦除
        updata_rtc_record_index();
        #else
        #if RTC_RECORD_LOG_ON
        mprintf("UART录音模式开始\r\n");
        #endif
        #endif
        rtc_record_status = RECORD_START;
        #if RTC_DEMO_ENABLE
        rtc_record_led_ctrl(1);   // 录音开始点亮指示灯
        #endif
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("已开始录音,请不要重复点击\r\n");
        #endif
    }
}

void stop_record(void)
{
    xStreamBufferReset(gFlashEncodeStreamBuffer);   // 统一清空共用队列，防止残留数据混入下次录音
    #if USE_SPEEX_STORE_LOCAL_ENABLE
    #if RTC_RECORD_LOG_ON
    mprintf("结束录音 %d...%x\r\n", rtc_record_info.write_index, rtc_record_info.write_addr);
    #endif
    if (record_write_addr == rtc_record_info.write_addr)
    {
        #if RTC_RECORD_LOG_ON
        mprintf("录音信息为空\r\n");
        #endif
        return;
    }
    new_play_index = rtc_record_info.write_index;
    rtc_record_info.info[rtc_record_info.write_index].end_addr = rtc_record_info.write_addr;
    rtc_record_info.write_index ++;
    if(rtc_record_info.write_index == RECORD_INFO_MAX)
        rtc_record_info.write_index = 0;
    #if RTC_RECORD_LOG_ON
    mprintf("结束地址 %x", rtc_record_info.write_addr);
    #endif
    updata_rtc_record_info();
    uint8_t temp_play_index = rtc_play_info.play_index;
    memcpy(&rtc_play_info, &rtc_record_info, sizeof(rtc_flash_record_play_info_t));
    rtc_play_info.play_index = temp_play_index;
    #else
    #if RTC_RECORD_LOG_ON
    mprintf("UART录音模式结束\r\n");
    #endif
    #endif
}

void rtc_record_end(void)
{
    if (rtc_record_status != RECORD_END)
    {
        rtc_record_status = RECORD_END;
        #if RTC_DEMO_ENABLE
        rtc_record_led_ctrl(0);   // 录音结束熄灭指示灯
        #endif
        stop_record();
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("没有开始录音,请不要重复点击\r\n");
        #endif
    }
}

//暂停录音
_XIF_ void rtc_record_pause()
{
    #if RTC_RECORD_LOG_ON
    mprintf("暂停录音  ");
    #endif
    if (rtc_record_status == RECORD_START)
    {
        #if RTC_RECORD_LOG_ON
        mprintf("生效\r\n");
        #endif
        rtc_record_status = RECORD_PAUSE;
        #if USE_SPEEX_STORE_LOCAL_ENABLE
        if(gFlashEncodeStreamBuffer)
            xStreamBufferReset(gFlashEncodeStreamBuffer);
        #endif
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("无效\r\n");
        #endif
    }
}

_XIF_ void rtc_record_resume()
{
    #if RTC_RECORD_LOG_ON
    mprintf("恢复录音  ");
    #endif
    if (rtc_record_status == RECORD_PAUSE)
    {
        #if RTC_RECORD_LOG_ON
        mprintf("生效\r\n");
        #endif
        rtc_record_status = RECORD_START;
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("无效\r\n");
        #endif
    }
}

void rtc_flash_record_task()
{
    int32_t stream_aviable_len = 0;
    int8_t speex_encode_buf[WRITE_FLASH_SPEEX_SIZE] = {0};
    gFlashEncodeStreamBuffer = xStreamBufferCreate(WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE * 2, WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE);
    if (gFlashEncodeStreamBuffer == NULL)
    {
        mprintf("create error...-%s %d\r\n",__FUNCTION__, __LINE__);
    }
    while(1)
    {
        stream_aviable_len = xStreamBufferBytesAvailable(gFlashEncodeStreamBuffer);
        #if USE_SPEEX_STORE_LOCAL_ENABLE
        // 数据不足一包(504字节)时让出CPU，够时连续写，避免空转
        if (stream_aviable_len < WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE)
        {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        if (rtc_record_status != RECORD_START)
        {
            xStreamBufferReset(gFlashEncodeStreamBuffer);
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
            
        memset(speex_encode_buf, 0, sizeof(speex_encode_buf));
        int rx_size = xStreamBufferReceive(gFlashEncodeStreamBuffer, speex_encode_buf, WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE, portMAX_DELAY);
        if (rx_size != WRITE_FLASH_SPEEX_ENCODE_STREAN_SIZE)
        {
            mprintf("gFlashEncodeStreamBuffer rcv error...-%s %d\r\n",__FUNCTION__, __LINE__);
        }
        else
        { 
            #if RTC_RECORD_LOG_ON
            mprintf("flash_write_addr=%x\r\n",rtc_record_info.write_addr);
            #endif
            
            if (rtc_record_info.write_addr >= record_flash_start_addr && rtc_record_info.write_addr + WRITE_FLASH_SPEEX_SIZE <= RECORD_HEAD_INFO_ADDR)
            {
                mprintf("*");
                if(RETURN_ERR == post_write_flash(speex_encode_buf, rtc_record_info.write_addr, WRITE_FLASH_SPEEX_SIZE))
                    mprintf("gFlashEncodeStreamBuffer flash写入失败-%s %d\r\n",__FUNCTION__, __LINE__);
                rtc_record_info.write_addr += WRITE_FLASH_SPEEX_SIZE;  //指向下包数据写入地址
                if(rtc_record_info.write_addr % ERASE_4K == 0)
                {
                    if(rtc_record_info.write_addr == RECORD_HEAD_INFO_ADDR)
                    {
                        if(rtc_record_info.info[rtc_record_info.write_index].start_addr == record_flash_start_addr)
                        {
                            // 当前段从a开始写到b:整个录音区已写满,自动结束录音并通知MCU
                            #if RTC_RECORD_LOG_ON
                            mprintf("录音区写满,自动结束录音...\r\n");
                            #endif
                            rtc_record_end();
                            #if MSG_COM_USE_UART_EN && !RTC_DEMO_ENABLE   // demo模式不与上位机交互
                            vmup_send_mcu_ack(7);   // 写满协议A5 FC 00 01 07
                            #endif
                        }
                        else
                        {
                            // 当前段非从a开始:收尾本段,新开一段从a继续录(写到旧段地址时自动覆盖清除)
                            #if RTC_RECORD_LOG_ON
                            mprintf("录音到flash结尾,新开一段从a继续\r\n");
                            #endif
                            rtc_record_end();
                            rtc_record_info.write_addr = flash_available_offset;
                            rtc_record_start();
                        }
                    }
                    else
                    {
                        updata_rtc_record_index();
                        if (rtc_record_info.write_addr >= record_flash_start_addr && rtc_record_info.write_addr + ERASE_4K <= RECORD_HEAD_INFO_ADDR)
                        {
                            // mprintf("flash erase %x\r\n",rtc_record_info.write_addr);
                            if(RETURN_OK != post_erase_flash(rtc_record_info.write_addr, ERASE_4K))
                                mprintf("4k flash erase fail...-%s %d\r\n",__FUNCTION__, __LINE__); 
                            vTaskDelay(pdMS_TO_TICKS(5));
                        }
                        else
                        {
                            mprintf("Error: Invalid flash address for erase: 0x%x\n", rtc_record_info.write_addr);
                        }
                        if ((rtc_record_info.write_addr - rtc_record_info.info[rtc_record_info.write_index].start_addr) % RECORD_BACKUP_LEN == 0)
                        {
                            #if RTC_RECORD_LOG_ON
                            mprintf("强制保存一次\r\n");
                            #endif
                            rtc_record_info.info[rtc_record_info.write_index].end_addr = rtc_record_info.write_addr;
                            updata_rtc_record_info();
                        }
                        
                    }
                }
            }
            else
            {
                // 剩余空间不足一包(越上界)或地址非法，无法继续写入当前段，结束录音
                rtc_record_end();
                mprintf("Error: Invalid flash address for write: 0x%x\n", rtc_record_info.write_addr);
            }
        }
        //mprintf("FLASH_START_RECORD success...\r\n");
        #else
        // UART录音模式：一次性读出队列中的多帧（整帧对齐），再逐帧发送
        {
            if (stream_aviable_len < UART_SPEEX_FRAME_WITH_CRC_LEN)
            {
                vTaskDelay(pdMS_TO_TICKS(10));
                continue;
            }
            uint32_t read_len = (stream_aviable_len / UART_SPEEX_FRAME_WITH_CRC_LEN) * UART_SPEEX_FRAME_WITH_CRC_LEN;
            xStreamBufferReceive(gFlashEncodeStreamBuffer, speex_encode_buf, read_len, portMAX_DELAY);
            for (uint32_t i = 0; i < read_len; i += UART_SPEEX_FRAME_WITH_CRC_LEN)
                uart_send_speex_frame((uint8_t *)&speex_encode_buf[i], UART_SPEEX_FRAME_WITH_CRC_LEN);
        }
        #endif
    }
}

/*----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------*/
bool rtc_play_local_flag = false;
bool rtc_play_local_type_speex = false;
uint32_t temp_play_loacl_pcm_counter = 0;
uint32_t record_play_start_addr, record_play_end_addr;
_XIF_ void rtc_play_stop(void)
{
    #if RTC_RECORD_LOG_ON
    mprintf("停止播放 ");
    #endif
    if (rtc_play_status == PLAY_START)
    {
        rtc_play_status = PLAY_STOP;
        while (1)
        {
            vTaskDelay(pdMS_TO_TICKS(5));
            if (rtc_play_status == PLAY_END)
            {
                break;
            }
        }
    }
    else if (rtc_play_status == PLAY_STOP)
    {
        while (1)
        {
            vTaskDelay(pdMS_TO_TICKS(5));
            if (rtc_play_status == PLAY_END)
            {
                break;
            }
        }
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("无效\r\n");
        #endif
        return;
    }
    #if RTC_RECORD_LOG_ON
    mprintf("成功\r\n");
    #endif
}

_XIF_ void start_play(uint32_t start, uint32_t end)
{
    if (start >= end)
    {
        #if RTC_RECORD_LOG_ON
        mprintf("start_play error %x : %x\r\n", start, end);
        #endif
        return;
    }
    if (rtc_record_status != RECORD_END)
    {
        rtc_record_end();   // 播放与录音互斥：开始播放先收尾录音，否则录音会话悬挂且播放期间录音数据断流
    }

    if (rtc_play_status == PLAY_START)
    {
        rtc_play_status = PLAY_STOP;
        #if RTC_RECORD_LOG_ON
        mprintf("结束上一首播放\r\n");
        #endif
        while (1)
        {
            vTaskDelay(pdMS_TO_TICKS(5));
            if (rtc_play_status == PLAY_END)
            {
                break;
            }
        }
    }
    else if (rtc_play_status == PLAY_STOP)
    {
        #if RTC_RECORD_LOG_ON
        mprintf("等待上一首播放结束\r\n");
        #endif
        while (1)
        {
            vTaskDelay(pdMS_TO_TICKS(5));
            if (rtc_play_status == PLAY_END)
            {
                break;
            }
        }
    }
    record_play_start_addr = start;
    record_play_end_addr = end;
    rtc_play_status = PLAY_START;
}


// 查找可用的录音索引
_XIF_ static bool find_available_record_index(int start_index, bool forward, uint8_t *result_index)
{
    int i = start_index;
    int count = 0;
    
    while(count < RECORD_INFO_MAX)
    {
        if(rtc_play_info.info[i].available == true)
        {
            *result_index = i;
            return true;
        }
        
        if(forward)
        {
            i = (i + 1) % RECORD_INFO_MAX;
        }
        else
        {
            i = (i - 1 + RECORD_INFO_MAX) % RECORD_INFO_MAX;
        }
        
        count++;
    }
    
    return false;
}

/* 播放下一录音 */ 
_XIF_ void rtc_play_next(void)
{
    bool get_play_index_success = false;
    uint8_t new_index;
    
    // 计算下一个索引
    new_index = (rtc_play_info.play_index + 1) % RECORD_INFO_MAX;
    
    // 查找可用的录音
    if(find_available_record_index(new_index, true, &rtc_play_info.play_index))
    {
        get_play_index_success = true;
    }
    
    if(!get_play_index_success)
    {
        rtc_play_info.play_index = 0;
        #if RTC_RECORD_LOG_ON
        mprintf("当前没有录音可供播放...\r\n");
        #endif
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("开始播放录音:%d\r\n", rtc_play_info.play_index);
        #endif
        rtc_play_local_flag = false;
        rtc_play_local_type_speex = false;
        start_play(rtc_play_info.info[rtc_play_info.play_index].start_addr, 
            rtc_play_info.info[rtc_play_info.play_index].end_addr);
    }
}

/* 播放上一录音 */ 
_XIF_ void rtc_play_previous(void)
{
    bool get_play_index_success = false;
    uint8_t new_index;
    
    // 计算上一个索引
    new_index = (rtc_play_info.play_index - 1 + RECORD_INFO_MAX) % RECORD_INFO_MAX;
    
    // 查找可用的录音
    if(find_available_record_index(new_index, false, &rtc_play_info.play_index))
    {
        get_play_index_success = true;
    }
    
    if(!get_play_index_success)
    {
        rtc_play_info.play_index = 0;
        #if RTC_RECORD_LOG_ON
        mprintf("当前没有录音可供播放...\r\n");
        #endif
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("开始播放录音:%d\r\n", rtc_play_info.play_index);
        #endif
        rtc_play_local_flag = false;
        rtc_play_local_type_speex = false;
        start_play(rtc_play_info.info[rtc_play_info.play_index].start_addr, 
            rtc_play_info.info[rtc_play_info.play_index].end_addr);
    }
}
_XIF_ void find_new_play_index()
{
    if(rtc_play_info.write_index == 0)
    {
        for(int i = 1; i < RECORD_INFO_MAX; i++)
        {
            if(rtc_play_info.info[i].available == true)
            {
                new_play_index = i;
            }
        }
    }
    else
    {
        for(int i = 0; i < rtc_play_info.write_index; i++)
        {
            if(rtc_play_info.info[i].available == true)
            {
                new_play_index = i;
            }
        }
    }
    #if RTC_RECORD_LOG_ON
    mprintf("最新录音id: %d", new_play_index);
    #endif
}


/* 播放最新录音 */
_XIF_ void rtc_play_new(void)
{
    #if USE_SPEEX_STORE_LOCAL_ENABLE
    if(new_play_index < RECORD_INFO_MAX && rtc_play_info.info[new_play_index].available == true)
    {
        rtc_play_info.play_index = new_play_index;
        #if RTC_RECORD_LOG_ON
        mprintf("开始播放录音:%d\r\n", rtc_play_info.play_index);
        #endif
        rtc_play_local_flag = false;
        rtc_play_local_type_speex = false;
        start_play(rtc_play_info.info[rtc_play_info.play_index].start_addr, 
            rtc_play_info.info[rtc_play_info.play_index].end_addr);
    }
    else
    {
        #if RTC_RECORD_LOG_ON
        mprintf("未找到录音\r\n");
        #endif
    }
    #else
    // UART播放模式：直接开始播放，等待串口接收Speex数据
    #if RTC_RECORD_LOG_ON
    mprintf("UART播放模式开始\r\n");
    #endif
    if (rtc_play_status == PLAY_START)
    {
        rtc_play_status = PLAY_STOP;
        while (rtc_play_status != PLAY_END)
            vTaskDelay(pdMS_TO_TICKS(5));
    }
    else if (rtc_play_status == PLAY_STOP)
    {
        while (rtc_play_status != PLAY_END)
            vTaskDelay(pdMS_TO_TICKS(5));
    }
    rtc_play_local_flag = false;
    rtc_play_local_type_speex = false;
    if(gSpeexdecodeDataQueue)
        xQueueReset(gSpeexdecodeDataQueue);
    if(gSpeexPlayStreamBuffer)
        xStreamBufferReset(gSpeexPlayStreamBuffer);
    speex_request_play_flag = true;
    rtc_play_status = PLAY_START;
    #endif
}

//播放内置speex压缩后的提示音
_XIF_ void rtc_play_local_voice_by_id(uint16_t id)
{
    uint16_t local_play_id;
    uint32_t flash_addr_start;
    uint32_t flash_addr_end;
    bool found = false;   // 标记是否在本地播报音表中命中，避免未命中用未初始化地址播放
    partition_table_t * partition_table = get_partition_table();
    uint32_t offset = partition_table->voice_offset;
    uint16_t toatl_local_play_number = 0;
    post_read_flash((char *)&toatl_local_play_number, offset, sizeof(uint16_t));
    offset += sizeof(uint16_t);
    for(int i = 0; i < toatl_local_play_number; i++)
    {
        post_read_flash((char *)&local_play_id, offset, sizeof(uint16_t));
        offset += sizeof(uint16_t);
        if(local_play_id == id)
        {
            found = true;
            post_read_flash((char *)&flash_addr_start, offset, sizeof(uint32_t));
            flash_addr_start += partition_table->voice_offset;
            offset += sizeof(uint32_t);
            post_read_flash(&flash_addr_end, offset, sizeof(uint32_t));
            flash_addr_end += flash_addr_start;
            flash_addr_start += 12;
            break;
        }
        else
            offset += 2*sizeof(uint32_t);
    }
    if (!found)
    {
        mprintf("play local voice id %d not found, ignored\r\n", id);
        return;
    }
    #if RTC_RECORD_LOG_ON
    mprintf("开始播放提示音:%d",local_play_id);
    #endif
    rtc_play_local_flag = true;
    if((id == 128) || (id == 141)||(id == 196))
    {
        //power_amplifier_off();
        rtc_play_local_type_speex = false;
        temp_play_loacl_pcm_counter = 0;
    } 
    else
    {
        //power_amplifier_on();
        rtc_play_local_type_speex = true;
    }
        
    start_play(flash_addr_start, flash_addr_end);
}

void rtc_flash_play_task()
{
    int8_t speex_encode_buf[WRITE_FLASH_SPEEX_SIZE] = {0};
    int8_t speex_tmp[UART_SPEEX_FRAME_WITH_CRC_LEN] = {0};

    while(1)
    {
        if(rtc_play_status != PLAY_START)
        {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        speex_request_play_flag = true;

        // 播报音：从Flash读取播放（两种模式都需要）
        if(rtc_play_local_flag == true)
        {
            mprintf("play local voice: %x, %x\r\n",record_play_start_addr, record_play_end_addr);
            if (!rtc_play_local_type_speex)
            {
                record_play_start_addr += WRITE_FLASH_SPEEX_SIZE;
                record_play_end_addr -= WRITE_FLASH_SPEEX_SIZE;
            }
            while (record_play_start_addr < record_play_end_addr)
            {
                if(rtc_play_local_type_speex)
                {
                    while (1)
                    {
                        if(speex_request_play_flag)
                        {  
                            if(RETURN_ERR == post_read_flash(speex_tmp, record_play_start_addr, UART_SPEEX_FRAME_LEN))
                                mprintf("flash读取失败...-%s %d\r\n",__FUNCTION__, __LINE__);
                            if (xQueueSend(gSpeexdecodeDataQueue, speex_tmp, 10) == pdFALSE)
                                mprintf("----gSpeexdecodeDataQueue send err------\n");
                            vTaskDelay(pdMS_TO_TICKS(10));
                            break;
                        }
                        else
                        {
                            vTaskDelay(pdMS_TO_TICKS(5));
                        }
                        if(rtc_play_status == PLAY_STOP)
                            break;
                    }
                    if(rtc_play_status == PLAY_STOP)
                        break;
                    record_play_start_addr += UART_SPEEX_FRAME_LEN;
                }
                else
                {
                    temp_play_loacl_pcm_counter++;
                    if(RETURN_ERR == post_read_flash(speex_encode_buf, record_play_start_addr, WRITE_FLASH_SPEEX_SIZE))
                    {
                        mprintf("flash读取失败...-%s %d\r\n",__FUNCTION__, __LINE__);
                        continue;
                    }
                    {
                        xStreamBufferSend(gSpeexPlayStreamBuffer, speex_encode_buf, WRITE_FLASH_SPEEX_SIZE, 1000); 
                        vTaskDelay(pdMS_TO_TICKS(5));
                    }  
                    record_play_start_addr += WRITE_FLASH_SPEEX_SIZE;
                }
            }
            memset(speex_encode_buf, 0, sizeof(speex_encode_buf));
            while (1)
            { 
                if(xStreamBufferBytesAvailable(gSpeexPlayStreamBuffer) <= ORIGIN_PCM_FRAME_LEN)
                {
                    vTaskDelay(pdMS_TO_TICKS(15));
                    xStreamBufferReset(gSpeexPlayStreamBuffer);
                    #if RTC_RECORD_LOG_ON
                    mprintf("播放结束\r\n");
                    #endif
                    #if !RTC_DEMO_ENABLE   // demo模式不与上位机交互,避免ack发送阻塞导致PLAY_END不置位
                    if (record_play_start_addr >= record_play_end_addr)
                    {
                        vmup_send_mcu_ack(6);
                    }
                    #endif
                    vTaskDelay(pdMS_TO_TICKS(100));
                    audio_play_set_vol_gain(record_vol);
                    break;
                }
                vTaskDelay(pdMS_TO_TICKS(5));
            }
            rtc_play_status = PLAY_END;
        }
#if USE_SPEEX_STORE_LOCAL_ENABLE
        // 录音回放（Flash模式）：从Flash读取Speex数据
        else
        {
            mprintf("play record voice: %x, %x\r\n",record_play_start_addr, record_play_end_addr);
            record_play_start_addr += WRITE_FLASH_SPEEX_SIZE;
            record_play_end_addr -= WRITE_FLASH_SPEEX_SIZE*2;
            while (record_play_start_addr <= record_play_end_addr)
            {
                if(RETURN_ERR == post_read_flash(speex_encode_buf, record_play_start_addr, WRITE_FLASH_SPEEX_SIZE))
                    mprintf("flash读取失败...-%s %d\r\n",__FUNCTION__, __LINE__);
                for(size_t j = 0; j < WRITE_FLASH_SPEEX_NUM; j++)
                {
                    while (1)
                    {
                        if(speex_request_play_flag)
                        {
                            memcpy(&speex_tmp, &speex_encode_buf[UART_SPEEX_FRAME_WITH_CRC_LEN * j], UART_SPEEX_FRAME_WITH_CRC_LEN);
                            if(speex_tmp[0] == (UART_SPEEX_FRAME_LEN - 1))
                            {
                                if (xQueueSend(gSpeexdecodeDataQueue, speex_tmp, 10) == pdFALSE)
                                    mprintf("----gSpeexdecodeDataQueue send err------\n");
                                vTaskDelay(pdMS_TO_TICKS(15));
                            }
                            break;
                        }
                        else
                        {
                            vTaskDelay(pdMS_TO_TICKS(5));
                        }
                        if(rtc_play_status == PLAY_STOP)
                            break;
                    }
                    if(rtc_play_status == PLAY_STOP)
                        break;
                }
                #if RTC_RECORD_LOG_ON
                mprintf("r_t=%x\r\n",record_play_start_addr);
                #endif
                record_play_start_addr += WRITE_FLASH_SPEEX_SIZE;
                if(rtc_play_status == PLAY_STOP)
                    break;
            }
            memset(speex_encode_buf, 0, sizeof(speex_encode_buf));
            while (1)
            { 
                if(xStreamBufferBytesAvailable(gSpeexPlayStreamBuffer) <= ORIGIN_PCM_FRAME_LEN / 4)
                {
                    xStreamBufferSend(gSpeexPlayStreamBuffer, speex_encode_buf, 512, 1000); 
                    vTaskDelay(pdMS_TO_TICKS(15)); 
                    xStreamBufferReset(gSpeexPlayStreamBuffer);
                    xStreamBufferSend(gSpeexPlayStreamBuffer, speex_encode_buf, 512, 1000); 
                    #if RTC_RECORD_LOG_ON
                    mprintf("播放结束\r\n");
                    #endif
                    #if !RTC_DEMO_ENABLE   // demo模式不与上位机交互,避免ack发送阻塞导致PLAY_END不置位
                    if (record_play_start_addr >= record_play_end_addr)
                        vmup_send_mcu_ack(6);
                    #endif
                    break;
                }
                vTaskDelay(pdMS_TO_TICKS(5));
            }
            rtc_play_status = PLAY_END;
        }
#else
        // 录音回放（UART模式）：数据由speex_decode_task解码，本任务仅管理状态
        else
        {
            while(rtc_play_status == PLAY_START)
            {
                vTaskDelay(pdMS_TO_TICKS(20));
            }
            if(gSpeexdecodeDataQueue)
                xQueueReset(gSpeexdecodeDataQueue);
            if(gSpeexPlayStreamBuffer)
                xStreamBufferReset(gSpeexPlayStreamBuffer);
            #if MSG_COM_USE_UART_EN
            vmup_send_mcu_ack(6);
            #endif
            rtc_play_status = PLAY_END;
        }
#endif
    }
}


/*----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------*/

void vox_deal(void)
{
    extern short ci_agc_get_vox_val();
    static bool vox_flag = 0;
    if(vox_flag != ci_agc_get_vox_val())
    {
        vox_flag = !vox_flag;
        if(vox_flag == 0)
        {
            #if RTC_RECORD_LOG_ON
            mprintf("vox 关... \r\n");
            #endif
            #if MSG_COM_USE_UART_EN
            vmup_send_mcu_ack(0x11);
            #endif
            #if RTC_FLASH_VOX_FUNC_GPIO_DEFAULT
            gpio_set_output_level_single(RTC_FLASH_VOX_FUNC_GPIO_BASE, RTC_FLASH_VOX_FUNC_GPIO_PIN, 1); 
            #endif
            #if RTC_DEMO_ENABLE
            rtc_vox_led_ctrl(1);   // VOX关，VOX指示灯熄灭
            #endif
        }
        else
        {
            #if RTC_RECORD_LOG_ON
            mprintf("vox 开..\r\n");
            #endif
            #if MSG_COM_USE_UART_EN
            vmup_send_mcu_ack(0x10);
            #endif
            #if RTC_FLASH_VOX_FUNC_GPIO_DEFAULT
            gpio_set_output_level_single(RTC_FLASH_VOX_FUNC_GPIO_BASE, RTC_FLASH_VOX_FUNC_GPIO_PIN, 0); 
            #endif
            #if RTC_DEMO_ENABLE
            rtc_vox_led_ctrl(0);   // VOX开，VOX指示灯点亮/高电平
            #endif
        }
    }
}

//录音数据读写flash
void rtc_msg_task(void)
{
    uint8_t volume[2] = {0};
    uint16_t real_len = 0;
    if (CINV_OPER_SUCCESS != cinv_item_read(NVDATA_ID_VOLUME, sizeof(volume), volume, &real_len))
    {
        volume[0] = RTC_HPOUT_DEFAULT_VOL;
        volume[1] = RTC_HPOUT_DEFAULT_VOL;
        cinv_item_init(NVDATA_ID_VOLUME, sizeof(volume), &volume);
    }
    extern uint8_t record_vol;
    record_vol = volume[1];
    audio_play_set_vol_gain(volume[1]);
    mprintf("local voice: %d, record volume: %d\r\n", volume[0], volume[1]);
#if CUSTOMER_PROTOCOL_CLK_GPIO_DEFAULT // 引脚电平协议
    uint8_t rtc_protocol_com_msg_data = 0;
    rtc_protocol_msg_recv_queue = xQueueCreate(5, sizeof(uint8_t));
#else
#if MSG_COM_USE_UART_EN // 串口协议
    com_msg_data_t rtc_protocol_com_msg_data = {0};
    rtc_protocol_msg_recv_queue = xQueueCreate(5, sizeof(com_msg_data_t));
#endif
#endif
#if CUSTOMER_PROTOCOL_CLK_GPIO_DEFAULT || MSG_COM_USE_UART_EN
    if (rtc_protocol_msg_recv_queue == NULL)
    {
        mprintf("rtc_protocol_msg_recv_queue create fail\r\n");
    }
#endif

#if VOX_1_AGC_0 || VOX_1_AGC_1 // vox检测到人声 输出高电平
#if RTC_FLASH_VOX_FUNC_GPIO_DEFAULT
    scu_set_device_gate(RTC_FLASH_VOX_FUNC_GPIO_BASE, ENABLE);                       // 开启PB时钟
    dpmu_set_io_reuse(RTC_FLASH_VOX_FUNC_GPIO, FIRST_FUNCTION);                      // 设置引脚功能复用为GPIO
    dpmu_set_io_direction(RTC_FLASH_VOX_FUNC_GPIO, DPMU_IO_DIRECTION_OUTPUT);        // 设置引脚功能为输出模式
    gpio_set_output_mode(RTC_FLASH_VOX_FUNC_GPIO_BASE, RTC_FLASH_VOX_FUNC_GPIO_PIN); // GPIO的pin脚配置成输出模式
    gpio_set_output_level_single(RTC_FLASH_VOX_FUNC_GPIO_BASE, RTC_FLASH_VOX_FUNC_GPIO_PIN, 1);
#endif
    // init_test_info();
    init_vox_info();
    WebRtcAgc_vox_param_set(vox_info.th * 10000 + 5000, vox_info.wake, vox_info.delay);
#if RTC_RECORD_LOG_ON
    mprintf("WebRtcAgc_vox_param_set %d , %d\r\n", vox_info.th, vox_info.delay);
#endif
#endif
    TickType_t last_time = 0;
    uint8_t cmd_id;
    while (1)
    {
#if MSG_COM_USE_UART_EN
        if (pdPASS == xQueueReceive(rtc_protocol_msg_recv_queue, &rtc_protocol_com_msg_data, 0))
        {
            if (rtc_protocol_com_msg_data.msg_type == VMUP_MSG_TYPE_ERR)
            {
                vmup_send_mcu_ack(4); // 坏包回执,ISR入队哨兵由任务补发
                continue;
            }
            vmup_send_mcu_ack(3); // 收包回执,原UART中断侧直发改任务侧发送,避免与回包锁竞争丢ACK
            mprintf("rtc_protocol_msg_recv_queue msg_cmd %d %d %d", rtc_protocol_com_msg_data.msg_cmd, rtc_protocol_com_msg_data.msg_data[0], rtc_protocol_com_msg_data.msg_data[1]);
            if ((xTaskGetTickCount() - last_time) < (500 / portTICK_PERIOD_MS) && cmd_id == rtc_protocol_com_msg_data.msg_data[1])
            {
                mprintf(" ignore\r\n");
                continue;
            }
            mprintf("\r\n");
            last_time = xTaskGetTickCount();
            cmd_id = rtc_protocol_com_msg_data.msg_data[1];
            switch (rtc_protocol_com_msg_data.msg_cmd)
            {
#if USE_FLASH_RECORD_PLAY_ENABLE
            case 1:
                audio_play_set_vol_gain(volume[0]);
                rtc_play_local_voice_by_id(cmd_id);
                break;
#endif
            case 2:
                audio_play_set_vol_gain(volume[1]);
                switch (cmd_id)
                {
#if USE_FLASH_RECORD_PLAY_ENABLE
                case RTC_CMD_RECORD_START:
                    rtc_record_start();
                    break;
                case RTC_CMD_RECORD_END:
                    rtc_record_end();
                    break;
                case RTC_CMD_PLAY_NEXT:
                    rtc_play_next();
                    break;
                case RTC_CMD_PLAY_PREVIOUS:
                    rtc_play_previous();
                    break;
                case RTC_CMD_PLAY_NEW:
                    rtc_play_new();
                    break;
                case RTC_CMD_PLAY_STOP:
                    rtc_play_stop();
                    break;
                case RTC_CMD_RECORD_PAUSE:
                    rtc_record_pause();
                    break;
                case RTC_CMD_RECORD_RESUME:
                    rtc_record_resume();
                    break;
#endif
                case RTC_CMD_RECORD_MIC:
                    rtc_flash_record_left = 0;
                    break;
                case RTC_CMD_RECORD_DST:
                    rtc_flash_record_left = 1;
                    break;
                default:
                    break;
                }
                break;
            case 3: // vox设置接口
                write_vox_info(cmd_id);
                break;
            case 4: // 开关降噪设置
                audio_play_set_vol_gain(volume[1]);
                switch (cmd_id)
                {
                case 1:
                    mprintf("开降噪\r\n");
                    scu_iis_codec_ad2da_loop(0);
                    break;
                case 2:
                    mprintf("关降噪\r\n");
                    scu_iis_codec_ad2da_loop(1);
                    break;
                case 3:
                    mprintf("上行输入\r\n");
                    break;
                case 4:
                    mprintf("下行输入\r\n");
                    break;
                default:
                    break;
                }
                break;
            case 5:
            {
                // vol 设置1~100,本地播报音量data[0]，回放和其他音量data[1]
                mprintf("set volume local voice vol:%d record voice vol:%d\r\n", rtc_protocol_com_msg_data.msg_data[0], rtc_protocol_com_msg_data.msg_data[1]);
                volume[0] = rtc_protocol_com_msg_data.msg_data[0];
                volume[1] = rtc_protocol_com_msg_data.msg_data[1];
                record_vol = volume[1];
                audio_play_set_vol_gain(record_vol);
                cinv_item_write(NVDATA_ID_VOLUME, sizeof(volume), &volume);
            }
            break;
            }
        }
#endif
#if VOX_1_AGC_0 || VOX_1_AGC_1
        vox_deal();
#endif
        vTaskDelay(pdMS_TO_TICKS(16));
    }
}

void rtc_record_task_init(void)
{
    #if RTC_DEMO_ENABLE
    rtc_record_led_init();
    #endif
    #if USE_SPEEX_STORE_LOCAL_ENABLE
    uint8_t buf = 0;
    uint16_t len = 0;
    //获取可用flash起始地址及大小
    partition_table_t * partition_table = get_partition_table();
    record_flash_start_addr = (partition_table->user_file_offset + partition_table->user_file_size + ERASE_4K - 1) & ~(ERASE_4K - 1);
    flash_available_offset = record_flash_start_addr;
    uint32_t tmp = partition_table->nv_data_offset - ERASE_4K*RECORD_HEAD_INFO_PAGE;
    CI_ASSERT(tmp > RECORD_HEAD_INFO_ADDR, "\n");
    head_cover_end_addr = RECORD_HEAD_INFO_ADDR + ERASE_4K*RECORD_HEAD_INFO_PAGE;
    //nv data记录该设备是否第一次使用
    if (CINV_OPER_SUCCESS != cinv_item_read(NVDATA_ID_RTC_FLASH_EFUSE_INFO, sizeof(int8_t), &buf, &len))
    {
        mprintf("no record info\r\n");
        cinv_item_ret_t cinv_item_ret = cinv_item_init(NVDATA_ID_RTC_FLASH_EFUSE_INFO, sizeof(record_info_t),NULL);
        vTaskDelay(pdMS_TO_TICKS(AUDIO_IN_BUFFER_NUM * 16));    //等待rtc_voice_tmp_buffer播报缓冲
        post_erase_flash(RECORD_HEAD_INFO_ADDR, ERASE_4K*RECORD_HEAD_INFO_PAGE);
        rtc_record_data_init(flash_available_offset);
        head_cover_addr = RECORD_HEAD_INFO_ADDR;
        updata_rtc_record_info();
        print_rtc_flash_record_play_info();
    }else
    {
        // mprintf("RTC_FLASH_EFUSE_INFO cinv_item_read success \r\n");
        uint32_t total_record_number = ERASE_4K*RECORD_HEAD_INFO_PAGE/sizeof(rtc_flash_record_play_info_t);
        #if RTC_RECORD_LOG_ON
        mprintf("start find recnet record number %d\r\n", total_record_number);
        #endif
        for(int i = 0; i < total_record_number; i++)
        {
            post_read_flash(&rtc_record_info, RECORD_HEAD_INFO_ADDR+i*sizeof(rtc_flash_record_play_info_t), sizeof(rtc_flash_record_play_info_t));
            if(rtc_record_info.write_addr == 0xffffffff) //没有信息了
            {
                post_read_flash(&rtc_record_info, RECORD_HEAD_INFO_ADDR+(i-1)*sizeof(rtc_flash_record_play_info_t), sizeof(rtc_flash_record_play_info_t));
                head_cover_addr = RECORD_HEAD_INFO_ADDR + i*sizeof(rtc_flash_record_play_info_t);
                #if RTC_RECORD_LOG_ON
                mprintf("find recnet record number %d  %x\r\n", i, head_cover_addr);
                #endif
                break;
            }
            uint16_t crc = crc16_ccitt(0, &rtc_record_info, sizeof(rtc_flash_record_play_info_t)-2);
            if(rtc_record_info.crc != crc)
            {
                #if RTC_RECORD_LOG_ON
                mprintf("crc error ,find recnet record number %d  %x\r\n", i, head_cover_addr);
                #endif
                post_erase_flash(RECORD_HEAD_INFO_ADDR, ERASE_4K*RECORD_HEAD_INFO_PAGE);
                if(i == 0)
                {
                    rtc_record_data_init(flash_available_offset);
                }
                else
                    post_read_flash(&rtc_record_info, RECORD_HEAD_INFO_ADDR+(i-1)*sizeof(rtc_flash_record_play_info_t), sizeof(rtc_flash_record_play_info_t));
                head_cover_addr = RECORD_HEAD_INFO_ADDR;
                updata_rtc_record_info();
                break;
            }
        }
        check_rtc_record_data();
        if ((rtc_record_info.write_addr < record_flash_start_addr)
            || (rtc_record_info.write_addr > RECORD_HEAD_INFO_ADDR)
            || (rtc_record_info.write_addr % WRITE_FLASH_SPEEX_SIZE != 0))
        {
            mprintf("Invalid record info write_addr: 0x%x, reset from start\r\n", rtc_record_info.write_addr);
            reset_rtc_record_index(rtc_record_info.write_index);   // 作废当前写索引对应的段，为新录音腾出干净起点
            rtc_record_info.write_addr = flash_available_offset;
            updata_rtc_record_info();
        }
    }
    memcpy(&rtc_play_info, &rtc_record_info, sizeof(rtc_flash_record_play_info_t));
    find_new_play_index();
    #endif

    //播放状态管理任务
    xTaskCreate(rtc_flash_record_task,"rtc_flash_record_task",  512 + (WRITE_FLASH_SPEEX_NUM*UART_SPEEX_FRAME_LEN) / 4 , NULL, 4, NULL);
    xTaskCreate(rtc_flash_play_task,"rtc_flash_play_task",  490, NULL, 4, NULL);
    #if TEST_RECORD
    xTaskCreate(rtc_test_task,"rtc_test_task", 256, NULL, 4, NULL);
    #endif
}

#define NVDATA_ID_VOX_INFO 0x90000001 
cinv_item_ret_t init_vox_info()
{
	uint16_t real_len = 0;
	cinv_item_ret_t ret;
 	ret = cinv_item_read(NVDATA_ID_VOX_INFO, sizeof(vox_info_t), &vox_info, &real_len);
    if(CINV_OPER_SUCCESS != ret)
    {
        vox_info.th = 0;
		vox_info.wake = 3;
		vox_info.delay = 1;
        ret = cinv_item_init(NVDATA_ID_VOX_INFO, sizeof(vox_info_t), &vox_info);
    }
	return ret;
}

cinv_item_ret_t write_vox_info(uint8_t data)
{
    switch(data)
    {
        case 0xE0 ... 0xEF: //设置vox启动延迟
            vox_info.wake = data - 0xE0 + 1;
            break;

        case 0xF0 ... 0xF8: //设置vox阈值
            vox_info.th = 0xF8 - data;
            break;

        case 0xF9 ... 0xFD: //设置休眠延迟
            vox_info.delay = (data - 0xF9)/2 + 1;
            break;

        default:
            return CINV_OPER_FAILED;
    }
    WebRtcAgc_vox_param_set(vox_info.th*10000 + 5000, vox_info.wake, vox_info.delay);
    mprintf("WebRtcAgc_vox_param_set %d , %d  %d\r\n", vox_info.th, vox_info.wake, vox_info.delay);
	return cinv_item_write(NVDATA_ID_VOX_INFO, sizeof(vox_info_t), &vox_info);
}

#define NVDATA_ID_TEST_INFO 0x90000002 

cinv_item_ret_t init_test_info()
{
	uint16_t real_len = 0;
	cinv_item_ret_t ret;
 	ret = cinv_item_read(NVDATA_ID_TEST_INFO, sizeof(test_info_t), &test_info, &real_len);
    if(CINV_OPER_SUCCESS != ret)
    {
        test_info.w_full = 0;
		test_info.reset = 0;
        ret = cinv_item_init(NVDATA_ID_TEST_INFO, sizeof(test_info_t), &test_info);
    }
    else
    {
        test_info.reset++;
        cinv_item_write(NVDATA_ID_TEST_INFO, sizeof(test_info_t), &test_info);
    }
    mprintf("test_info w_full %d,  reset %d.......\r\n", test_info.w_full, test_info.reset);
	return ret;
}

cinv_item_ret_t write_test_info()
{
    uint16_t real_len = 0;
    cinv_item_write(NVDATA_ID_TEST_INFO, sizeof(test_info_t), &test_info);
    cinv_item_read(NVDATA_ID_TEST_INFO, sizeof(test_info_t), &test_info, &real_len);
    mprintf("write_test_info w_full %d,  reset %d.......\r\n", test_info.w_full, test_info.reset);
	return CINV_OPER_SUCCESS;
}



_XIF_ void rtc_test_task(void)
{
    vTaskDelay(pdMS_TO_TICKS(1000));
#if UART_SPEEX_TEST_MODE == 1
    mprintf("=== UART录音发送板：开始录音 ===\r\n");
    rtc_record_start();
#elif UART_SPEEX_TEST_MODE == 2
    mprintf("=== UART接收播放板：开始播放 ===\r\n");
    rtc_play_new();
#else
    vTaskDelay(pdMS_TO_TICKS(5000));
    com_msg_data_t send_packet;
    send_packet.msg_type = 0;
    send_packet.msg_cmd = 2;
    while(1)
    {
        //rtc_record_start();
        send_packet.msg_data[1] = 1;
        if (xQueueSend(rtc_protocol_msg_recv_queue, &send_packet, 0) == pdFALSE)
            mprintf("----rtc_protocol_msg_recv_queue send err------\n");
        vTaskDelay(pdMS_TO_TICKS(25000));
        send_packet.msg_data[1] = 2;
        if (xQueueSend(rtc_protocol_msg_recv_queue, &send_packet, 0) == pdFALSE)
            mprintf("----rtc_protocol_msg_recv_queue send err------\n");
        vTaskDelay(pdMS_TO_TICKS(5000));
        //write_test_info();
    }
#endif
    vTaskDelete(NULL);
}