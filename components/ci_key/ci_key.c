#include "ci_key.h"
#include "ci_log.h"
#include "ci13lc_gpio.h"
#include "ci13lc_dpmu.h"
#include "system_msg_deal.h"
#include "FreeRTOS.h"
#include "task.h"
#include "timers.h"
#include "ci_dpmu.h"
#include "codec_manager.h"
#include "semphr.h"
#include "user_config.h"
#include "ci_flash_record_play_handle.h"

static SemaphoreHandle_t denoise_convert_mutex;

// 播放键循环计数：0播放 1下一个；按键开始录音时清零，保证录音后首次按播放键先播最新录音。与录音键逻辑相互独立
uint8_t key_func_state = 0;


_XIF_ void denoise_convert_mutex_creat(void)
{
    denoise_convert_mutex = xSemaphoreCreateMutex();

    if (NULL == denoise_convert_mutex) 
    {
        mprintf("%s, error\n",__func__);
    }
    // cinv_log_debug("%s\n",__func__);
}


_XIF_ void denoise_convert_mutex_take(void)
{
    if (taskSCHEDULER_RUNNING == xTaskGetSchedulerState()) 
    {
        if (xSemaphoreTake(denoise_convert_mutex, portMAX_DELAY) == pdFALSE)
        {
            mprintf("%s, error\n",__func__);
        }
        // cinv_log_debug("%s\n",__func__);
    }
}


_XIF_ void denoise_convert_mutex_give(void)
{
    if (taskSCHEDULER_RUNNING == xTaskGetSchedulerState()) 
    {
        if (xSemaphoreGive(denoise_convert_mutex) == pdFALSE) 
        {
            mprintf("%s, error\n",__func__);
        }
        // cinv_log_debug("%s\n",__func__);
    }
}
/**
 * @brief 初始化按键，初始化按键中断，主要初始化ADC
 *
 */

static uint8_t rtc_uplink_switch_status = 1; // 如果是下拉，默认配置为0
static uint8_t rtc_denoise_func_status = 1;
static uint8_t rtc_user_key_func_status = 1;


_XIF_ void denoise_enable_up(void) //降噪开_上行
{
        mprintf("降噪开_上行  %s %d\n", __FUNCTION__, __LINE__);
        cm_set_codec_alc(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,ENABLE); //开ALC
        inner_codec_set_mic_gain(INNER_CODEC_LEFT_CHA,INNER_CODEC_MIC_AMP_12dB ); //注意与.codec_gain.codec_adc_mic_amp_l一样
        inner_codec_adc_dig_gain_set(INNER_CODEC_LEFT_CHA,6); //注意与.codec_gain.dig_gain_l一样
        denoise_func_check(0);
        cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA, RTC_HPOUT_DEFAULT_VOL);
        scu_iis_codec_ad2da_loop(0); 
}

/////////////////////////////////////////////////////////////////
_XIF_ void denoise_disable_up(void) //关降噪_上行 /解决客户反馈上行电流大问题
{
        mprintf("降噪关_上行  %s %d\n", __FUNCTION__, __LINE__);
        cm_set_codec_alc(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,DISABLE);
        cm_set_codec_adc_gain(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,0);   
        inner_codec_set_mic_gain(INNER_CODEC_LEFT_CHA,INNER_CODEC_MIC_AMP_12dB);     //不可更改，输入输出幅度一样，对讲机综测仪测试OK
        inner_codec_adc_dig_gain_set(INNER_CODEC_LEFT_CHA,16); //不可更改，输入输出幅度一样，对讲机综测仪测试OK
        denoise_func_check(0);
        cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA, 37);//不可更改，输入输出幅度一样  最大200MV后截胡
        scu_iis_codec_ad2da_loop(1);  
        // convert_left_and_right(true);

}

_XIF_ void denoise_enable_down(void) //降噪开_下行
{
        mprintf("降噪开_下行  %s %d\n", __FUNCTION__, __LINE__);
        cm_set_codec_alc(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,ENABLE); //开ALC
        inner_codec_set_mic_gain(INNER_CODEC_LEFT_CHA,INNER_CODEC_MIC_AMP_12dB );//注意与.codec_gain.codec_adc_mic_amp_l一样
        inner_codec_adc_dig_gain_set(INNER_CODEC_LEFT_CHA,6);//注意与.codec_gain.dig_gain_l一样
        //denoise_func_check(1);
        cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA, 80);
        scu_iis_codec_ad2da_loop(0); 
}





_XIF_ void denoise_disable_down(void) //关降噪_下行/解决客户反馈上行电流大问题
{
        mprintf("降噪关_下行  %s %d\n", __FUNCTION__, __LINE__); 
        cm_set_codec_alc(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,DISABLE);
        cm_set_codec_adc_gain(HOST_MIC_RECORD_CODEC_ID,CM_CHA_LEFT,0);   
        inner_codec_set_mic_gain(INNER_CODEC_LEFT_CHA,INNER_CODEC_MIC_AMP_6dB); //不可更改，输入输出幅度一样，对讲机综测仪测试OK
        inner_codec_adc_dig_gain_set(INNER_CODEC_LEFT_CHA,3); //不可更改，输入输出幅度一样 ，对讲机综测仪测试OK，1V输入
        denoise_func_check(0);
        cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA,80);//不可更改，输入输出幅度一样  音量为80.，下行对讲机综测仪测试OK，1V输入
        scu_iis_codec_ad2da_loop(1); 
}


_XIF_ void codec_dac_gain_1(void) //关降噪_下行/解决客户反馈上行电流大问题
{
        mprintf("输出音频1  %s %d\n", __FUNCTION__, __LINE__); 
        cm_set_codec_dac_gain(PLAY_CODEC_ID, CM_CHA_TWO_CHA,1);//不可更改，输入输出幅度一样  音量为80.，下行对讲机综测仪测试OK，1V输入

}


void ci_key_io_init(void)
{
    denoise_convert_mutex_creat();

#if RTC_UPLINK_SWITCH_GPIO_DEFAULT      
    scu_set_device_gate(RTC_UPLINK_SWITCH_GPIO_BASE, ENABLE);
    dpmu_set_io_pull(RTC_UPLINK_SWITCH_GPIO, DPMU_IO_PULL_UP); // 默认拉高
    dpmu_set_io_reuse(RTC_UPLINK_SWITCH_GPIO, FIRST_FUNCTION);
    gpio_set_input_mode(RTC_UPLINK_SWITCH_GPIO_BASE, RTC_UPLINK_SWITCH_GPIO_PIN);

#endif

#if RTC_DENOISE_FUNC_GPIO_DEFAULT
    scu_set_device_gate(RTC_DENOISE_FUNC_GPIO_BASE, ENABLE);
    dpmu_set_io_pull(RTC_DENOISE_FUNC_GPIO, DPMU_IO_PULL_UP);
    dpmu_set_io_reuse(RTC_DENOISE_FUNC_GPIO, FIRST_FUNCTION);
    gpio_set_input_mode(RTC_DENOISE_FUNC_GPIO_BASE, RTC_DENOISE_FUNC_GPIO_PIN);
#endif

#if RTC_USER_KEY_FUNC_GPIO_DEFAULT
    scu_set_device_gate(RTC_USER_KEY_FUNC_GPIO_BASE, ENABLE);
    dpmu_set_io_pull(RTC_USER_KEY_FUNC_GPIO, DPMU_IO_PULL_UP);
    dpmu_set_io_reuse(RTC_USER_KEY_FUNC_GPIO, FIRST_FUNCTION);
    gpio_set_input_mode(RTC_USER_KEY_FUNC_GPIO_BASE, RTC_USER_KEY_FUNC_GPIO_PIN);
#endif

//     scu_set_device_gate(PA, ENABLE);        // 开启PB时钟
//     dpmu_set_io_reuse(PA7, FIRST_FUNCTION);               // 设置引脚功能复用为GPIO
//     dpmu_set_io_direction(PA7, DPMU_IO_DIRECTION_OUTPUT); // 设置引脚功能为输出模式
//     dpmu_set_io_pull(PA7, DPMU_IO_PULL_DISABLE);             // 设置关闭上下拉
//     gpio_set_output_mode(PA, pin_7);                      // GPIO的pin脚配置成输出模式
//    // gpio_set_output_level_single(PA, pin_7,1);            //输出高电平
//    gpio_set_output_level_single(PA, pin_7,0);            //输出低电平

}

/**
 * 测试上电时间
 *
 */
void system_start_time_test(void)
{
#if 1
    scu_set_device_gate((unsigned int)PC, ENABLE);        // 开启PB时钟
    dpmu_set_io_reuse(PC4, SECOND_FUNCTION);               // 设置引脚功能复用为GPIO
    dpmu_set_io_direction(PC4, DPMU_IO_DIRECTION_OUTPUT); // 设置引脚功能为输出模式
    dpmu_set_io_pull(PC4, DPMU_IO_PULL_UP);             // 设置关闭上下拉
    gpio_set_output_mode(PC, pin_4);                      // GPIO的pin脚配置成输出模式
    gpio_set_output_level_single(PC, pin_4, 1);           // 输出高电平
    // gpio_set_output_level_single(PB,pin_4,0);          //输出低电平
    mprintf("GPIO-TEST:%s   %d\n", __func__, __LINE__);
#endif
}



/************************ 函数实现 ************************/

_XIF_ void Key_GPIO_Init(void)
{
#if RTC_DEMO_ENABLE
    scu_set_device_gate(RTC_RECODE_SWITCH_GPIO_BASE, ENABLE);
    dpmu_set_io_reuse(RTC_RECODE_SWITCH_GPIO, FIRST_FUNCTION);
    dpmu_set_io_pull(RTC_RECODE_SWITCH_GPIO, DPMU_IO_PULL_UP); // 默认拉高，复用配置之后设置避免上拉被覆盖
    gpio_set_input_mode(RTC_RECODE_SWITCH_GPIO_BASE, RTC_RECODE_SWITCH_GPIO_PIN);
    // gpio_get_input_level_single(RTC_RECODE_SWITCH_GPIO_BASE, RTC_RECODE_SWITCH_GPIO_PIN);   // 读取当前电平

    scu_set_device_gate(RTC_AUDIO_PLAY_GPIO_BASE, ENABLE);
    dpmu_set_io_reuse(RTC_AUDIO_PLAY_GPIO, FIRST_FUNCTION);
    dpmu_set_io_pull(RTC_AUDIO_PLAY_GPIO, DPMU_IO_PULL_UP); // 默认拉高，复用配置之后设置避免上拉被覆盖
    gpio_set_input_mode(RTC_AUDIO_PLAY_GPIO_BASE, RTC_AUDIO_PLAY_GPIO_PIN);
    // gpio_get_input_level_single(RTC_AUDIO_PLAY_GPIO_BASE, RTC_AUDIO_PLAY_GPIO_PIN);   // 读取当前电平

    scu_set_device_gate(RTC_DENOISE_KEY_GPIO_BASE, ENABLE);
    dpmu_set_io_reuse(RTC_DENOISE_KEY_GPIO, FIRST_FUNCTION);
    dpmu_set_io_pull(RTC_DENOISE_KEY_GPIO, DPMU_IO_PULL_UP); // 默认拉高，复用配置之后设置避免上拉被覆盖
    gpio_set_input_mode(RTC_DENOISE_KEY_GPIO_BASE, RTC_DENOISE_KEY_GPIO_PIN);
#endif

}

void Key_Function_Init(void)
{
    // 1. 初始化GPIO
    Key_GPIO_Init();
    mprintf("按键功能初始化成功！\r\n");
}


/**
 * @brief a sample code key infomation printf
 *
 * @param key_msg
 */
void key_info_show(sys_msg_key_data_t *key_msg)
{
    //mprintf("HEMY-%s %d\n", __FUNCTION__, __LINE__);
    if (key_msg->key_index != KEY_NULL)
    {
        ci_loginfo(LOG_USER, "key_value is 0x%x ", key_msg->key_index);
        if (MSG_KEY_STATUS_PRESS == key_msg->key_status)
        {
            ci_loginfo(LOG_USER, "status : press down\n");
        }
        else if (MSG_KEY_STATUS_PRESS_LONG == key_msg->key_status)
        {
            ci_loginfo(LOG_USER, "status : long press\n");
        }
        else if (MSG_KEY_STATUS_RELEASE == key_msg->key_status)
        {
            ci_loginfo(LOG_USER, "status : release\n");
        }
        if (key_msg->key_status == MSG_KEY_STATUS_RELEASE)
        {
            ci_loginfo(LOG_USER, "按键时间为：%d ms\n", key_msg->key_time_ms);
        }
        /*user code*/
    }
}

_XIF_ uint8_t get_key_status()
{
    uint8_t status, ret;
    #if !RTC_UPLINK_SWITCH_GPIO_DEFAULT&&!RTC_DENOISE_FUNC_GPIO_DEFAULT
    return 4;
    #endif

    #if RTC_DENOISE_FUNC_GPIO_DEFAULT
    ret = gpio_get_input_level_single(RTC_DENOISE_FUNC_GPIO_BASE, RTC_DENOISE_FUNC_GPIO_PIN);      //是否开降噪
    #else
    ret = 1;
    #endif
    #if RTC_UPLINK_SWITCH_GPIO_DEFAULT
    status = gpio_get_input_level_single(RTC_UPLINK_SWITCH_GPIO_BASE, RTC_UPLINK_SWITCH_GPIO_PIN); //上行和下行
    #else
    status = 0;
    #endif
    ret += (status<<1);
    return ret;
}

void rtc_key_handle(gpio_base_t base, int pins)
{
    mprintf("rtc_key_handle = 0x%x, %d\n", base, pins);
}

/**
 * @brief 独立短按检测状态机：消抖确认按下后，检测到释放时返回一次true
 *
 * @param gpio_base        按键GPIO基地址
 * @param pin              按键GPIO引脚
 * @param state            该按键的状态机状态存储（各按键必须独立）
 * @param press_start_tick 该按键的按下时刻存储（各按键必须独立）
 * @return true=完成一次"按下-释放"短按事件
 */
_XIF_ static bool key_short_press_detected(gpio_base_t gpio_base, gpio_pin_t pin,
                                           Key_StateTypeDef* state, TickType_t* press_start_tick)
{
    uint8_t key_level = gpio_get_input_level_single(gpio_base, pin);
    TickType_t current_tick = xTaskGetTickCount();

    switch (*state)
    {
        case KEY_STATE_IDLE:
            // 检测到按下，记录时刻进入消抖
            if (key_level == KEY_PRESS_LEVEL)
            {
                *press_start_tick = current_tick;
                *state = KEY_STATE_DEBOUNCE;
            }
            break;

        case KEY_STATE_DEBOUNCE:
            // 消抖时间到：仍按下则确认，否则视为抖动
            if ((current_tick - *press_start_tick) >= pdMS_TO_TICKS(KEY_DEBOUNCE_TIME))
            {
                *state = (key_level == KEY_PRESS_LEVEL) ? KEY_STATE_PRESS_WAIT : KEY_STATE_IDLE;
            }
            break;

        case KEY_STATE_PRESS_WAIT:
            // 释放即触发短按事件
            if (key_level != KEY_PRESS_LEVEL)
            {
                *state = KEY_STATE_IDLE;
                return true;
            }
            break;

        default:
            *state = KEY_STATE_IDLE;
            break;
    }
    return false;
}

/**
 * @brief 按键检测任务，10ms周期轮询，编译分支区分正式板/演示板功能
 *
 * 1. #if (!RTC_DEMO_ENABLE)：正式板走拨码开关状态切换+用户键(PA7)降噪通断；
 *    演示板走录音键(PA5)开始/结束录音、播放键(PA4)播放最新/下一个录音；
 * 2. #if RTC_DENOISE_KEY_GPIO_DEFAULT：降噪键(PA6)短按切换降噪开关；
 * 各分支互不依赖，只在其对应宏开启时编译；demo各键仅支持短按。
 */
void ci_key_process()
{
#if (!RTC_DEMO_ENABLE)
    /* 正式板：拨码开关组合状态 */
    static uint8_t status = 0xff;
    static bool change_io = false; // 两次采样一致才确认切换
#if RTC_USER_KEY_FUNC_GPIO_DEFAULT
    static uint8_t key_status = 0xff;
    static bool key_change_io = false;
    static int LED_OUT_Level = 1;
#endif
#else
/* 演示板：各按键独立状态机与功能切换状态 */
#if RTC_RECODE_GPIO_DEFAULT
    static Key_StateTypeDef record_key_state = KEY_STATE_IDLE;
    static TickType_t record_key_press_start_tick = 0;
    static uint8_t record_key_func_state = 0; // 0:下一次按下开始录音
#endif
#if RTC_AUDIO_PLAY_GPIO_DEFAULT
    static Key_StateTypeDef play_key_state = KEY_STATE_IDLE;
    static TickType_t play_key_press_start_tick = 0;
#endif
#endif

#if RTC_DENOISE_KEY_GPIO_DEFAULT
    static Key_StateTypeDef denoise_key_state = KEY_STATE_IDLE;
    static TickType_t denoise_key_press_start_tick = 0;
    static uint8_t denoise_key_func_state = 0; // 0:下一次按下开降噪
#endif

    while (1)
    {
#if (!RTC_DEMO_ENABLE)
        /* 正式板：上下行/降噪拨码开关检测 */
        uint8_t status_new = get_key_status();
        if (status != status_new)
        {
            if (!change_io)
                change_io = true;
            else
            {
                change_io = false;
                mprintf("status %d to %d\r\n", status, status_new);
                status = status_new;
                switch (status)
                {
                case 0:
                    codec_dac_gain_1();
                    break;

                case 1:
                    denoise_enable_down();
                    break;

                case 2:
                    denoise_disable_up();
                    break;

                case 3:
                    denoise_enable_up();
                    break;
                }
            }
        }

#if RTC_USER_KEY_FUNC_GPIO_DEFAULT
        /* 正式板：用户按键，短按切换AD-DA直通/降噪 */
        uint8_t key_status_new = gpio_get_input_level_single(RTC_USER_KEY_FUNC_GPIO_BASE, RTC_USER_KEY_FUNC_GPIO_PIN);
        if (key_status != key_status_new)
        {
            if (!key_change_io)
                key_change_io = true;
            else
            {
                key_change_io = false;
                mprintf("key status %d to %d\r\n", key_status, key_status_new);
                key_status = key_status_new;
                if (key_status == 0)
                {
                    if (LED_OUT_Level)
                    {
                        mprintf("降噪关AD-DA:  %s %d\n", __FUNCTION__, __LINE__);
                        scu_iis_codec_ad2da_loop(1);
                        LED_OUT_Level = 0;
                    }
                    else
                    {
                        mprintf("降噪开: %s %d\n", __FUNCTION__, __LINE__);
                        scu_iis_codec_ad2da_loop(0);
                        convert_left_and_right(false);
                        LED_OUT_Level = 1;
                    }
                }
            }
        }
#endif
#else
        /* 演示板：录音键，短按开始/结束录音 */
        if (key_short_press_detected(RTC_RECODE_SWITCH_GPIO_BASE, RTC_RECODE_SWITCH_GPIO_PIN,
                                     &record_key_state, &record_key_press_start_tick))
        {
            if (record_key_func_state)
            {
                mprintf("结束录音\r\n");
                rtc_record_end();
            }
            else
            {
                mprintf("开始录音\r\n");
                rtc_record_start();
                key_func_state = 0; // 开始录音时复位播放键计数，保证录音后首次按播放键先播最新录音
            }
            record_key_func_state = !record_key_func_state;
        }

        /* 演示板：播放键，短按播放最新/下一个录音 */
        if (key_short_press_detected(RTC_AUDIO_PLAY_GPIO_BASE, RTC_AUDIO_PLAY_GPIO_PIN,
                                     &play_key_state, &play_key_press_start_tick))
        {
            if (key_func_state)
            {
                mprintf("播放下一个录音\r\n");
                rtc_play_next();
            }
            else
            {
                mprintf("开始播放录音\r\n");
                rtc_play_new();
                key_func_state = !key_func_state;
            }
        }

        /* 降噪键，短按切换降噪开关 */
        if (key_short_press_detected(RTC_DENOISE_KEY_GPIO_BASE, RTC_DENOISE_KEY_GPIO_PIN,
                                     &denoise_key_state, &denoise_key_press_start_tick))
        {
            if (denoise_key_func_state)
            {
                mprintf("关降噪\r\n");
                convert_left_and_right(true);
            }
            else
            {
                mprintf("开降噪\r\n");
                convert_left_and_right(false);
            }
            denoise_key_func_state = !denoise_key_func_state;
        }
#endif

        vTaskDelay(pdMS_TO_TICKS(KEY_TASK_DELAY_TIME));
    }
}

/*串口测试任务*/
#if 0

#include "ci13lc_uart.h"
extern unsigned char buf_recv[32];
int length = 0;
void UART0_IRQHandler(void)
{
    /*发送数据*/
    if (UART0->UARTMIS & (1UL << UART_TXInt))
    {
        ;
    }
    /*接受数据*/
    if (UART0->UARTMIS & (1UL << UART_RXInt))
    {
        //here FIFO DATA must be read out
        buf_recv[length] = UartPollingReceiveData(UART0);
        length ++;
    }
    UART_IntClear(UART0,UART_AllInt);
}

void ci_uart_test(void)
{
    mprintf("ci_uart_test\r\n");
    int i = 0;
    pad_config_for_uart(UART0);
    //初始化UART0(中断模式)
    UARTInterruptConfig(UART0,UART_BaudRate9600);
    //初始化发送接收数据数组
    for(i = 0;i < 32;i++)
    {
        buf_send[i] = i;
    }
    //发送数据：每次发送一个byte
    for(i=0;i<32;i++)
    {
        UartPollingSenddata(UART1,buf_send[i]);
    }
    //比较接收发送数据是否相等
    for(i = 0;i < 32;i++)
    {
        if(buf_send[i] != buf_recv[i])
        {
            mprintf("Comparison of the Data Fail\n");
            while(1);
        }
    }
    mprintf("Comparison of the Data Successful\n");

    while(1);
    vTaskDelay(pdMS_TO_TICKS(10));

}

#endif

void ci_key_init(void)
{
    /*io 按键初始化*/
    ci_key_io_init();
    Key_Function_Init();
    xTaskCreate(ci_key_process,"ci_key_process", 400, NULL, 4, NULL);
   // xTaskCreate(ci_uart_test,"ci_uart_test", 400, NULL, 4, NULL);
}
