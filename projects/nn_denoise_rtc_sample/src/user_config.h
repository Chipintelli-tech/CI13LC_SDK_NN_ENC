#ifndef __USER_CONFIG_H__
#define __USER_CONFIG_H__

#define CI_CHIP_TYPE                       13322

// #define BOARD_CONFIG_FILE                "CI-F32XGT01D-V10.h"
#define BOARD_CONFIG_FILE                  "CI-F32XGS01S-V10.h"   // 通话降噪模块，MUTE为PA2(加了上下行选择要屏蔽)，与串口1改为PA7,PB0

// 麦克风引脚配置
#define MIC_DIFF_SINGLE                    0                       // MIC是否差分输入 0:差分 1:单端

// 系统主时钟频率配置
#define MAIN_FREQUENCY                     220000000               // 主频率配置

#define USE_INNER_LDO3                     1                       // 1:内置LDO功耗高 0:外置LDO功耗低

#define PCM_DATA_CHECK                     0                       // 降噪后音频检测(解决电流声)，建议下行才打开
#define CONFIG_CI_LOG_UART                 HAL_UART0_BASE          // log输出串口
#define RTC_EQ_UART_PORT                   HAL_UART2_BASE          // 通话降噪EQ参数配置串口

#define MSG_COM_USE_UART_EN                1                       // 语音模块通信协议 0:关闭 1:开启
#define UART_PROTOCOL_NUMBER               HAL_UART1_BASE          // 语音模块协议串口
#define UART_PROTOCOL_BAUDRATE             UART_BaudRate115200     // 语音模块协议波特率
#define UART_PROTOCOL_VER                  2                       // 协议版本 1:一代 2:二代 255:平台生成

#define DEFAULT_MODEL_GROUP_ID             1                       // 模型ID

// 播放器配置
#define AUDIO_PLAYER_ENABLE                0                       // 音频播放器 0:不启用 1:启用
#define PLAYER_CONTROL_PA                  0                       // 是否由播放器控制功放开关

#define VOLUME_MAX                         7                       // 音量上限
#define VOLUME_MIN                         1                       // 音量下限
#define VOLUME_DEFAULT                     5                       // 默认音量

#if AUDIO_PLAYER_ENABLE
#define USE_PROMPT_DECODER                 1                       // 播放器是否支持prompt解码器
#define USE_MP3_DECODER                    1                       // 是否加入mp3解码器
#define AUDIO_PLAY_SUPPT_MP3_PROMPT        1                       // 是否开启mp3提示音
#endif

//通话降噪相关
#define DENOISE_STRENGTH_ADAPT_ENABLE      1                       //降噪强度自适应调整模式，需在ci_ssp_config.h配置降噪模块中配置自适应模式具体参数

#define USE_AHS_MODULE                     0                       //使用啸叫抑制模块:1开启，0关闭

#define VOX_0_AGC_1                        0                       // 关闭声音触发检测、使用自动增益控制
#define VOX_1_AGC_0                        0                       // 使用声音触发检测、关闭自动增益控制
#define VOX_1_AGC_1                        0                       // 使用声音触发检测、自动增益控制
#if VOX_0_AGC_1 || VOX_1_AGC_0 || VOX_1_AGC_1
#define USE_AGC_MODULE                     1                       // 1开启，0关闭,VOX开启时需要开启AGC
#else 
#define USE_AGC_MODULE                     0                       // 1开启，0关闭,VOX开启时需要开启AGC
#endif
#define AGC_EXPAND_AGIN                    20                      // AGC作用在输入信号上的最大增益，范围[0,90]
#define AGC_TARGET_dB                      3                       // 输出信号目标电平，范围[0,31]
#define AGC_MIN_NRG_TERM                   700                     // 快速下降阈值

#define USE_DRC_MODULE                     0                       // 动态范围压缩模块 0:关闭 1:开启
#define USE_EQ_MODULE                      0                       // 均衡器算法模块 0:关闭 1:开启
#define SYS_BOOT_READ_EQ_DRC_FROM_NV       1                       // 开机从nv读EQ/DRC数据，无则加载代码中固定参数

#define USE_OUTPUT_BANDWIDTH               8000                    // 输出带宽 4000:4kHz 8000:8kHz
#define HPF_FILTER_CUT_OFF_FREQ            200                     // fft_hpf 输入信号高通滤波截止频率

#define SYS_BOOT_AUDIO_DATA_PREPROCESS     0                       // 开机音频数据预处理-通话降噪工程专用

#define USE_HP_OUT_PRE_RSLT_AUDIO          1                       // 通话降噪结果通过HPOUT输出
#define USE_IIS0_AUDIO_IN_SPEAKER_OUT      0                       // IIS0采音通过SPEAKER输出
#define USE_IIS0_AUDIO_IN_SPEAKER_OUT_MODE 0                       // 1-slave 0-master，语音芯片默认做主
#define USE_UART_SEND_PRE_RSLT_AUDIO       0                       // 是否通过UART送出语音数据

#if USE_UART_SEND_PRE_RSLT_AUDIO || USE_PRE_RSLT_AUDIO_SWITCH_KEY_ENABLE
#define UART_PRE_RSLT_AUDIO_TX_NUMBER      (HAL_UART2_BASE)        // 通过串口输出音频数据串口号
#define UART_PRE_RSLT_AUDIO_TX_BAUDRATE    (UART_BaudRate1M)       // 通过串口输出音频数据波特率
#endif
/* FLASH录音播放功能，通过makefile的CI_RTC_TYPE配置：
   0: 开启录音并加密固件
   1: 关闭录音且不加密固件 */
#if USE_FLASH_RECORD_PLAY_ENABLE
#define USE_HP_OUT_PRE_RSLT_AUDIO          1                       // 通话降噪结果通过HPOUT输出
#define IF_16K_DOWNSAMPLE_TO_8K            1                       // 音频16K降8K输出-录音使用
#define USE_UART_SEND_SPEEX_ENABLE         1                       // speex编码使能
#define USE_UART_RCV_PLAY_SPEEX_ENABLE     1                       // speex解码播放使能
#define USE_PRE_RSLT_AUDIO_SWITCH_KEY_ENABLE 0                     // 音频喇叭/串口输出切换按键

#define USE_SPEEX_STORE_LOCAL_ENABLE       1                       // 1:录音存本地Flash 0:串口发给另一MCU
#define UART_SEND_SPEEX_GAIN               0                       // 上行串口发送增益(1~8)
#define AUDIO_IN_BUFFER_NUM                6                       // 音频输入缓冲区大小
#define USE_IIS0_OUT_PRE_RSLT_AUDIO        0                       // 通话降噪结果通过IIS0输出-采音,录音开启无法采音
#else
#define AUDIO_IN_BUFFER_NUM                4                       // 音频输入缓冲区大小
#define USE_IIS0_OUT_PRE_RSLT_AUDIO        1                       // 通话降噪结果通过IIS0输出-采音
#endif

#define ALC_DEMO_CFG_INDEX                 0

#if ALC_DEMO_CFG_INDEX == 0                
#define ALC_MAX_LEVEL                      INNER_CODEC_ALC_LEVEL__6dB
#define ALC_MIN_LEVEL                      INNER_CODEC_ALC_LEVEL__7_5dB
#define ALC_PGA_MAX_GAIN                   INNER_CODEC_ALC_PGA_MAX_GAIN__1_5dB
#define ALC_PGA_MIN_GAIN                   INNER_CODEC_ALC_PGA_MIN_GAIN__18dB
#elif ALC_DEMO_CFG_INDEX == 1
#define ALC_MAX_LEVEL                      INNER_CODEC_ALC_LEVEL__2dB
#define ALC_MIN_LEVEL                      INNER_CODEC_ALC_LEVEL__9dB
#define ALC_PGA_MAX_GAIN                   INNER_CODEC_ALC_PGA_MAX_GAIN_4_5dB
#define ALC_PGA_MIN_GAIN                   INNER_CODEC_ALC_PGA_MIN_GAIN__18dB
#endif

// 通话降噪HP输出音量调节
#define RTC_HPOUT_DEFAULT_VOL              85

#define CTL_USE_KEY_EN                     0                       // 引脚任务控制，1:使用按键与GPIOS输出 0:不使用按键与GPIO输出
#define RTC_DEMO_ENABLE                    0                       // demo演示功能开启，1:开启 0:关闭

#if CTL_USE_KEY_EN
#if (!RTC_DEMO_ENABLE)
/** 正式板应用配置 **/
// 上下行通道选择
#define RTC_UPLINK_SWITCH_GPIO_DEFAULT     1                       // 与MUTE脚共用，打开后功放无MUTE控制
#define RTC_UPLINK_SWITCH_GPIO_BASE        PA
#define RTC_UPLINK_SWITCH_GPIO             PA2
#define RTC_UPLINK_SWITCH_GPIO_PIN         pin_2
#define RTC_UPLINK_SWITCH_GPIO_IRQ         PA_IRQn

// 降噪功能开关，默认PA6，高电平开降噪，低电平关降噪
#define RTC_DENOISE_FUNC_GPIO_DEFAULT      1
#define RTC_DENOISE_FUNC_GPIO_BASE         PA
#define RTC_DENOISE_FUNC_GPIO              PA6
#define RTC_DENOISE_FUNC_GPIO_PIN          pin_6
#define RTC_DENOISE_FUNC_GPIO_IRQ          PA_IRQn

// 用户按键功能配置
#define RTC_USER_KEY_FUNC_GPIO_DEFAULT     0
#define RTC_USER_KEY_FUNC_GPIO_BASE        PA
#define RTC_USER_KEY_FUNC_GPIO             PA7
#define RTC_USER_KEY_FUNC_GPIO_PIN         pin_7
#define RTC_USER_KEY_FUNC_GPIO_IRQ         PA_IRQn

// VOX功能输出：有声音PB1输出低，没声音输出高
#define RTC_FLASH_VOX_FUNC_GPIO_DEFAULT     0
#define RTC_FLASH_VOX_FUNC_GPIO_BASE        PB
#define RTC_FLASH_VOX_FUNC_GPIO             PB1
#define RTC_FLASH_VOX_FUNC_GPIO_PIN         pin_1
#define RTC_FLASH_VOX_FUNC_GPIO_IRQ         PB_IRQn

#else
/** 演示板功能 **/
// 演示板录音指示灯（高电平点亮）
#define RTC_RECORD_LED_GPIO_DEFAULT          1                       // 录音指示灯：开始录音点亮
#define RTC_RECORD_LED_GPIO_BASE             PA
#define RTC_RECORD_LED_GPIO                  PA3
#define RTC_RECORD_LED_GPIO_PIN              pin_3

// 演示板VOX指示灯（高电平点亮）
#define RTC_VOX_LED_GPIO_DEFAULT             1                       // VOX指示灯：检测到人声点亮（复用串口0RX引脚PB6）
#define RTC_VOX_LED_GPIO_BASE                PA
#define RTC_VOX_LED_GPIO                     PA7
#define RTC_VOX_LED_GPIO_PIN                 pin_7

#define RTC_DENOISE_KEY_GPIO_DEFAULT         1                       // 降噪按键控制降噪开关(演示板用)
#define RTC_DENOISE_KEY_GPIO_BASE            PA
#define RTC_DENOISE_KEY_GPIO                 PA6
#define RTC_DENOISE_KEY_GPIO_PIN             pin_6

#define RTC_RECODE_GPIO_DEFAULT              1                       // 录音按键控制录音功能(演示板用)
#define RTC_RECODE_SWITCH_GPIO_BASE          PA
#define RTC_RECODE_SWITCH_GPIO               PA5
#define RTC_RECODE_SWITCH_GPIO_PIN           pin_5

#define RTC_AUDIO_PLAY_GPIO_DEFAULT          1                       // 播放按键控制播放功能(演示板用)
#define RTC_AUDIO_PLAY_GPIO_BASE             PA
#define RTC_AUDIO_PLAY_GPIO                  PA4
#define RTC_AUDIO_PLAY_GPIO_PIN              pin_4
#endif
#endif

// 客户串口协议，时钟+数据引脚
#if MSG_COM_USE_UART_EN
#define CUSTOMER_PROTOCOL_CLK_GPIO_DEFAULT 0
#else
#define CUSTOMER_PROTOCOL_CLK_GPIO_DEFAULT 1
#endif
#define CUSTOMER_PROTOCOL_CLK_GPIO_BASE    PA                       // 时钟IO引脚
#define CUSTOMER_PROTOCOL_CLK_GPIO         PA7
#define CUSTOMER_PROTOCOL_CLK_GPIO_PIN     pin_7
#define CUSTOMER_PROTOCOL_CLK_GPIO_IRQ     PA_IRQn
#define CUSTOMER_PROTOCOL_DATA_GPIO_BASE   PB                       // 数据IO引脚
#define CUSTOMER_PROTOCOL_DATA_GPIO        PB0
#define CUSTOMER_PROTOCOL_DATA_GPIO_PIN    pin_0
#define CUSTOMER_PROTOCOL_DATA_GPIO_IRQ    PB_IRQn

// demo模式下关闭通信协议与客户协议
#if RTC_DEMO_ENABLE
#define MSG_COM_USE_UART_EN                0
#define CUSTOMER_PROTOCOL_CLK_GPIO_DEFAULT 0
#endif

#if USE_FLASH_RECORD_PLAY_ENABLE && USE_IIS0_OUT_PRE_RSLT_AUDIO
#error "FLASH RECORD PLAY and IIS0 out preslt audio can't use togher\n"
#endif

#if USE_FLASH_RECORD_PLAY_ENABLE && USE_EQ_MODULE
#error "FLASH RECORD PLAY and EQ module can't use togher\n"
#endif

#if (VOX_0_AGC_1 || VOX_1_AGC_0 || VOX_1_AGC_1) && (!USE_AGC_MODULE)
#error "use VOX module need AGC module enabled\n"
#endif

#if USE_FLASH_RECORD_PLAY_ENABLE && (!USE_SPEEX_STORE_LOCAL_ENABLE && (VOX_0_AGC_1 || VOX_1_AGC_0 || VOX_1_AGC_1))
#error "flash record play mode not support VOX module and speex store local disable togher\n"
#endif

#if USE_FLASH_RECORD_PLAY_ENABLE && (USE_AHS_MODULE && ((VOX_0_AGC_1 || VOX_1_AGC_0 || VOX_1_AGC_1) || USE_DRC_MODULE))
#error "flash record play mode not support VOX module and AHS module or DRC module togher\n"
#endif

#if USE_FLASH_RECORD_PLAY_ENABLE && ((VOX_0_AGC_1 || VOX_1_AGC_0 || VOX_1_AGC_1) && USE_DRC_MODULE)
#error "flash record play mode not support VOX module and DRC module togher\n"
#endif

#endif /* _USER_CONFIG_H_ */