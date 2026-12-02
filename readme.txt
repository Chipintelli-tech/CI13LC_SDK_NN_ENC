==========================================================================
         通话降噪工程 user_config.h 宏配置说明
==========================================================================
文件位置：projects/nn_denoise_rtc_sample/src/user_config.h

本文按“功能域”说明各宏的取值含义、相互约束与典型组合，供配置工程时对照。
宏在测试时可直接在该头文件中修改。注意：多个功能共用同一串口/引脚，
需按约束设置，否则可能出现编译报错(#error)、串口冲突或无音频输出。

注：涉及 makefile 的 CI_RTC_TYPE 属于录音功能域，与 user_config.h 的
USE_FLASH_RECORD_PLAY_ENABLE 配合使用，见第 6 节。

==========================================================================
1. 板级 / 系统配置
==========================================================================
CI_CHIP_TYPE                13322        芯片型号，与所用芯片一致
BOARD_CONFIG_FILE           "CI-F32XGS01S-V10.h"
                                        板级头文件：决定引脚映射、MUTE 复用等，
                                        更换硬件板时需一并修改
MIC_DIFF_SINGLE             0            0=差分输入 1=单端输入，按拾音方式选择
MAIN_FREQUENCY              220000000    系统主频，改动前需确认时钟源支持
USE_INNER_LDO3              1            1=内置LDO(功耗高) 0=外置(功耗低)
CONFIG_CI_LOG_UART          HAL_UART0_BASE   log输出串口
                                        ★不可与语音模块协议串口复用
RTC_EQ_UART_PORT            HAL_UART2_BASE   通话降噪EQ参数配置串口，专用
PCM_DATA_CHECK              0            降噪后音频检测(解决电流声)，建议下行才开
MSG_COM_USE_UART_EN         1            语音模块通信协议开关；1=开启(占用UART1)
                                        开启后 CUSTOMER_PROTOCOL_* 时钟/数据引脚
                                        自动切换为 PA7/PB0(见第7节)

==========================================================================
2. 通话降噪算法配置
==========================================================================
DENOISE_STRENGTH_ADAPT_ENABLE        1    降噪强度自适应；具体参数在
                                          ci_ssp_config.h 的降噪模块中配置
USE_AHS_MODULE                       0    啸叫抑制模块；对讲/扩音场景建议开
USE_DRC_MODULE                       1    动态范围压缩；0=关 1=开
USE_EQ_MODULE                        0    均衡器；★与录音功能互锁(见第6节#error)
SYS_BOOT_READ_EQ_DRC_FROM_NV         1    开机从nv读EQ/DRC，无则用代码固定参数
                                          (需确保nv已保存或接受默认参数)
USE_OUTPUT_BANDWIDTH               8000   输出带宽；4000=4kHz 8000=8kHz
                                          (8k更清晰但资源开销更大)
HPF_FILTER_CUT_OFF_FREQ              200   高通滤波截止频率，滤除低频干扰
SYS_BOOT_AUDIO_DATA_PREPROCESS       1    开机前3帧透传原始MIC、跳过算法，
                                          减少上电启动毛刺；1=开 0=关

(AGC) 以下三个宏只能有一个为1，选择 触发检测/自动增益 模式：
VOX_0_AGC_1   声音触发=关、自动增益=开
VOX_1_AGC_0   声音触发=开、自动增益=关
VOX_1_AGC_1   声音触发=开、自动增益=开
  ● 任一个为1时自动使能 USE_AGC_MODULE，并生效下列AGC参数：
      AGC_EXPAND_AGIN   AGin 作用于输入的最大增益，范围[0,90]
      AGC_TARGET_dB     输出目标电平，范围[0,31]
      AGC_MIN_NRG_TERM  快速下降阈值
  ● VOX 开启时务必一并开启 AGC，否则增益参数不生效

(ALC) 输入自动电平控制，按 ALC_DEMO_CFG_INDEX 选取一组实现档位：
  INDEX=0 : MAX=6dB   MIN=7.5dB PGA(+1.5dB ~ -18dB)
  INDEX=1 : MAX=2dB   MIN=9dB   PGA(+4.5dB ~ -18dB)
  档位需实测：上限过高易失真，下限过低拾音距离变短

RTC_HPOUT_DEFAULT_VOL       85         HPOUT默认音量(0~100)

==========================================================================
3. 降噪结果“输出通路”——三处互斥，需重点理解
==========================================================================
降噪结果只能选一条通路输出，以下宏互相排斥，勿同时置1：
  USE_HP_OUT_PRE_RSLT_AUDIO      1=经HPOUT输出到喇叭/功放
  USE_UART_SEND_PRE_RSLT_AUDIO   1=经串口输出(裸PCM 1M)，接另一MCU或上位机
  USE_IIS0_OUT_PRE_RSLT_AUDIO    1=经IIS0输出(采音/发对端板)，录音关闭时自动=1
                                  (该宏不手动改，见第4节)

  ● USE_UART_SEND_PRE_RSLT_AUDIO 优先级最高：置1后，HPOUT与IIS0输出分支
    全部不执行(codec不启动、音频不走)。因此全双工/喇叭方案必须置0。
  ● USE_HP_OUT_PRE_RSLT_AUDIO 与 USE_IIS0_AUDIO_IN_SPEAKER_OUT 共用
    同一 codec(PLAY_CODEC)，两路写入会互相覆盖，不能同时为1。

默认关闭录音时二者的自动取值：
  #else 分支：USE_IIS0_OUT_PRE_RSLT_AUDIO = 1
  (用户只需在L71~74手动配置 USE_HP_OUT / USE_IIS0_IN / UART 三个)

==========================================================================
4. IIS0 采音 / 双向全双工
==========================================================================
USE_IIS0_AUDIO_IN_SPEAKER_OUT       1=IIS0收对端音频经(内部)喇叭回放
USE_IIS0_AUDIO_IN_SPEAKER_OUT_MODE  0=Master(主端,出时钟) 1=Slave(从端,收时钟)

  ● 单机采音(本机mic→本地喇叭)：USE_IIS0_AUDIO_IN_SPEAKER_OUT=1
  ● 两板双向全双工(同一份固件)：
       板A(主端) : MODE=0, 出SCK/LRCK/MCLK
       板B(从端) : MODE=1
      除 MODE 外两板配置完全一致。需两条数据线：
        A-SDO(PA4)→B-SDI(PA2)、B-SDO(PA4)→A-SDI(PA2)
      时钟 SCK(PA5)/LRCK(PA3)/MCLK(PA6) 三线A↔B直连，并共地。
  ● 约束：
       - IIS0喇叭输出与 USE_HP_OUT_PRE_RSLT_AUDIO 互斥，请将其置0
       - 录音功能开启时 IIS0采音被禁止(编译 #error)，不可同时
       - USE_UART_SEND_PRE_RSLT_AUDIO 置1会造成 IIS0 发送断流

==========================================================================
5. 播放器配置(提示音/MP3)
==========================================================================
AUDIO_PLAYER_ENABLE      0            音频播放器；1=启用
PLAYER_CONTROL_PA        0            1=由播放器控制功放开关
VOLUME_MAX / MIN / DEFAULT 7/1/5     音量上下限与默认值
  启用播放器(AUDIO_PLAYER_ENABLE=1)后自动开启：
  USE_PROMPT_DECODER=1、USE_MP3_DECODER=1、AUDIO_PLAY_SUPPT_MP3_PROMPT=1

==========================================================================
6. FLASH 录音播放功能(经 makefile 的 CI_RTC_TYPE 控制)
==========================================================================
makefile CI_RTC_TYPE：
   0 = 开启录音并加密固件   → 编译时 USE_FLASH_RECORD_PLAY_ENABLE=1
   1 = 关闭录音且不加密     → 走 #else(演示) 分支

● 录音开启(CI_RTC_TYPE=0)时自动生效(编译期)：
   USE_HP_OUT_PRE_RSLT_AUDIO=1        降噪结果经HPOUT输出
   IF_16K_DOWNSAMPLE_TO_8K=1          音频16k降8k(录音用)
   USE_UART_SEND_SPEEX_ENABLE=1       speex编码
   USE_UART_RCV_PLAY_SPEEX_ENABLE=1   speex解码播放
   USE_IIS0_OUT_PRE_RSLT_AUDIO=0      IIS0采音关闭(录音开启无法采音)

● 手动配置项：
   USE_SPEEX_STORE_LOCAL_ENABLE   1    1=录音存本地Flash 0=串口发给另一MCU
   UART_SEND_SPEEX_GAIN           0    上行串口发送增益(1~8)
   USE_PRE_RSLT_AUDIO_SWITCH_KEY_ENABLE 0  音频喇叭/串口输出切换按键
   AUDIO_IN_BUFFER_NUM            4    音频输入缓冲区(块数)

● 互锁(#error)：
   USE_FLASH_RECORD_PLAY_ENABLE 与 USE_IIS0_OUT_PRE_RSLT_AUDIO 不能同时=1
   USE_FLASH_RECORD_PLAY_ENABLE 与 USE_EQ_MODULE              不能同时=1

● 提醒：
   写/擦 Flash 期间CPU在RAM执行，相关接口不可加 _XIF_ 修饰(固件已保证)。
   演示按键占用 PA5(录音)/PA4(播放)/PA6(降噪)，与 IIS0 引脚冲突；
   做 IIS0 全双工时需关闭 CTL_USE_KEY_EN / RTC_DEMO_ENABLE。

==========================================================================
7. 按键 / GPIO 控制
==========================================================================
CTL_USE_KEY_EN    1=启用按键与GPIO输出任务  0=关闭
RTC_DEMO_ENABLE   1=演示板  0=正式板   (在 CTL_USE_KEY_EN=1 时二选一)

● 正式板(RTC_DEMO_ENABLE=0)：
   RTC_UPLINK_SWITCH_GPIO   PA2  上下行选择(与MUTE脚共用，开后功放无MUTE)
   RTC_DENOISE_FUNC_GPIO    PA6  降噪开关，高=开 低=关
   RTC_USER_KEY_FUNC_GPIO   PA7  用户按键
   RTC_FLASH_VOX_FUNC_GPIO  PB1  VOX输出：有人声PB1低，无高

● 演示板(RTC_DEMO_ENABLE=1)：
   RTC_DENOISE_KEY_GPIO     PA6  降噪开关按键
   RTC_RECODE_SWITCH_GPIO   PA5  录音起停按键
   RTC_AUDIO_PLAY_GPIO      PA4  播放按键
   RTC_RECORD_LED_GPIO      PA3  录音指示灯(高亮)
   RTC_VOX_LED_GPIO         PA7  VOX指示灯(复用串口1 TX)

==========================================================================
8. 客户串口协议(时钟 + 数据引脚)
==========================================================================
CUSTOMER_PROTOCOL_CLK_GPIO    PA7    时钟IO
CUSTOMER_PROTOCOL_DATA_GPIO   PB0    数据IO
  - MSG_COM_USE_UART_EN=1 时以上引脚无效(协议走UART1)，DEFAULT=0
  - MSG_COM_USE_UART_EN=0 时启用的 GPIO 时钟/数据协议，DEFAULT=1

==========================================================================
9. 典型组合配置示例
==========================================================================
[示例A] 双板 IIS0 全双工(主从)
   板A：USE_IIS0_AUDIO_IN_SPEAKER_OUT=1, MODE=0
        USE_HP_OUT_PRE_RSLT_AUDIO=0, USE_UART_SEND_PRE_RSLT_AUDIO=0
        CTL_USE_KEY_EN=0, RTC_DEMO_ENABLE=0
   板B：除 MODE=1 外与板A完全一致
   说明：A喇叭播B的mic，B喇叭播A的mic；录音关闭(CI_RTC_TYPE=1)

[示例B] 单机mic→喇叭采音
   USE_IIS0_AUDIO_IN_SPEAKER_OUT=1, MODE=0
   USE_HP_OUT_PRE_RSLT_AUDIO=0, USE_UART_SEND_PRE_RSLT_AUDIO=0
   录音关闭(CI_RTC_TYPE=1)

[示例C] 降噪结果经HPOUT输出到功放
   USE_HP_OUT_PRE_RSLT_AUDIO=1
   USE_IIS0_AUDIO_IN_SPEAKER_OUT=0, USE_UART_SEND_PRE_RSLT_AUDIO=0

[示例D] 降噪结果经串口送给另一MCU/上位机
   USE_UART_SEND_PRE_RSLT_AUDIO=1
   UART_PRE_RSLT_AUDIO_TX_NUMBER=UART2, BAUD=1M
   注：置1后HPOUT与IIS0输出均不工作

==========================================================================
常见故障排查提示
==========================================================================
1) 编译报错 #error "FLASH RECORD PLAY and IIS0 out preslt audio..."
   → 录音与IIS0采音互斥，关闭其中之一。
2) 无音频输出
   → 检查输出通路三宏是否同时开多个；UART_SEND置1会短路HPOUT/IIS。
3) 主从板不同步/无时钟
   → 确认MODE：一板=0一板=1；SCK/LRCK/MCLK三线连接并共地。
4) 串口通信异常
   → CONFIG_CI_LOG_UART 勿与协议串口(UART1)共用。
==========================================================================

==========================================================================
注意事项
==========================================================================
1) iis采音和EQ模块只支持 关录音模式
2) IIS0主从功能只支持 关录音模式
3) demo演示功能开启只支持 开录音
==========================================================================