#ifndef __CI_KEY_H
#define __CI_KEY_H

#include "FreeRTOS.h"
#include "queue.h"
#include "task.h"
#include "timers.h"

#include <string.h>
#include "ci13lc_system.h"
#include "ci13lc_core_eclic.h"
#include "ci13lc_scu.h"
#include "ci13lc_dpmu.h"
#include "system_msg_deal.h"

#ifdef __cplusplus
extern "C"
{
#endif




//!按键消抖时间为2*10ms
#define KEY_SHORTPRESS_TIMER    (2)
//!按键长按间隔时间为150*10ms
#define KEY_LONGPRESS_TIMER     (100)



/************************ 宏定义配置（可直接修改适配你的硬件） ************************/
// 1. 按键硬件配置
#define KEY_PRESS_LEVEL              0       // 上拉输入：按下低电平；下拉输入：改为1
#define KEY_RELEASE_LEVEL            1       // 与按下电平相反

// 2. 时间参数配置
#define KEY_DEBOUNCE_TIME            10      // 消抖时间10ms，机械按键最优值
#define KEY_LONG_PRESS_TIME          500     // 长按判定时间500ms，可改为1000ms（1秒）
#define KEY_TASK_DELAY_TIME          10      // 任务轮询间隔10ms，降低CPU占用
#define KEY_TASK_STACK_SIZE          configMINIMAL_STACK_SIZE  // 任务堆栈大小

// 4. 按键状态枚举
typedef enum {
    KEY_STATE_IDLE,         // 空闲（未按下）
    KEY_STATE_DEBOUNCE,     // 消抖中
    KEY_STATE_PRESS_WAIT,   // 按下等待（判断短按/长按）
    KEY_STATE_LONG_TRIGGERED // 长按已触发（避免重复日志）
} Key_StateTypeDef;

/************************ 静态变量 ************************/

void Key_Function_Init(void);



/**
 * @addtogroup key
 * @{
 */
void ci_key_io_init(void);
void ci_key_init(void);
void key_info_show(sys_msg_key_data_t *key_msg);
void system_start_time_test(void);

/**
 * @}
 */

#ifdef __cplusplus
}
#endif


#endif

