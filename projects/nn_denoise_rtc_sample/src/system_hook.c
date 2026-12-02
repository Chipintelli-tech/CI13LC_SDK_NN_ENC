#include <stdlib.h>

#include "voice_module_uart_protocol.h"
#include "i2c_protocol_module.h"
#include "ci_core_misc.h"
#include "baudrate_calibrate.h"
#include "ci_log.h"

/**
 * @brief 系统启动事件钩子，系统启动时会调用此函数
 * 
 */
__WEAK void sys_power_on_hook(void)
{
    #if MSG_COM_USE_UART_EN
    #if (UART_PROTOCOL_VER == 1)
    #elif (UART_PROTOCOL_VER == 2)
    vmup_send_notify(VMUP_MSG_DATA_NOTIFY_POWERON);
    #endif
    #endif
}



