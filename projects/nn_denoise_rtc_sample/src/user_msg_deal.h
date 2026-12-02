#ifndef __USER_MSG_DEAL_H__
#define __USER_MSG_DEAL_H__

#include "system_msg_deal.h"

#ifdef __cplusplus
extern "C"
{
#endif

/**
 * @brief 用户自定义消息处理
 * 
 * @param msg 
 * @return uint32_t 
 */
uint32_t deal_userdef_msg(sys_msg_t *msg);

/**
 * @brief 按键消息处理
 * 
 * @param msg 
 * @return uint32_t 
 */
void userapp_deal_key_msg(sys_msg_t *msg);

#ifdef __cplusplus
}
#endif

#endif

