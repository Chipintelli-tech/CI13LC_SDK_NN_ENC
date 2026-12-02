#ifndef __DNN_DEBUG_H__
#define __DNN_DEBUG_H__

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>


//DNN 系统日志打印
#define DNN_SYS_DEBUG_LEVEL_NONE   0      //不打印日志信息
#define DNN_SYS_DEBUG_LEVEL_ERR    1      //错误信息-最高优先级，主要用于输出错误信息，表示问题严重
#define DNN_SYS_DEBUG_LEVEL_WARN   2      //警告信息-主要用于输出警告信息，表示可能会出现问题
#define DNN_SYS_DEBUG_LEVEL_INFO   3      //提示信息-主要用于输出一般信息，用于展示程序运行过程的关键信息
#define DNN_SYS_DEBUG_LEVEL_DEBUG  4      //调试信息-主要用于输出调试信息，对调试有帮助

//CNN 日志打印
#define CNN_DEBUG_LEVEL_NONE   0      //不打印日志信息
#define CNN_DEBUG_LEVEL_ERR    1      //错误信息
#define CNN_DEBUG_LEVEL_WARN   2      //警告信息
#define CNN_DEBUG_LEVEL_INFO   3      //提示信息
#define CNN_DEBUG_LEVEL_DEBUG  4      //调试信息

//TDNN 日志打印
#define TDNN_DEBUG_LEVEL_NONE   0      //不打印日志信息
#define TDNN_DEBUG_LEVEL_ERR    1      //错误信息
#define TDNN_DEBUG_LEVEL_WARN   2      //警告信息
#define TDNN_DEBUG_LEVEL_INFO   3      //提示信息
#define TDNN_DEBUG_LEVEL_DEBUG  4      //调试信息

//模型加载 日志打印
#define MODEL_DEBUG_LEVEL_NONE   0      //不打印日志信息
#define MODEL_DEBUG_LEVEL_ERR    1      //错误信息
#define MODEL_DEBUG_LEVEL_WARN   2      //警告信息
#define MODEL_DEBUG_LEVEL_INFO   3      //提示信息
#define MODEL_DEBUG_LEVEL_DEBUG  4      //调试信息

//DNN系统默认日志级别
#ifndef DNN_SYS_DEBUG_LEVEL
#define DNN_SYS_DEBUG_LEVEL  DNN_SYS_DEBUG_LEVEL_NONE
#endif

//CNN 默认日志级别
#ifndef CNN_DEBUG_LEVEL
#define CNN_DEBUG_LEVEL  CNN_DEBUG_LEVEL_NONE
#endif

//TDNN默认日志级别
#ifndef TDNN_DEBUG_LEVEL
#define TDNN_DEBUG_LEVEL  TDNN_DEBUG_LEVEL_NONE
#endif

//模型加载默认日志级别
#ifndef MODEL_DEBUG_LEVEL
#define MODEL_DEBUG_LEVEL  MODEL_DEBUG_LEVEL_NONE
#endif

//--------DNN 系统宏定义
#if (DNN_SYS_DEBUG_LEVEL >= DNN_SYS_DEBUG_LEVEL_ERR)
#define DNN_SYS_DEBUG_ERR(fmt, ...) \
do{ \
    mprintf("\033[0;31m[DNN SYS ERR:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define DNN_SYS_DEBUG_ERR(fmt, ...)
#endif   //DNN_SYS_DEBUG_LEVEL_ERR

#if (DNN_SYS_DEBUG_LEVEL >= DNN_SYS_DEBUG_LEVEL_WARN)
#define DNN_SYS_DEBUG_WARN(fmt, ...) \
do{ \
    mprintf("\033[0;33m[DNN SYS WARN:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define DNN_SYS_DEBUG_WARN(fmt, ...)
#endif   //DNN_SYS_DEBUG_LEVEL_WARN


#if (DNN_SYS_DEBUG_LEVEL >= DNN_SYS_DEBUG_LEVEL_INFO)
#define DNN_SYS_DEBUG_INFO(fmt, ...) \
do{ \
    mprintf("\033[0;32m[DNN SYS INFO:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define DNN_SYS_DEBUG_INFO(fmt, ...)
#endif   //DNN_SYS_DEBUG_LEVEL_INFO

#if (DNN_SYS_DEBUG_LEVEL >= DNN_SYS_DEBUG_LEVEL_DEBUG)
#define DNN_SYS_DEBUG_DEBUG(fmt, ...) \
do{ \
    mprintf("\033[0;34m[DNN SYS DEBUG:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define DNN_SYS_DEBUG_DEBUG(fmt, ...)
#endif   //DNN_SYS_DEBUG_LEVEL_DEBUG

//------------CNN宏定义
#if (CNN_DEBUG_LEVEL >= CNN_DEBUG_LEVEL_ERR)
#define CNN_DEBUG_ERR(fmt, ...) \
do{ \
    mprintf("\033[0;31m[CNN ERR:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define CNN_DEBUG_ERR(fmt, ...)
#endif   //CNN_DEBUG_LEVEL_ERR

#if (CNN_DEBUG_LEVEL >= CNN_DEBUG_LEVEL_WARN)
#define CNN_DEBUG_WARN(fmt, ...) \
do{ \
    mprintf("\033[0;33m[CNN WARN:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define CNN_DEBUG_WARN(fmt, ...)
#endif   //CNN_DEBUG_LEVEL_WARN

#if (CNN_DEBUG_LEVEL >= CNN_DEBUG_LEVEL_INFO)
#define CNN_DEBUG_INFO(fmt, ...) \
do{ \
    mprintf("\033[0;32m[CNN INFO:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define CNN_DEBUG_INFO(fmt, ...)
#endif   //CNN_DEBUG_LEVEL_INFO

#if (CNN_DEBUG_LEVEL >= CNN_DEBUG_LEVEL_DEBUG)
#define CNN_DEBUG_DEBUG(fmt, ...) \
do{ \
    mprintf("\033[0;34m[CNN DEBUG:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define CNN_DEBUG_DEBUG(fmt, ...)
#endif   //CNN_DEBUG_LEVEL_DEBUG


//----------TDNN宏定义
#if (TDNN_DEBUG_LEVEL >= TDNN_DEBUG_LEVEL_ERR)
#define TDNN_DEBUG_ERR(fmt, ...) \
do{ \
    mprintf("\033[0;31m[TDNN ERR:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define TDNN_DEBUG_ERR(fmt, ...)
#endif   //TDNN_DEBUG_LEVEL_ERR

#if (TDNN_DEBUG_LEVEL >= TDNN_DEBUG_LEVEL_WARN)
#define TDNN_DEBUG_WARN(fmt, ...) \
do{ \
    mprintf("\033[0;33m[TDNN WARN:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define TDNN_DEBUG_WARN(fmt, ...)
#endif   //TDNN_DEBUG_LEVEL_WARN


#if (TDNN_DEBUG_LEVEL >= TDNN_DEBUG_LEVEL_INFO)
#define TDNN_DEBUG_INFO(fmt, ...) \
do{ \
    mprintf("\033[0;32m[TDNN INFO:] %s:%d " fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define TDNN_DEBUG_INFO(fmt, ...)
#endif   //TDNN_DEBUG_LEVEL_INFO

#if (TDNN_DEBUG_LEVEL >= TDNN_DEBUG_LEVEL_DEBUG)
#define TDNN_DEBUG_DEBUG(fmt, ...) \
do{ \
    mprintf("\033[0;34m[TDNN DEBUG:] %s:%d " fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define TDNN_DEBUG_DEBUG(fmt, ...)
#endif   //TDNN_DEBUG_LEVEL_DEBUG


//----------MODEL宏定义
#if (MODEL_DEBUG_LEVEL >= MODEL_DEBUG_LEVEL_ERR)
#define MODEL_DEBUG_ERR(fmt, ...) \
do{ \
    mprintf("\033[0;31m[MODEL ERR:] %s:%d " fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define MODEL_DEBUG_ERR(fmt, ...)
#endif   //MODEL_DEBUG_LEVEL_ERR

#if (MODEL_DEBUG_LEVEL >= MODEL_DEBUG_LEVEL_WARN)
#define MODEL_DEBUG_WARN(fmt, ...) \
do{ \
    mprintf("\033[0;33m[MODEL WARN:] %s:%d " fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define MODEL_DEBUG_WARN(fmt, ...)
#endif   //MODEL_DEBUG_LEVEL_WARN


#if (MODEL_DEBUG_LEVEL >= MODEL_DEBUG_LEVEL_INFO)
#define MODEL_DEBUG_INFO(fmt, ...) \
do{ \
    mprintf("\033[0;32m[MODEL INFO:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define MODEL_DEBUG_INFO(fmt, ...)
#endif   //MODEL_DEBUG_LEVEL_INFO

#if (MODEL_DEBUG_LEVEL >= MODEL_DEBUG_LEVEL_DEBUG)
#define MODEL_DEBUG_DEBUG(fmt, ...) \
do{ \
    mprintf("\033[0;34m[MODEL DEBUG:] %s:%d" fmt "\r\n\033[0m", __FUNCTION__, __LINE__, ##__VA_ARGS__); \
}while(0)
#else
#define MODEL_DEBUG_DEBUG(fmt, ...)
#endif   //MODEL_DEBUG_LEVEL_DEBUG
#endif   //__DNN_DEBUG_H__