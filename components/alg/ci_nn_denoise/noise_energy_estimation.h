/**
  ******************************************************************************
  * @文件    noise_energy_estimation.h
  * @版本    V1.0.0
  * @日期    2026-04-29
  * @概要    vad
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */ 

#ifndef  NOISE_ENERGY_ESTIMATION_H
#define  NOISE_ENERGY_ESTIMATION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C"{
#endif
#define LIMIT_ENERGY_MIN     (250000.0f)    // vad_min_smooth 最小平滑能量20~120,根据麦克增益调整
#define WIN_SIZE_IDLE     (16) //存储窗口      
#define WIN_MIN_SIZE      (1) // 均值窗口     
//最小能量迭代逻辑
#define MIN_ENERGY_FISRT_LOW   ( 0.30f)  // 最小能量比上最小平滑能量比值低于该值时，噪声环境发生变化
#define MIN_ENERGY_SECOND_LOW  ( 0.70f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量为噪声
#define MIN_ENERGY_THIRD_LOW   ( 1.00f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量为噪声
#define MIN_ENERGY_FOURTH_LOW  ( 1.20f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量为噪声
#define MIN_ENERGY_FIFTH_LOW   ( 2.00f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量疑似为噪声能量
#define MIN_ENERGY_SIXTH_LOW   ( 3.50f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量疑似为噪声能量
#define MIN_ENERGY_MIND        ( 5.00f)  // 最小能量比上最小平滑能量比值低于该值时，最小能量疑似为噪声能量
#define MIN_ENERGY_HIGH        (10.00f)  // 最小能量比上最小平滑能量比值低于该值时，最小能疑似为人声，也可能为噪声

#define MIN_ENERGE_SMOOTH_FACTOR_FISRT_LOW         (0.91000f)  //最小能量比上最小平滑能量比值低于  0.30 为背景噪声变换
#define MIN_ENERGE_SMOOTH_FACTOR_SECOND_LOW        (0.95000f)  //最小能量比上最小平滑能量比值低于  0.70，最小能量为噪声，此时可以稍微快更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_THIRD_LOW         (0.96000f)  //最小能量比上最小平滑能量比值低于  1.00，最小能量为噪声，此时可以稍微快更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_FOURTH_LOW        (0.98000f)  //最小能量比上最小平滑能量比值低于  1.20，最小能量为噪声，此时可以稍微快更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_FIFTH_LOW         (0.99000f)//(0.97500f)  //最小能量比上最小平滑能量比值低于  2.00，最小能量为可能为人声，此时可以稍微慢点更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_SIXTH_LOW         (0.99300f)  //最小能量比上最小平滑能量比值低于  3.50，最小能量为可能为人声，此时可以稍微慢点更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_MIND              (0.99500f)  //最小能量比上最小平滑能量比值低于  5.00，最小能量为可能为人声，此时可以稍微慢点更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_HIGH              (0.99900f)  //最小能量比上最小平滑能量比值低于 10.00，最小能量捕获到人声，此时可以更慢更新最小平滑能量
#define MIN_ENERGE_SMOOTH_FACTOR_MUST_HIGH         (0.99950f)  //最小能量比上最小平滑能量比值高于 10.00，最小能量捕获到人声或者时噪声变为高能背景环境，此时应该缓慢更新

#define SHORT_ENERGY_FACTOR         (0.25000f) // 短时能量迭代因子

#define DEBUG_ZDT (0)  //仿真时打开，SDK中不要打开

#if DEBUG_ZDT
#define mprintf(fmt,...) printf(fmt, ##__VA_ARGS__)
#endif

typedef struct
{
    float *noise_en_save;
    float *win_size_energy;
    float min_engergy;

    float noise_energy;
    uint8_t save_idx ;
    uint8_t min_smooth_save_idx ;
    float short_energy;  
}noise_estimation_t;


/**
 * @brief 初始化噪声估计
 * 
 * @return int8_t 
 */
void* noise_estimation_init(void *module_config);

/**
 * @brief 计算一帧的能量
 * 
 * @param pcm 一帧的pcm数据集
 * @param en  保存一帧的能量
 * @param len 数据长度
 */
void compute_energy_in_frames(const short * pcm, float *en, uint16_t len);

/**
 * @brief 获取噪声能量
 * 
 * @param energy 当前帧能量
 * @param wrapfft_audio_st 返回估计的噪声能量
 * @return int 
 */
int noise_estimation(void *handle, float energy , ci_wrapfft_audio *wrapfft_audio_st) ;


#ifdef __cplusplus
}
#endif
#endif  /* NOISE_ENERGY_ESTIMATION_H */
